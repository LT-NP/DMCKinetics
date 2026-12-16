"""Fused Triton kernels for the plain branching DMC step.

One kernel does a whole move for every walker: it gathers the parent chosen
by the previous resampling, draws the Gaussian increment, takes the
Euler-Maruyama step, evaluates the periodic cubic B-spline fields at the new
point and returns the branching weight. A second kernel turns the cumulative
weights into systematic-resampling parent indices without a binary search.

The arithmetic is the same as in the earlier PyTorch step (float32 fields, the
same spline coefficients and the same Cholesky factor of the symmetrised tensor),
but only the six channels the move needs are evaluated: a00, (a01 + a10) / 2,
a11, the two divergence components and V_q.

Walker state is stored as an (8, M) float32 array:
    0-1  position z
    2-4  l11, l21, l22 of chol(a(z))
    5-6  (dt / beta) div a(z)
    7    V_q(z)

The random seeds come from a device-side counter, so ``FusedPlainDMC.run`` can
replay blocks of steps as one CUDA graph.
"""

import numpy as np
import torch
import triton
import triton.language as tl

from periodic_fields import PeriodicCubicInterpolator

STATE = 8
TWO_PI = 2 * np.pi


@triton.jit
def _bspline(s):
    s2 = s * s
    s3 = s2 * s
    one = 1.0 - s
    return one * one * one / 6.0, (3.0 * s3 - 6.0 * s2 + 4.0) / 6.0, \
        (-3.0 * s3 + 3.0 * s2 + 3.0 * s + 1.0) / 6.0, s3 / 6.0


@triton.jit
def _fields(y0, y1, coef, n: tl.constexpr):
    """a00, a01, a11, div0, div1, V_q at (y0, y1) in [-pi, pi).

    ``coef`` is the periodically padded ((n + 3) x (n + 3), 8) coefficient table,
    so the 4 x 4 neighbourhood of cell c is rows c .. c + 3 without wrapping.
    """
    inv = n / 6.283185307179586
    u0 = (y0 + 3.141592653589793) * inv
    u1 = (y1 + 3.141592653589793) * inv
    f0 = tl.floor(u0)
    f1 = tl.floor(u1)
    t0 = u0 - f0
    t1 = u1 - f1
    c0 = f0.to(tl.int32)
    c1 = f1.to(tl.int32)
    # Rounding at the period boundary: same point, same cell as the modular index.
    c0 = tl.where(c0 >= n, c0 - n, tl.where(c0 < 0, c0 + n, c0))
    c1 = tl.where(c1 >= n, c1 - n, tl.where(c1 < 0, c1 + n, c1))
    p0, p1, p2, p3 = _bspline(t0)
    q0, q1, q2, q3 = _bspline(t1)
    a00 = tl.zeros_like(y0)
    a01 = tl.zeros_like(y0)
    a11 = tl.zeros_like(y0)
    e0 = tl.zeros_like(y0)
    e1 = tl.zeros_like(y0)
    v = tl.zeros_like(y0)
    corner = coef + (c1 * (n + 3) + c0) * 8
    for b in tl.static_range(4):
        if b == 0:
            wq = q0
        elif b == 1:
            wq = q1
        elif b == 2:
            wq = q2
        else:
            wq = q3
        for a in tl.static_range(4):
            if a == 0:
                wp = p0
            elif a == 1:
                wp = p1
            elif a == 2:
                wp = p2
            else:
                wp = p3
            w = wp * wq
            row = corner + (b * (n + 3) + a) * 8
            a00 += w * tl.load(row + 0)
            a01 += w * tl.load(row + 1)
            a11 += w * tl.load(row + 2)
            e0 += w * tl.load(row + 3)
            e1 += w * tl.load(row + 4)
            v += w * tl.load(row + 5)
    return a00, a01, a11, e0, e1, v


@triton.jit
def _wrap(y):
    return y - 6.283185307179586 * tl.floor((y + 3.141592653589793) / 6.283185307179586)


@triton.jit
def _store_state(out, j, M, y0, y1, a00, a01, a11, e0, e1, v, drift, mask):
    l11 = tl.sqrt(a00)
    l21 = a01 / l11
    l22 = tl.sqrt(a11 - l21 * l21)
    tl.store(out + 0 * M + j, y0, mask=mask)
    tl.store(out + 1 * M + j, y1, mask=mask)
    tl.store(out + 2 * M + j, l11, mask=mask)
    tl.store(out + 3 * M + j, l21, mask=mask)
    tl.store(out + 4 * M + j, l22, mask=mask)
    tl.store(out + 5 * M + j, drift * e0, mask=mask)
    tl.store(out + 6 * M + j, drift * e1, mask=mask)
    tl.store(out + 7 * M + j, v, mask=mask)


@triton.jit
def _init_kernel(z, out, coef, M, drift, n: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = j < M
    y0 = _wrap(tl.load(z + 2 * j, mask=mask, other=0.0))
    y1 = _wrap(tl.load(z + 2 * j + 1, mask=mask, other=0.0))
    a00, a01, a11, e0, e1, v = _fields(y0, y1, coef, n)
    _store_state(out, j, M, y0, y1, a00, a01, a11, e0, e1, v, drift, mask)


@triton.jit
def _step_kernel(parent, src, out, weight, coef, M, counter, seed_base, drift, scale, half_dt,
                 STEPS, n: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = j < M
    # The seed is read from device memory so that CUDA-graph replays draw fresh noise.
    seed = seed_base + tl.load(counter) * STEPS
    i = tl.load(parent + j, mask=mask, other=0)
    x0 = tl.load(src + 0 * M + i, mask=mask, other=0.0)
    x1 = tl.load(src + 1 * M + i, mask=mask, other=0.0)
    l11 = tl.load(src + 2 * M + i, mask=mask, other=1.0)
    l21 = tl.load(src + 3 * M + i, mask=mask, other=0.0)
    l22 = tl.load(src + 4 * M + i, mask=mask, other=1.0)
    d0 = tl.load(src + 5 * M + i, mask=mask, other=0.0)
    d1 = tl.load(src + 6 * M + i, mask=mask, other=0.0)
    vq = tl.load(src + 7 * M + i, mask=mask, other=0.0)
    lw = tl.zeros_like(x0)
    for s in range(STEPS):
        # One Philox draw, one Box-Muller pair.
        r0, r1, r2, r3 = tl.rand4x(seed + s, j)
        radius = tl.sqrt(-2.0 * tl.log(1.0 - r0))
        xi0 = radius * tl.cos(6.283185307179586 * r1)
        xi1 = radius * tl.sin(6.283185307179586 * r1)
        y0 = _wrap(x0 + d0 + scale * (l11 * xi0))
        y1 = _wrap(x1 + d1 + scale * (l21 * xi0 + l22 * xi1))
        a00, a01, a11, e0, e1, v = _fields(y0, y1, coef, n)
        lw += -half_dt * (vq + v)
        x0 = y0
        x1 = y1
        l11 = tl.sqrt(a00)
        l21 = a01 / l11
        l22 = tl.sqrt(a11 - l21 * l21)
        d0 = drift * e0
        d1 = drift * e1
        vq = v
    tl.store(out + 0 * M + j, x0, mask=mask)
    tl.store(out + 1 * M + j, x1, mask=mask)
    tl.store(out + 2 * M + j, l11, mask=mask)
    tl.store(out + 3 * M + j, l21, mask=mask)
    tl.store(out + 4 * M + j, l22, mask=mask)
    tl.store(out + 5 * M + j, d0, mask=mask)
    tl.store(out + 6 * M + j, d1, mask=mask)
    tl.store(out + 7 * M + j, vq, mask=mask)
    tl.store(weight + j, tl.exp(lw.to(tl.float64)), mask=mask)


@triton.jit
def _resample_kernel(cumulative, counter, seed_base, parent, N, BLOCK: tl.constexpr):
    """Children j of walker i satisfy C[i-1] < (u + j) * total / N <= C[i], u in (0, 1]."""
    r = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    # ``cumulative`` is one running sum over all populations; subtract the start of population r.
    base = cumulative + r * N
    start = tl.load(base - 1, mask=r > 0, other=0.0)
    total = tl.load(base + N - 1) - start
    shift = 1.0 - tl.rand(seed_base + tl.load(counter), r).to(tl.float64)
    scale = N / total
    hi = (tl.load(base + i, mask=mask, other=0.0) - start) * scale - shift
    lo = (tl.load(base + i - 1, mask=mask & (i > 0), other=0.0) - start) * scale - shift
    first = tl.where(i == 0, 0, tl.floor(lo).to(tl.int32) + 1)
    last = tl.where(i == N - 1, N - 1, tl.minimum(tl.floor(hi).to(tl.int32), N - 1))
    count = tl.where(mask, last - first + 1, 0)
    most = tl.max(count, 0)
    for k in range(0, most):
        child = first + k
        tl.store(parent + r * N + child, r * N + i, mask=mask & (k < count))


class FusedPlainDMC:
    """Plain branching DMC with ``R`` independent populations of ``N`` walkers.

    ``steps_per_resample`` > 1 carries the branching weights over several moves
    between resamplings (fused into one kernel); the default 1 resamples after
    every move exactly as the production code does.
    """

    def __init__(self, grids, *, beta, dt, R, N, seed, device, steps_per_resample=1, block=256):
        n = grids.shape[0]
        coefficients = np.stack(PeriodicCubicInterpolator(grids).coefficients, axis=-1)
        a = coefficients[..., 0:4]
        packed = np.zeros((n, n, 8), dtype=np.float32)
        packed[..., 0] = a[..., 0]
        packed[..., 1] = 0.5 * (a[..., 1] + a[..., 2])
        packed[..., 2] = a[..., 3]
        packed[..., 3:5] = coefficients[..., 4:6]
        packed[..., 5] = coefficients[..., 9]
        # Rows/columns -1 .. n + 1 of the periodic table, so that the kernel never wraps indices.
        padded = packed[np.arange(-1, n + 2) % n][:, np.arange(-1, n + 2) % n]
        self.coefficients = torch.tensor(padded.reshape(-1, 8), device=device).contiguous()
        self.n, self.R, self.N, self.M = n, R, N, R * N
        self.beta, self.dt, self.device, self.block = float(beta), float(dt), device, block
        self.drift, self.scale, self.half_dt = float(dt / beta), float(np.sqrt(2 * dt / beta)), float(0.5 * dt)
        self.steps_per_resample = int(steps_per_resample)
        self.move_seed, self.resample_seed = (int(s) for s in np.random.default_rng(seed).integers(1, 2 ** 30, 2))
        self.counter = torch.zeros(1, dtype=torch.int64, device=device)
        self.state = [torch.empty((STATE, self.M), device=device) for _ in range(2)]
        self.weight = torch.zeros(self.M, dtype=torch.float64, device=device)
        self.cumulative = torch.zeros(self.M, dtype=torch.float64, device=device)
        self.no_start = torch.zeros(1, dtype=torch.float64, device=device)
        self.identity = torch.arange(self.M, device=device, dtype=torch.int32)
        self.parent = self.identity.clone()
        self.current = 0
        self.log_growth = torch.zeros(R, dtype=torch.float64, device=device)
        self.grid = (triton.cdiv(self.M, block),)
        self.graphs = {}

    def initialize(self, z):
        z = torch.as_tensor(z, dtype=torch.float32, device=self.device).contiguous()
        _init_kernel[self.grid](z, self.state[0], self.coefficients, self.M, self.drift,
                                n=self.n, BLOCK=self.block)
        self.current = 0
        self.parent.copy_(self.identity)

    def advance(self):
        """``steps_per_resample`` moves followed by one systematic resampling."""
        src, out = self.state[self.current], self.state[1 - self.current]
        _step_kernel[self.grid](self.parent, src, out, self.weight, self.coefficients, self.M,
                                self.counter, self.move_seed, self.drift, self.scale, self.half_dt,
                                self.steps_per_resample, n=self.n, BLOCK=self.block)
        self.current = 1 - self.current
        # |log weight| <= dt * max|V_q| * steps_per_resample is far below the fp64 range.
        # One flat scan is much faster than a batched scan over R rows.
        torch.cumsum(self.weight, 0, out=self.cumulative)
        _resample_kernel[(triton.cdiv(self.N, 1024), self.R)](self.cumulative, self.counter, self.resample_seed,
                                                               self.parent, self.N, BLOCK=1024)
        ends = self.cumulative.view(self.R, self.N)[:, -1]
        self.log_growth += torch.log(torch.diff(ends, prepend=self.no_start) / self.N)
        self.counter += 1

    def run(self, calls, block=100):
        """``calls`` advances; whole blocks of an even ``block`` replay one captured CUDA graph."""
        block += block % 2
        if self.current == 1 and calls:
            self.advance()
            calls -= 1
        while calls >= block:
            if block not in self.graphs:
                self.advance(), self.advance()  # compile and warm up outside the capture
                calls -= 2
                stream = torch.cuda.Stream(self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                    for _ in range(block):
                        self.advance()
                torch.cuda.current_stream(self.device).wait_stream(stream)
                self.graphs[block] = graph
                # The capture recorded the kernels without running them.
                continue
            self.graphs[block].replay()
            calls -= block
        for _ in range(calls):
            self.advance()

    def walkers(self):
        """Current (resampled) walker positions, shape (M, 2)."""
        return self.state[self.current][0:2].T[self.parent.long()]

    def sort(self):
        """Reorder each population by grid cell so the spline gathers stay cache-local."""
        state = self.state[self.current][:, self.parent.long()]
        cell = ((state[0:2] + np.pi) * (self.n / TWO_PI)).long().clamp_(0, self.n - 1)
        population = torch.arange(self.M, device=self.device) // self.N
        key = (population * self.n + cell[1]) * self.n + cell[0]
        self.state[self.current].copy_(state[:, torch.argsort(key)])
        self.parent.copy_(self.identity)
