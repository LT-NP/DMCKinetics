"""Exact, fast pooling for reversible gEDMD with a periodic Fourier basis.

``PooledGedmd.add`` (``pooled.py``) builds the
mass and stiffness sums by multiplying (walkers x 440) feature matrices. With a
Fourier basis every entry of those sums is a fixed combination of weighted
Fourier moments of the walker measure,

    M_g(m) = sum_n w_n g(z_n) exp(i m . z_n),   |m_0|, |m_1| <= 2 * order,

for g = 1 and the three symmetric tensor entries a00, (a01 + a10) / 2, a11.
``MomentPooledGedmd.add`` computes these moments in fp64 and assembles the same
S1, S2 and K matrices from them. The result equals ``PooledGedmd.add`` up to
rounding, and ``merged`` and ``rates`` are inherited unchanged.
"""

import numpy as np
import torch

from plain_dmc.pooled import PooledGedmd


class MomentPooledGedmd(PooledGedmd):
    def __init__(self, modes, constant_tensor, *, beta, device, chunk=100_000):
        super().__init__(modes, constant_tensor, beta=beta, device=device, chunk=chunk)
        k = self.modes.round().long()
        self.reach = int(k.abs().max()) * 2
        side = 2 * self.reach + 1
        plus, minus = k[:, None, :] + k[None, :, :], k[:, None, :] - k[None, :, :]
        flat = lambda m: ((m[..., 0] + self.reach) * side + (m[..., 1] + self.reach)).reshape(-1)
        self.index_plus, self.index_minus, self.index_single = flat(plus), flat(minus), flat(k)
        k = self.modes
        self.kk = {key: (k[:, None, i] * k[None, :, j]).reshape(-1)
                   for key, (i, j) in {"00": (0, 0), "11": (1, 1), "01": (0, 1), "10": (1, 0)}.items()}
        a0 = 0.5 * (self.a0 + self.a0.T)
        self.k_a0_k = (k @ a0 @ k.T).reshape(-1)
        self.orders = torch.arange(-self.reach, self.reach + 1, device=device, dtype=torch.float64)

    def _moments(self, z, channels):
        """Fourier moments of each channel, shape (C, side * side) complex128."""
        total = 0
        for start in range(0, len(z), self.chunk):
            sl = slice(start, start + self.chunk)
            zz = z[sl].double()
            e0 = torch.polar(torch.ones((), dtype=torch.float64, device=z.device), zz[:, :1] * self.orders)
            e1 = torch.polar(torch.ones((), dtype=torch.float64, device=z.device), zz[:, 1:] * self.orders)
            c = channels[sl].to(torch.complex128)                      # (n, C)
            weighted = (e0[:, None, :] * c[:, :, None]).reshape(len(zz), -1)  # (n, C*side)
            total = total + weighted.T @ e1                             # (C*side, side)
        return total.reshape(channels.shape[1], -1)

    def add(self, z, tensor, log_weight):
        w = torch.exp(log_weight.double() - log_weight.max())
        w = w / w.sum()
        a = tensor.double().view(-1, 2, 2)
        channels = torch.stack((w, w * a[:, 0, 0], w * 0.5 * (a[:, 0, 1] + a[:, 1, 0]), w * a[:, 1, 1]), 1)
        M = self._moments(z, channels)
        p = len(self.modes)
        plus, minus = M[:, self.index_plus], M[:, self.index_minus]   # (4, p*p)

        def blocks(P, Mi):
            cc = 0.5 * (Mi.real + P.real)
            ss = 0.5 * (Mi.real - P.real)
            cs = 0.5 * (P.imag - Mi.imag)          # sum w cos(k z) sin(l z)
            sc = 0.5 * (P.imag + Mi.imag)          # sum w sin(k z) cos(l z)
            return cc, ss, cs, sc

        def assemble(cc, cs, sc, ss):
            top = torch.cat((cc.view(p, p), cs.view(p, p)), 1)
            bottom = torch.cat((sc.view(p, p), ss.view(p, p)), 1)
            return torch.cat((top, bottom), 0)

        single = M[0, self.index_single]
        self.S1 += torch.cat((single.real, single.imag))

        cc, ss, cs, sc = blocks(plus[0], minus[0])
        self.S2 += assemble(cc, cs, sc, ss)

        # grad cos(k z) = -k sin(k z), grad sin(k z) = k cos(k z).
        def stiffness(Qp, Qm):
            cc, ss, cs, sc = blocks(Qp, Qm)
            return assemble(ss, -sc, -cs, cc)

        Qp = (self.kk["00"] * plus[1] + (self.kk["01"] + self.kk["10"]) * plus[2] + self.kk["11"] * plus[3])
        Qm = (self.kk["00"] * minus[1] + (self.kk["01"] + self.kk["10"]) * minus[2] + self.kk["11"] * minus[3])
        self.K["tensor"] += stiffness(Qp, Qm)
        self.K["constant"] += stiffness(self.k_a0_k * plus[0], self.k_a0_k * minus[0])
        self.snapshots += 1
