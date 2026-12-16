"""Reversible gEDMD with residue-state features (in addition to Fourier functions).

The slowest MD process is helix formation, a cooperative change of residue
states along the chain. Fourier functions of the torsions represent it only
slowly (``basis_study.py``). Here each residue gets smooth memberships of four
states, alphaR, beta, PPII and alphaL (a softmax of von Mises scores in
(phi, psi)), and the basis is built from them:

- the memberships of every residue (3 independent per residue);
- products of memberships of neighbouring residues, and of three consecutive;
- helical segments: products of alphaR memberships over every window of
  2-8 consecutive residues;
- powers 1-4 of the smooth helix count (sum of alphaR memberships);

optionally joined with a structured Fourier set (``gedmd.structured_frequencies``).
Gradients come from forward-mode autodiff, so any differentiable feature can
be added. The Galerkin matrices are ``M = E[f f^T]`` and
``D = E[s (J a0 J^T)]`` for the Jacobian ``J`` of the features, and the solve
(``gedmd.solve``) keeps the constant exactly, as for the Fourier bases.
"""

import math

import numpy as np
import torch
from torch.func import jacfwd, vmap

# Centres (degrees) of the residue states and the von Mises concentration.
STATES = {"alphaR": (-63.0, -43.0), "beta": (-120.0, 130.0), "PPII": (-70.0, 145.0), "alphaL": (60.0, 40.0)}
KAPPA = 2.0


class ResidueStateFeatures(torch.nn.Module):
    def __init__(self, *, states=True, pairs=True, triples=True, segments=True, powers=4, frequencies=None,
                 kappa=KAPPA):
        super().__init__()
        centres = torch.tensor([[math.radians(a), math.radians(b)] for a, b in STATES.values()])
        self.register_buffer("centres", centres)
        self.kappa = kappa
        self.states, self.pairs, self.triples, self.segments, self.powers = states, pairs, triples, segments, powers
        k = torch.zeros((0, 16)) if frequencies is None else torch.as_tensor(frequencies, dtype=torch.float32)
        self.register_buffer("k", k)

    def memberships(self, z):
        """(..., 8 residues, 4 states), summing to one over states."""
        phi, psi = z[..., :8], z[..., 8:]
        score = self.kappa * (torch.cos(phi[..., None] - self.centres[:, 0])
                              + torch.cos(psi[..., None] - self.centres[:, 1]))
        return torch.softmax(score, dim=-1)

    def forward(self, z):
        """Features of one configuration z (16,) -> (F,); vmapped by the callers."""
        m = self.memberships(z)                      # (8, 4)
        free = m[:, :3]                              # the fourth is 1 - sum
        parts = [free.reshape(-1)] if self.states else []
        if self.pairs:
            parts.append((free[:-1, :, None] * free[1:, None, :]).reshape(-1))
        if self.triples:
            parts.append((free[:-2, :, None, None] * free[1:-1, None, :, None]
                          * free[2:, None, None, :]).reshape(-1))
        helix = m[:, 0]
        if self.segments:
            for length in range(2, 9):
                windows = helix.unfold(0, length, 1)  # (9 - length, length)
                parts.append(windows.prod(-1))
        if self.powers:
            count = helix.sum()
            parts.append(torch.stack([count ** p for p in range(1, self.powers + 1)]) / 8.0 ** torch.arange(
                1, self.powers + 1, device=z.device))
        if len(self.k):
            phase = self.k @ z
            parts += [torch.cos(phase), torch.sin(phase)]
        return torch.cat(parts)


class FeatureAccumulator:
    """Pooled M and D for a feature module; ``add`` takes angle batches."""

    def __init__(self, features, a0, *, state_coefficients=None, device="cuda", batch=2000):
        self.features = features.to(device)
        self.device, self.batch = device, batch
        self.chol = torch.linalg.cholesky(torch.as_tensor(a0, dtype=torch.float32, device=device))
        self.coefficients = None if state_coefficients is None else torch.as_tensor(
            state_coefficients, dtype=torch.float32, device=device)
        n = self.features(torch.zeros(16, device=device)).numel()
        self.n = n
        self.mass = torch.zeros((n + 1, n + 1), dtype=torch.float64, device=device)
        self.dirichlet = torch.zeros((n + 1, n + 1), dtype=torch.float64, device=device)
        self.count = 0
        self._value = vmap(self.features)
        self._jacobian = vmap(jacfwd(self.features))

    def add(self, angles):
        angles = torch.as_tensor(angles, dtype=torch.float32, device=self.device)
        for start in range(0, len(angles), self.batch):
            z = angles[start:start + self.batch]
            values = torch.cat((torch.ones(len(z), 1, device=self.device), self._value(z)), 1)
            jac = self._jacobian(z) @ self.chol                         # (B, F, 16): J chol(a0)
            if self.coefficients is not None:
                d = 16
                s = (self.coefficients[0] + torch.cos(z) @ self.coefficients[1:1 + d]
                     + torch.sin(z) @ self.coefficients[1 + d:])
                jac = jac * torch.sqrt(s)[:, None, None]
            g = jac.transpose(1, 2).reshape(-1, self.n)                # (B * 16, F)
            self.mass += (values.T @ values).double()
            self.dirichlet[1:, 1:] += (g.T @ g).double()
            self.count += len(z)

    def matrices(self):
        return ((self.mass / self.count).cpu().numpy(), (self.dirichlet / self.count).cpu().numpy())


def residue_frequencies(order):
    """Canonical 2D integer frequencies (k_phi, k_psi), max |k| <= order, nonzero."""
    pairs = [(a, b) for a in range(-order, order + 1) for b in range(-order, order + 1)
             if (a, b) != (0, 0) and (a > 0 or (a == 0 and b > 0))]
    return np.array(pairs, dtype=np.float32)


def residue_eigenfunctions(samples, a0, *, order=8, n_functions=3, cutoff=1e-8):
    """Slowest one-residue gEDMD eigenfunctions on each residue's (phi, psi) marginal.

    Returns, per residue, the coefficients (on centred cos/sin features) and the
    feature means, for ``ResidueProductFeatures``.
    """
    from DecaAlanine.gedmd import solve
    k2 = residue_frequencies(order)
    out = []
    for i in range(8):
        z = np.asarray(samples, dtype=np.float64)[:, [i, 8 + i]]
        block = a0[np.ix_([i, 8 + i], [i, 8 + i])]
        phase = z @ k2.T
        c, s = np.cos(phase), np.sin(phase)
        values = np.concatenate((np.ones((len(z), 1)), c, s), 1)
        mass = values.T @ values / len(z)
        metric = k2 @ block @ k2.T
        n = len(k2)
        dirichlet = np.zeros_like(mass)
        dirichlet[1:1 + n, 1:1 + n] = metric * (s.T @ s) / len(z)
        dirichlet[1 + n:, 1 + n:] = metric * (c.T @ c) / len(z)
        dirichlet[1:1 + n, 1 + n:] = -metric * (s.T @ c) / len(z)
        dirichlet[1 + n:, 1:1 + n] = dirichlet[1:1 + n, 1 + n:].T
        rates, _, coefficients, mean = solve(mass, dirichlet, cutoff=cutoff, n_modes=n_functions,
                                             return_vectors=True)
        out.append(dict(rates=rates, coefficients=coefficients, mean=mean))
    return k2, out


class ResidueProductFeatures(torch.nn.Module):
    """Products of one-residue slow functions, optionally with Fourier functions.

    phi_ik (residue i, function k) are the one-residue eigenfunctions; features
    are phi_ik, phi_ik phi_jl for residue pairs (``pairs``: "neighbour" or
    "all"), and phi_ik phi_jl phi_mn for consecutive triples (``triples``).
    """

    def __init__(self, k2, residues, *, pairs="all", triples=True, quads=False, frequencies=None):
        super().__init__()
        self.register_buffer("k2", torch.as_tensor(k2))
        self.register_buffer("coefficients", torch.as_tensor(
            np.stack([r["coefficients"] for r in residues]), dtype=torch.float32))      # (8, 2n, K)
        self.register_buffer("mean", torch.as_tensor(np.stack([r["mean"] for r in residues]), dtype=torch.float32))
        self.pairs, self.triples, self.quads = pairs, triples, quads
        k = torch.zeros((0, 16)) if frequencies is None else torch.as_tensor(frequencies, dtype=torch.float32)
        self.register_buffer("k", k)
        if pairs == "all":
            index = [(i, j) for i in range(8) for j in range(i + 1, 8)]
        elif pairs == "neighbour":
            index = [(i, i + 1) for i in range(7)]
        else:
            index = []
        self.pair_index = index

    def one_body(self, z):
        phase = torch.stack([z[[i, 8 + i]] for i in range(8)]) @ self.k2.T          # (8, n)
        values = torch.cat((torch.cos(phase), torch.sin(phase)), -1) - self.mean     # (8, 2n)
        return torch.einsum("in,ink->ik", values, self.coefficients)                 # (8, K)

    def forward(self, z):
        f = self.one_body(z)
        parts = [f.reshape(-1)]
        for i, j in self.pair_index:
            parts.append((f[i][:, None] * f[j][None, :]).reshape(-1))
        if self.triples:
            parts.append((f[:-2, :, None, None] * f[1:-1, None, :, None] * f[2:, None, None, :]).reshape(-1))
        if self.quads:
            parts.append((f[:-3, :, None, None, None] * f[1:-2, None, :, None, None]
                          * f[2:-1, None, None, :, None] * f[3:, None, None, None, :]).reshape(-1))
        if len(self.k):
            phase = self.k @ z
            parts += [torch.cos(phase), torch.sin(phase)]
        return torch.cat(parts)
