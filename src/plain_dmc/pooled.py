"""Pooled reversible gEDMD sums for walker snapshots with a periodic Fourier basis."""

import numpy as np
import torch
from scipy.linalg import eigh


class PooledGedmd:
    """Reversible gEDMD sums over pooled, Boltzmann-reweighted walker snapshots.

    The basis is the complete periodic Fourier space of ``order`` (constant
    plus sine/cosine pairs). The constant is kept exactly and the remaining
    functions are centred in the pooled measure, as in
    ``estimate_periodic_gedmd_spectrum(..., constant_index=0)``. Each snapshot
    contributes equal total weight. Two stiffness matrices are accumulated:
    the fitted tensor a(z) and a constant tensor a0.
    """

    def __init__(self, modes, constant_tensor, *, beta, device, chunk=25000):
        self.modes = torch.as_tensor(modes, dtype=torch.float64, device=device)
        self.a0 = torch.as_tensor(constant_tensor, dtype=torch.float64, device=device)
        self.beta, self.chunk = float(beta), int(chunk)
        p = 2 * len(self.modes)
        zeros = lambda *shape: torch.zeros(shape, dtype=torch.float64, device=device)
        self.snapshots = 0
        self.S1, self.S2 = zeros(p), zeros(p, p)
        self.K = {"tensor": zeros(p, p), "constant": zeros(p, p)}

    def add(self, z, tensor, log_weight):
        """Add one snapshot (walkers, fitted tensor at walkers, log Boltzmann weights)."""
        w = torch.exp(log_weight.double() - log_weight.max())
        w = w / w.sum()
        for start in range(0, len(z), self.chunk):
            sl = slice(start, start + self.chunk)
            phase = z[sl].double() @ self.modes.T
            cos, sin = torch.cos(phase), torch.sin(phase)
            values = torch.cat((cos, sin), 1)
            grads = torch.cat((-sin[..., None] * self.modes, cos[..., None] * self.modes), 1)
            weighted = grads * w[sl, None, None]
            flat = weighted.permute(1, 0, 2).reshape(len(values[0]), -1)
            a = tensor[sl].double().view(-1, 2, 2)
            a = 0.5 * (a + a.transpose(1, 2))
            self.S1 += w[sl] @ values
            self.S2 += (values * w[sl, None]).T @ values
            self.K["tensor"] += flat @ torch.einsum("nij,nqj->niq", a, grads).reshape(-1, flat.shape[0])
            self.K["constant"] += flat @ torch.einsum("ij,nqj->niq", self.a0, grads).reshape(-1, flat.shape[0])
        self.snapshots += 1

    def merged(self, others):
        """A new accumulator holding the sums of ``others`` (all replicas pooled)."""
        total = PooledGedmd(self.modes.cpu().numpy(), self.a0.cpu().numpy(), beta=self.beta,
                            device=self.modes.device, chunk=self.chunk)
        for other in others:
            total.snapshots += other.snapshots
            total.S1 += other.S1
            total.S2 += other.S2
            for key in total.K:
                total.K[key] += other.K[key]
        return total

    def rates(self, diffusion="tensor", *, n_modes=8, mass_tolerance=1e-9, ridge=1e-10):
        """Leading eigenvalues including the exact stationary zero."""
        if self.snapshots == 0:
            raise ValueError("No snapshots have been accumulated")
        mean = self.S1 / self.snapshots
        mass = (self.S2 / self.snapshots - torch.outer(mean, mean)).cpu().numpy()
        stiffness = (self.K[diffusion] / self.snapshots).cpu().numpy() / self.beta
        mass, stiffness = 0.5 * (mass + mass.T), 0.5 * (stiffness + stiffness.T)
        values, vectors = eigh(mass)
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
        keep = values / max(1.0, values[0]) >= mass_tolerance
        whitening = vectors[:, keep] / np.sqrt(values[keep] + ridge)
        reduced = whitening.T @ stiffness @ whitening
        eigenvalues = np.sort(eigh(0.5 * (reduced + reduced.T), eigvals_only=True))
        threshold = max(1e-12, 10 * ridge)
        if eigenvalues[0] < -threshold:
            raise np.linalg.LinAlgError(f"Negative reversible eigenvalue {eigenvalues[0]:.3g}")
        eigenvalues = np.maximum(eigenvalues, 0.0)
        return np.r_[0.0, eigenvalues][:n_modes], int(keep.sum()) + 1
