"""Constant and state-dependent diffusion tensors on the 16 torsions.

The constant tensor ``a0`` is the mean of the per-frame mass-metric tensors.
The state-dependent tensor rescales it, ``a(z) = s(z) a0``, with a scalar
Fourier series ``s`` fitted to ``<Sigma_i, a0>_F / |a0|_F^2``.
"""

import numpy as np
import torch


def mean_tensor(tensor_runs, coarse_order):
    """Average every deposited (16, 16, frames) tensor in the coarse order."""
    dimension = len(coarse_order)
    a0 = np.zeros((dimension, dimension), dtype=np.float64)
    count = 0
    for tensor_run in tensor_runs:
        deposited_sum = np.sum(tensor_run, axis=2, dtype=np.float64)
        a0 += deposited_sum[np.ix_(coarse_order, coarse_order)]
        count += tensor_run.shape[2]
    a0 /= count
    a0 = 0.5 * (a0 + a0.T)
    if np.linalg.eigvalsh(a0)[0] <= 0.0:
        raise RuntimeError("The mean projected tensor is not positive definite.")
    return a0


def state_features(points):
    """Return an intercept and one cosine/sine pair per torsion."""
    return np.column_stack((np.ones(len(points)), np.cos(points), np.sin(points)))


def fit_state_scale(points, tensors, a0, train, *, ridge):
    """Ridge fit of s(z); the ridge grows only if needed to keep s(z) > 0."""
    dimension = len(a0)
    targets = np.einsum("nij,ij->n", tensors, a0) / np.sum(a0 * a0)
    if not np.all(np.isfinite(targets)):
        raise ValueError("State-dependent diffusion targets must be finite.")
    features = state_features(points)[train]
    train_targets = targets[train]
    for ridge_used in ridge * 10.0 ** np.arange(7):
        penalty = ridge_used * np.eye(features.shape[1])
        penalty[0, 0] = 0.0
        coefficients = np.linalg.solve(
            features.T @ features / len(features) + penalty,
            features.T @ train_targets / len(features),
        )
        cosine, sine = coefficients[1:1 + dimension], coefficients[1 + dimension:]
        lower_bound = coefficients[0] - np.sum(np.hypot(cosine, sine))
        if lower_bound > 0.0:
            return coefficients, float(ridge_used), float(lower_bound)
    raise RuntimeError("Could not fit a globally positive state scale.")


def state_scale_values(points, coefficients):
    """NumPy evaluation of s(z) for the gEDMD Dirichlet matrices."""
    dimension = points.shape[1]
    return (coefficients[0] + np.cos(points) @ coefficients[1:1 + dimension]
            + np.sin(points) @ coefficients[1 + dimension:])


class StateDiffusion:
    """Torch fields of a(z) = s(z) a0 for DMC."""

    def __init__(self, a0, coefficients, *, dtype, device):
        self.dimension = len(a0)
        self.coefficients = coefficients
        self.a0 = torch.as_tensor(a0, dtype=dtype, device=device)
        self.a0_cholesky = torch.linalg.cholesky(self.a0)

    def _coefficients(self, points):
        coefficients = torch.as_tensor(self.coefficients, dtype=points.dtype, device=points.device)
        return coefficients[0], coefficients[1:1 + self.dimension], coefficients[1 + self.dimension:]

    def scale(self, points):
        """Evaluate the globally positive scalar modulation s(z)."""
        constant, cosine, sine = self._coefficients(points)
        return constant + torch.cos(points) @ cosine + torch.sin(points) @ sine

    def tensor(self, points):
        """Return A(z) = s(z) a0 for a batch of configurations."""
        return self.scale(points)[:, None, None] * self.a0[None, :, :]

    def scale_gradient(self, points):
        """Evaluate the analytic gradient of s(z)."""
        _, cosine, sine = self._coefficients(points)
        return -torch.sin(points) * cosine + torch.cos(points) * sine

    def divergence(self, points):
        """Return div(A) = a0 grad(s) using the row-divergence convention."""
        return self.scale_gradient(points) @ self.a0.T

    def cholesky(self, points):
        """Return sqrt(s(z)) chol(a0), avoiding per-walker factorizations."""
        return torch.sqrt(self.scale(points))[:, None, None] * self.a0_cholesky[None, :, :]
