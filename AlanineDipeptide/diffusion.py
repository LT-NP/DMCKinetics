"""Diffusion tensor a(phi, psi): binned estimate, Fourier fit, and constant."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DiffusionGrid:
    """Bin-averaged 2x2 tensors; ``tensor[j, i]`` is at ``(phi[i], psi[j])``."""

    phi: np.ndarray
    psi: np.ndarray
    counts: np.ndarray
    tensor: np.ndarray
    support: np.ndarray

    @property
    def points(self):
        """All bin centers as an array of shape ``(number, 2)``."""
        phi_grid, psi_grid = np.meshgrid(self.phi, self.psi)
        return np.column_stack((phi_grid.ravel(), psi_grid.ravel()))


def bin_centers(edges):
    """Midpoints between neighboring bin edges."""
    return 0.5 * (edges[:-1] + edges[1:])


def estimate_diffusion(phi, psi, samples, *, bins, min_count=1):
    """Average the per-frame tensors in each (phi, psi) bin and symmetrize."""
    values = np.asarray(samples, dtype=np.float64)
    edges = np.linspace(-np.pi, np.pi, int(bins) + 1)
    counts = np.histogram2d(phi, psi, bins=[edges, edges])[0].T
    support = counts >= int(min_count)

    tensor = np.full((int(bins), int(bins), 2, 2), np.nan, dtype=np.float64)
    for i in range(2):
        for j in range(2):
            component_sum = np.histogram2d(
                phi, psi, bins=[edges, edges], weights=values[:, i, j]
            )[0].T
            tensor[..., i, j][support] = component_sum[support] / counts[support]
    cross = 0.5 * (tensor[..., 0, 1] + tensor[..., 1, 0])
    tensor[..., 0, 1] = cross
    tensor[..., 1, 0] = cross
    return DiffusionGrid(bin_centers(edges), bin_centers(edges), counts, tensor, support)


def half_lattice_modes(order):
    """Integer frequency pairs up to ``order``, one of each +/- pair."""
    return np.asarray([
        (k_phi, k_psi)
        for k_phi in range(0, order + 1)
        for k_psi in range(-order, order + 1)
        if k_phi > 0 or (k_phi == 0 and k_psi > 0)
    ], dtype=np.float64)


class FourierDiffusion:
    """Symmetric 2x2 tensor field written as a periodic Fourier series.

    The three unique components share the basis 1, cos(k.z), sin(k.z) with
    integer frequencies up to ``order``.
    """

    def __init__(self, order, ridge):
        self.order = int(order)
        self.ridge = float(ridge)
        self.modes = half_lattice_modes(self.order)
        self.coefficients = None

    @property
    def n_features(self):
        return 1 + 2 * len(self.modes)

    def features(self, points):
        phase = np.asarray(points, dtype=np.float64) @ self.modes.T
        return np.concatenate(
            (np.ones((len(phase), 1), dtype=np.float64), np.cos(phase), np.sin(phase)),
            axis=1,
        )

    def feature_gradients(self, points):
        phase = np.asarray(points, dtype=np.float64) @ self.modes.T
        zero = np.zeros((len(phase), 1, 2), dtype=np.float64)
        grad_cos = -np.sin(phase)[..., None] * self.modes[None, ...]
        grad_sin = np.cos(phase)[..., None] * self.modes[None, ...]
        return np.concatenate((zero, grad_cos, grad_sin), axis=1)

    def fit(self, points, tensors, sample_weight):
        """Weighted ridge least squares; the constant term is not penalized."""
        tensors = np.asarray(tensors, dtype=np.float64)
        cross = 0.5 * (tensors[..., 0, 1] + tensors[..., 1, 0])
        target = np.stack((tensors[..., 0, 0], cross, tensors[..., 1, 1]), axis=-1)
        weight = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        weight = weight / float(weight.sum())
        design = self.features(points)
        gram = design.T @ (weight[:, None] * design)
        rhs = design.T @ (weight[:, None] * target)
        penalty = np.eye(self.n_features, dtype=np.float64)
        penalty[0, 0] = 0.0
        self.coefficients = np.linalg.solve(gram + self.ridge * penalty, rhs)
        return self

    def predict(self, points):
        """Fitted tensor at each point, shape ``(number, 2, 2)``."""
        components = self.features(points) @ self.coefficients
        out = np.empty((*components.shape[:-1], 2, 2), dtype=np.float64)
        out[..., 0, 0] = components[..., 0]
        out[..., 0, 1] = components[..., 1]
        out[..., 1, 0] = components[..., 1]
        out[..., 1, 1] = components[..., 2]
        return out

    def gradient(self, points):
        """Angle derivatives, shape ``(number, 2, 2, 2)``; last axis is phi/psi."""
        component_gradient = np.einsum(
            "npk,pc->nck", self.feature_gradients(points), self.coefficients
        )
        out = np.empty((component_gradient.shape[0], 2, 2, 2), dtype=np.float64)
        out[:, 0, 0, :] = component_gradient[:, 0, :]
        out[:, 0, 1, :] = component_gradient[:, 1, :]
        out[:, 1, 0, :] = component_gradient[:, 1, :]
        out[:, 1, 1, :] = component_gradient[:, 2, :]
        return out


def fit_fourier_diffusion(grid, *, order, ridge):
    """Fit the Fourier tensor to the supported bins, weighted by bin counts."""
    support = grid.support.ravel()
    return FourierDiffusion(order, ridge).fit(
        grid.points[support],
        grid.tensor.reshape(-1, 2, 2)[support],
        sample_weight=grid.counts.ravel()[support],
    )


class ConstantDiffusion:
    """A position-independent symmetric tensor."""

    def __init__(self, tensor):
        tensor = np.asarray(tensor, dtype=float)
        self.tensor = 0.5 * (tensor + tensor.T)

    def predict(self, points):
        return np.broadcast_to(self.tensor, (len(points), 2, 2)).copy()
