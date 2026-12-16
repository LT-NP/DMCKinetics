"""Fit a smooth diffusion tensor to two periodic angles.

Each tensor component is written as a finite sum of sine and cosine functions.
This makes the fitted tensor and its derivatives periodic and smooth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _half_lattice_modes(order: int) -> np.ndarray:
    """Make the unique integer frequency pairs up to the chosen order.

    Only one pair from each positive-negative pair is needed because both sine
    and cosine are included in the model.
    """
    order = int(order)
    if order < 1:
        raise ValueError("order must be at least 1")

    modes = [
        (k_phi, k_psi)
        for k_phi in range(0, order + 1)
        for k_psi in range(-order, order + 1)
        if k_phi > 0 or (k_phi == 0 and k_psi > 0)
    ]
    return np.asarray(modes, dtype=np.float64)


def _symmetric_components(tensor: np.ndarray) -> np.ndarray:
    """Keep the two diagonal values and the averaged off-diagonal value."""
    arr = np.asarray(tensor, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-2:] != (2, 2):
        raise ValueError(f"Expected trailing tensor shape (2, 2), got {arr.shape}.")
    cross = 0.5 * (arr[..., 0, 1] + arr[..., 1, 0])
    return np.stack((arr[..., 0, 0], cross, arr[..., 1, 1]), axis=-1)


def _components_to_tensor(components: np.ndarray) -> np.ndarray:
    """Turn three component values back into symmetric 2 by 2 matrices."""
    comp = np.asarray(components, dtype=np.float64)
    if comp.ndim < 1 or comp.shape[-1] != 3:
        raise ValueError(f"Expected trailing component dimension 3, got {comp.shape}.")
    out = np.empty((*comp.shape[:-1], 2, 2), dtype=np.float64)
    out[..., 0, 0] = comp[..., 0]
    out[..., 0, 1] = comp[..., 1]
    out[..., 1, 0] = comp[..., 1]
    out[..., 1, 1] = comp[..., 2]
    return out


@dataclass
class PeriodicFourierDiffusion:
    """Fit a smooth 2 by 2 tensor to phi and psi.

    ``order`` controls the largest integer frequency. ``ridge`` controls a
    small penalty used during the least-squares fit.
    """

    order: int = 6
    ridge: float = 1.0e-6

    def __post_init__(self) -> None:
        """Check the settings and prepare the Fourier frequency pairs."""
        self.order = int(self.order)
        self.ridge = float(self.ridge)
        if self.ridge < 0.0:
            raise ValueError("ridge must be nonnegative")
        self.modes = _half_lattice_modes(self.order)
        self.coefficients: np.ndarray | None = None

    @property
    def n_features(self) -> int:
        """Return the number of constant, sine, and cosine functions."""
        return 1 + 2 * len(self.modes)

    @staticmethod
    def _points(points: np.ndarray) -> np.ndarray:
        """Check and return an array of ``(phi, psi)`` pairs."""
        z = np.asarray(points, dtype=np.float64)
        if z.ndim != 2 or z.shape[1] != 2:
            raise ValueError(f"Expected points with shape (n, 2), got {z.shape}.")
        return z

    def features(self, points: np.ndarray) -> np.ndarray:
        """Evaluate every Fourier function at each supplied angle pair.

        The returned array has one row per point and one column per feature.
        """
        z = self._points(points)
        phase = z @ self.modes.T
        return np.concatenate(
            (
                np.ones((len(z), 1), dtype=np.float64),
                np.cos(phase),
                np.sin(phase),
            ),
            axis=1,
        )

    def feature_gradients(self, points: np.ndarray) -> np.ndarray:
        """Evaluate the phi and psi derivative of every Fourier function.

        The last axis of the result contains the phi and psi derivatives.
        """
        z = self._points(points)
        phase = z @ self.modes.T
        zero = np.zeros((len(z), 1, 2), dtype=np.float64)
        grad_cos = -np.sin(phase)[..., None] * self.modes[None, ...]
        grad_sin = np.cos(phase)[..., None] * self.modes[None, ...]
        return np.concatenate((zero, grad_cos, grad_sin), axis=1)

    def fit(
        self,
        points: np.ndarray,
        tensors: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
    ) -> "PeriodicFourierDiffusion":
        """Fit the three unique tensor values at the supplied points.

        Optional sample weights control the influence of each point. The
        constant term is not reduced by the ridge penalty.
        """
        z = self._points(points)
        target = _symmetric_components(tensors)
        if target.shape != (len(z), 3):
            raise ValueError(
                f"Expected tensors with shape ({len(z)}, 2, 2), got {np.shape(tensors)}."
            )
        if not np.isfinite(target).all():
            raise ValueError("Tensor targets must be finite.")

        if sample_weight is None:
            weight = np.ones(len(z), dtype=np.float64)
        else:
            weight = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            if weight.shape != (len(z),):
                raise ValueError("sample_weight must have one entry per point.")
            if not np.isfinite(weight).all() or np.any(weight < 0.0):
                raise ValueError("sample_weight must be finite and nonnegative.")
        weight_sum = float(weight.sum())
        if weight_sum <= 0.0:
            raise ValueError("sample_weight must have positive total weight.")
        weight = weight / weight_sum

        design = self.features(z)
        gram = design.T @ (weight[:, None] * design)
        rhs = design.T @ (weight[:, None] * target)
        penalty = np.eye(self.n_features, dtype=np.float64)
        penalty[0, 0] = 0.0  # Do not shrink the mean tensor.
        self.coefficients = np.linalg.solve(
            gram + self.ridge * penalty,
            rhs,
        )
        return self

    def _require_fit(self) -> np.ndarray:
        """Return the coefficients, or explain that the model is not fitted."""
        if self.coefficients is None:
            raise RuntimeError("Call fit before evaluating the Fourier diffusion model.")
        return self.coefficients

    def predict(self, points: np.ndarray) -> np.ndarray:
        """Return one symmetric 2 by 2 fitted tensor for each point."""
        components = self.features(points) @ self._require_fit()
        return _components_to_tensor(components)

    def gradient(self, points: np.ndarray) -> np.ndarray:
        """Return the phi and psi derivatives of every tensor component.

        The result has shape ``(number, 2, 2, 2)``. Its last axis selects the
        derivative with respect to phi or psi.
        """
        component_gradient = np.einsum(
            "npk,pc->nck",
            self.feature_gradients(points),
            self._require_fit(),
        )
        n = component_gradient.shape[0]
        out = np.empty((n, 2, 2, 2), dtype=np.float64)
        out[:, 0, 0, :] = component_gradient[:, 0, :]
        out[:, 0, 1, :] = component_gradient[:, 1, :]
        out[:, 1, 0, :] = component_gradient[:, 1, :]
        out[:, 1, 1, :] = component_gradient[:, 2, :]
        return out

    def predict_with_gradient(
        self, points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the fitted tensors and their phi and psi derivatives."""
        return self.predict(points), self.gradient(points)
