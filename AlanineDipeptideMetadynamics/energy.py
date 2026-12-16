"""Smooth periodic Fourier model for a two-angle free-energy surface."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .diffusion import _half_lattice_modes
from .quantum import EnergyDerivatives
from .loading import GAS_CONSTANT_KJ_MOL_K, PlumedFreeEnergy


@dataclass
class PeriodicFourierEnergy:
    """A scalar Fourier series on the ``(phi, psi)`` torus.

    The model is

    ``c0 + sum_k [c_cos(k) cos(k @ z) + c_sin(k) sin(k @ z)]``.

    Supplying gradient targets is optional.  When supplied, ``gradient_weight``
    controls their contribution relative to the value residuals.
    """

    order: int = 10
    ridge: float = 1.0e-6
    gradient_weight: float = 0.05

    def __post_init__(self) -> None:
        self.order = int(self.order)
        self.ridge = float(self.ridge)
        self.gradient_weight = float(self.gradient_weight)
        if self.ridge < 0.0:
            raise ValueError("ridge must be nonnegative")
        if self.gradient_weight < 0.0:
            raise ValueError("gradient_weight must be nonnegative")
        self.modes = _half_lattice_modes(self.order)
        self.coefficients: np.ndarray | None = None

    @property
    def n_features(self) -> int:
        return 1 + 2 * len(self.modes)

    @staticmethod
    def _points(points: np.ndarray) -> np.ndarray:
        z = np.asarray(points, dtype=np.float64)
        if z.ndim != 2 or z.shape[1] != 2:
            raise ValueError(f"Expected points with shape (number, 2), got {z.shape}.")
        return z

    def features(self, points: np.ndarray) -> np.ndarray:
        z = self._points(points)
        phase = z @ self.modes.T
        return np.concatenate(
            (
                np.ones((len(z), 1), dtype=float),
                np.cos(phase),
                np.sin(phase),
            ),
            axis=1,
        )

    def feature_gradients(self, points: np.ndarray) -> np.ndarray:
        z = self._points(points)
        phase = z @ self.modes.T
        zero = np.zeros((len(z), 1, 2), dtype=float)
        cosine = -np.sin(phase)[..., None] * self.modes[None, ...]
        sine = np.cos(phase)[..., None] * self.modes[None, ...]
        return np.concatenate((zero, cosine, sine), axis=1)

    def fit(
        self,
        points: np.ndarray,
        values: np.ndarray,
        *,
        gradients: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> "PeriodicFourierEnergy":
        z = self._points(points)
        target = np.asarray(values, dtype=float).reshape(-1)
        if target.shape != (len(z),) or not np.isfinite(target).all():
            raise ValueError("values must contain one finite value per point")

        if sample_weight is None:
            weight = np.full(len(z), 1.0 / len(z), dtype=float)
        else:
            weight = np.asarray(sample_weight, dtype=float).reshape(-1)
            if weight.shape != (len(z),) or np.any(weight < 0.0):
                raise ValueError("sample_weight must be nonnegative with one value per point")
            if not np.isfinite(weight).all() or weight.sum() <= 0.0:
                raise ValueError("sample_weight must have a finite positive sum")
            weight /= weight.sum()

        design = self.features(z)
        gram = design.T @ (weight[:, None] * design)
        rhs = design.T @ (weight * target)

        if gradients is not None and self.gradient_weight > 0.0:
            gradient_target = np.asarray(gradients, dtype=float)
            if gradient_target.shape != (len(z), 2):
                raise ValueError(f"Expected gradients with shape {(len(z), 2)}")
            if not np.isfinite(gradient_target).all():
                raise ValueError("gradient targets must be finite")
            gradient_design = self.feature_gradients(z)
            gram += self.gradient_weight * np.einsum(
                "npk,nqk,n->pq",
                gradient_design,
                gradient_design,
                weight,
            )
            rhs += self.gradient_weight * np.einsum(
                "npk,nk,n->p",
                gradient_design,
                gradient_target,
                weight,
            )

        penalty = np.eye(self.n_features)
        penalty[0, 0] = 0.0
        self.coefficients = np.linalg.solve(gram + self.ridge * penalty, rhs)
        return self

    def _require_fit(self) -> np.ndarray:
        if self.coefficients is None:
            raise RuntimeError("Call fit before evaluating the Fourier energy model.")
        return self.coefficients

    def predict(self, points: np.ndarray) -> np.ndarray:
        return self.features(points) @ self._require_fit()

    def gradient(self, points: np.ndarray) -> np.ndarray:
        return np.einsum(
            "npk,p->nk",
            self.feature_gradients(points),
            self._require_fit(),
        )

    def hessian(self, points: np.ndarray) -> np.ndarray:
        z = self._points(points)
        coefficient = self._require_fit()
        n_modes = len(self.modes)
        cosine_coefficient = coefficient[1 : 1 + n_modes]
        sine_coefficient = coefficient[1 + n_modes :]
        phase = z @ self.modes.T
        scalar = (
            -np.cos(phase) * cosine_coefficient[None, :]
            - np.sin(phase) * sine_coefficient[None, :]
        )
        return np.einsum("nm,mi,mj->nij", scalar, self.modes, self.modes)

    def derivatives(self, points: np.ndarray) -> EnergyDerivatives:
        z = self._points(points)
        return EnergyDerivatives(
            energy=self.predict(z),
            gradient=self.gradient(z),
            hessian=self.hessian(z),
        )


def fit_periodic_free_energy(
    surface: PlumedFreeEnergy,
    *,
    temperature_k: float = 300.0,
    order: int = 10,
    ridge: float = 1.0e-6,
    gradient_weight: float = 0.05,
) -> PeriodicFourierEnergy:
    """Fit dimensionless ``beta F`` and, when available, its PLUMED gradient."""
    dimensionless = surface.dimensionless(temperature_k)
    gradient = None
    if surface.gradient_kj_mol is not None:
        thermal_energy = GAS_CONSTANT_KJ_MOL_K * float(temperature_k)
        gradient = surface.gradient_kj_mol.reshape(-1, 2) / thermal_energy

    return PeriodicFourierEnergy(
        order=order,
        ridge=ridge,
        gradient_weight=gradient_weight,
    ).fit(
        surface.points,
        dimensionless.ravel(),
        gradients=gradient,
    )
