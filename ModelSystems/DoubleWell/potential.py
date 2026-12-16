"""Analytic 1D double well and its log-transform quantum potential."""

from typing import Any

import numpy as np
from scipy.linalg import norm


class DoubleWellMDPotential:
    """Use V=K(x²-1)² and Vq=beta*|grad V|²/4-Laplacian(V)/2."""

    def __init__(self, K=1.0, beta=1.0):
        self.K = K
        self.beta = beta
        self.d = 1

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the potential at positions `x`."""
        x = self._format_input(x, expected_dim=self.d)
        grad = self._md_gradient(x)
        lap = self._md_laplacian(x)
        return -0.5 * lap + (self.beta / 4.0) * norm(grad, axis=1) ** 2

    def _format_input(self, x: Any, *, expected_dim: int, dtype=None):
        """Normalize input to shape (m, expected_dim)."""
        x_arr = np.asarray(x, dtype=dtype) if dtype is not None else np.asarray(x)
        if x_arr.ndim == 0:
            x_arr = x_arr.reshape(1, 1)
        elif x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        if x_arr.shape[-1] != expected_dim:
            raise ValueError(
                f"x has shape {x_arr.shape}; expected (..., {expected_dim})."
            )
        return x_arr

    def _md_potential(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the classical potential V=K(x²-1)²."""
        x = self._format_input(x, expected_dim=self.d)
        V = (self.K * (x**2 - 1) ** 2)[:, 0]
        # Return a scalar for a single sample.
        if V.shape[0] == 1:
            return V[0]
        else:
            return V

    def _md_gradient(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the gradient of the classical potential."""
        x = self._format_input(x, expected_dim=self.d)
        return 4.0 * self.K * x * (x**2 - 1.0)

    def _md_laplacian(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the Laplacian of the classical potential."""
        x = self._format_input(x, expected_dim=self.d)
        lap = (4.0 * self.K * (3.0 * x**2 - 1.0))[:, 0]
        # Return a scalar for a single sample.
        if lap.shape[0] == 1:
            return lap[0]
        else:
            return lap
