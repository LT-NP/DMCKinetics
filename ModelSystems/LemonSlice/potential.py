"""Analytic 2D LemonSlice and its log-transform quantum potential."""

from typing import Any

import numpy as np
from scipy.linalg import norm


class LemonSliceMDPotential:
    """Classical potential F=cos(4phi)+sec(phi/2)+10(r-1)²+1/r and its quantum transform."""

    def __init__(self, *, beta=1.0, eps=1e-12):
        self.beta = float(beta)
        self.eps = float(eps)
        self.d = 2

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

    def _polar_np(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (r, φ) for x of shape (m, 2)."""
        x = self._format_input(x, expected_dim=self.d)
        x1 = x[:, 0]
        x2 = x[:, 1]
        r = np.sqrt(x1 * x1 + x2 * x2)
        phi = np.arctan2(x2, x1)
        return r, phi

    def _safe_denom_np(self, denom: np.ndarray) -> np.ndarray:
        """Guard divisions by small denominators while preserving sign."""
        eps = self.eps
        denom = np.asarray(denom)
        safe = np.where(np.abs(denom) < eps, np.sign(denom) * eps, denom)
        safe = np.where(safe == 0.0, eps, safe)
        return safe

    def _md_potential(self, x: np.ndarray) -> np.ndarray:
        x = self._format_input(x, expected_dim=self.d)
        r, phi = self._polar_np(x)

        r_safe = np.maximum(r, self.eps)
        cos_half_safe = self._safe_denom_np(np.cos(0.5 * phi))

        F = (
            np.cos(4.0 * phi)
            + 1.0 / cos_half_safe
            + 10.0 * (r - 1.0) ** 2
            + 1.0 / r_safe
        )
        return F

    def _md_gradient(self, x: np.ndarray) -> np.ndarray:
        x = self._format_input(x, expected_dim=self.d)
        x1 = x[:, 0]
        x2 = x[:, 1]

        r, phi = self._polar_np(x)
        r_safe = np.maximum(r, self.eps)

        cos_half = np.cos(0.5 * phi)
        sin_half = np.sin(0.5 * phi)
        cos_half_safe = self._safe_denom_np(cos_half)

        sec_half = 1.0 / cos_half_safe
        tan_half = sin_half / cos_half_safe

        # Polar partial derivatives
        F_r = 20.0 * (r - 1.0) - 1.0 / (r_safe * r_safe)
        F_phi = -4.0 * np.sin(4.0 * phi) + 0.5 * sec_half * tan_half

        # Convert to Cartesian:
        # ∇F = F_r e_r + (1/r) F_phi e_φ
        # with e_r=(x/r, y/r), e_φ=(-y/r, x/r)
        inv_r = 1.0 / r_safe
        inv_r2 = inv_r * inv_r

        Fx = F_r * x1 * inv_r - F_phi * x2 * inv_r2
        Fy = F_r * x2 * inv_r + F_phi * x1 * inv_r2
        return np.stack([Fx, Fy], axis=1)

    def _md_laplacian(self, x: np.ndarray) -> np.ndarray:
        x = self._format_input(x, expected_dim=self.d)
        r, phi = self._polar_np(x)
        r_safe = np.maximum(r, self.eps)

        cos_half = np.cos(0.5 * phi)
        sin_half = np.sin(0.5 * phi)
        cos_half_safe = self._safe_denom_np(cos_half)

        sec_half = 1.0 / cos_half_safe
        tan_half = sin_half / cos_half_safe

        F_r = 20.0 * (r - 1.0) - 1.0 / (r_safe * r_safe)
        F_rr = 20.0 + 2.0 / (r_safe * r_safe * r_safe)

        F_phiphi = -16.0 * np.cos(4.0 * phi) + 0.25 * (
            sec_half * (tan_half * tan_half) + (sec_half * sec_half * sec_half)
        )

        inv_r = 1.0 / r_safe
        inv_r2 = inv_r * inv_r

        lap = F_rr + inv_r * F_r + inv_r2 * F_phiphi
        return lap
