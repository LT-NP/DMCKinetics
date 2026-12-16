"""Classical coupled LemonSlice potential and analytic derivatives."""

from typing import Literal

import numpy as np

from ModelSystems.LemonSlice.potential import LemonSliceMDPotential


class CoupledLemonSliceMDPotential(LemonSliceMDPotential):
    """Add epsilon*(r-1)*cos(4*phi) to the LemonSlice potential."""

    def __init__(self, *, beta=1.0, epsilon=4.0, eps=1e-12):
        super().__init__(beta=beta, eps=eps)
        self.epsilon = float(epsilon)

    def potential_polar(self, r: np.ndarray, phi: np.ndarray) -> np.ndarray:
        """Evaluate the classical potential in polar coordinates."""
        r = np.asarray(r, dtype=float)
        phi = np.asarray(phi, dtype=float)
        r_safe = np.maximum(r, self.eps)
        cos4 = np.cos(4.0 * phi)
        cos_half_safe = self._safe_denom_np(np.cos(0.5 * phi))
        return (
            cos4
            + 1.0 / cos_half_safe
            + 10.0 * (r - 1.0) ** 2
            + 1.0 / r_safe
            + self.epsilon * (r - 1.0) * cos4
        )

    def potential_cartesian(self, x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """Evaluate the classical potential in Cartesian coordinates."""
        if y is None:
            xy = self._format_input(x, expected_dim=self.d)
            x1 = xy[:, 0]
            x2 = xy[:, 1]
        else:
            x1 = np.asarray(x, dtype=float)
            x2 = np.asarray(y, dtype=float)
        r = np.sqrt(x1 * x1 + x2 * x2)
        phi = np.arctan2(x2, x1)
        return self.potential_polar(r, phi)

    def potential(
        self,
        first: np.ndarray,
        second: np.ndarray | None = None,
        *,
        coordinates: Literal["cartesian", "polar"] = "cartesian",
    ) -> np.ndarray:
        """Evaluate the classical potential in Cartesian or polar coordinates.

        Parameters
        ----------
        first, second:
            If ``coordinates="cartesian"``, pass either ``(x, y)`` as separate
            arrays or a single array with final dimension 2.  If
            ``coordinates="polar"``, pass either ``(r, phi)`` as separate arrays
            or a single array with final dimension 2.
        coordinates:
            Coordinate system used by the supplied inputs.
        """
        if coordinates == "cartesian":
            return self.potential_cartesian(first, second)
        if coordinates == "polar":
            if second is None:
                r_phi = self._format_input(first, expected_dim=self.d)
                return self.potential_polar(r_phi[:, 0], r_phi[:, 1])
            return self.potential_polar(first, second)
        raise ValueError("coordinates must be 'cartesian' or 'polar'.")

    def angular_derivative(self, r: np.ndarray, phi: np.ndarray) -> np.ndarray:
        """Evaluate ``partial_phi F_epsilon(r, phi)``."""
        r = np.asarray(r, dtype=float)
        phi = np.asarray(phi, dtype=float)
        cos_half_safe = self._safe_denom_np(np.cos(0.5 * phi))
        sec_half = 1.0 / cos_half_safe
        tan_half = np.sin(0.5 * phi) / cos_half_safe
        return (
            -4.0 * (1.0 + self.epsilon * (r - 1.0)) * np.sin(4.0 * phi)
            + 0.5 * sec_half * tan_half
        )

    def _md_potential(self, x: np.ndarray) -> np.ndarray:
        return self.potential(x, coordinates="cartesian")

    def _md_gradient(self, x: np.ndarray) -> np.ndarray:
        x = self._format_input(x, expected_dim=self.d)
        x1 = x[:, 0]
        x2 = x[:, 1]

        r, phi = self._polar_np(x)
        r_safe = np.maximum(r, self.eps)

        cos4 = np.cos(4.0 * phi)
        F_r = 20.0 * (r - 1.0) - 1.0 / (r_safe * r_safe) + self.epsilon * cos4
        F_phi = self.angular_derivative(r, phi)

        inv_r = 1.0 / r_safe
        inv_r2 = inv_r * inv_r
        Fx = F_r * x1 * inv_r - F_phi * x2 * inv_r2
        Fy = F_r * x2 * inv_r + F_phi * x1 * inv_r2
        return np.stack([Fx, Fy], axis=1)

    def _md_laplacian(self, x: np.ndarray) -> np.ndarray:
        x = self._format_input(x, expected_dim=self.d)
        r, phi = self._polar_np(x)
        r_safe = np.maximum(r, self.eps)

        cos_half_safe = self._safe_denom_np(np.cos(0.5 * phi))
        sec_half = 1.0 / cos_half_safe
        tan_half = np.sin(0.5 * phi) / cos_half_safe

        cos4 = np.cos(4.0 * phi)
        F_r = 20.0 * (r - 1.0) - 1.0 / (r_safe * r_safe) + self.epsilon * cos4
        F_rr = 20.0 + 2.0 / (r_safe * r_safe * r_safe)
        F_phiphi = (
            -16.0 * (1.0 + self.epsilon * (r - 1.0)) * cos4
            + 0.25 * (sec_half * (tan_half * tan_half) + sec_half**3)
        )

        inv_r = 1.0 / r_safe
        inv_r2 = inv_r * inv_r
        return F_rr + inv_r * F_r + inv_r2 * F_phiphi
