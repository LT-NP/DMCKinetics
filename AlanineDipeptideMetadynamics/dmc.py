"""Periodic variable-diffusion DMC for the alanine dihedral model.

The tensor-dependent quantum potential must be paired with the kinetic
operator that uses the same tensor,

    H = -beta^{-1} div(a grad) + V_q[a].

This module tabulates the smooth energy and diffusion models on a periodic
grid, interpolates the resulting fields during DMC, and advances walkers with
the matching Euler--Maruyama step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from dmc import DiffusionMonteCarlo
from periodic_fields import PeriodicCubicInterpolator

from .diffusion import PeriodicFourierDiffusion
from .quantum import build_quantum_potentials, evaluate_energy_derivatives


def wrap_periodic_angles(points: np.ndarray) -> np.ndarray:
    """Wrap ``(phi, psi)`` points componentwise onto ``[-pi, pi)``."""
    z = np.asarray(points, dtype=np.float64)
    return (z + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class PeriodicBilinearInterpolator:
    """Bilinear interpolation on a square periodic ``(psi, phi)`` grid.

    The first two axes of ``values`` are ``(psi, phi)``. Any remaining axes
    are treated as value dimensions and are interpolated together.
    """

    values: np.ndarray
    lower: float = -np.pi
    period: float = 2.0 * np.pi

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float64)
        if values.ndim < 2 or values.shape[0] != values.shape[1]:
            raise ValueError(
                "Periodic grid values must have equal leading (psi, phi) axes."
            )
        if values.shape[0] < 2:
            raise ValueError("Periodic grid must contain at least two points per axis.")
        if not np.isfinite(values).all():
            raise ValueError("Periodic grid values must be finite.")
        object.__setattr__(self, "values", values)

    @property
    def size(self) -> int:
        """Number of grid points on each periodic axis."""
        return int(self.values.shape[0])

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Interpolate values at points with shape ``(number, 2)``."""
        z = np.asarray(points, dtype=np.float64)
        if z.ndim != 2 or z.shape[1] != 2:
            raise ValueError(f"Expected points with shape (number, 2), got {z.shape}.")

        wrapped = (z - self.lower) % self.period
        coordinate = wrapped * (self.size / self.period)

        phi_coordinate = coordinate[:, 0]
        psi_coordinate = coordinate[:, 1]
        phi_floor = np.floor(phi_coordinate)
        psi_floor = np.floor(psi_coordinate)
        phi0 = phi_floor.astype(np.int64) % self.size
        psi0 = psi_floor.astype(np.int64) % self.size
        phi1 = (phi0 + 1) % self.size
        psi1 = (psi0 + 1) % self.size
        phi_weight = phi_coordinate - phi_floor
        psi_weight = psi_coordinate - psi_floor

        trailing_axes = (1,) * (self.values.ndim - 2)
        wp = phi_weight.reshape((-1, *trailing_axes))
        ws = psi_weight.reshape((-1, *trailing_axes))

        value00 = self.values[psi0, phi0]
        value10 = self.values[psi0, phi1]
        value01 = self.values[psi1, phi0]
        value11 = self.values[psi1, phi1]
        return (
            (1.0 - wp) * (1.0 - ws) * value00
            + wp * (1.0 - ws) * value10
            + (1.0 - wp) * ws * value01
            + wp * ws * value11
        )


@dataclass
class PeriodicDMCFields:
    """Tabulated fields for the normalized variable-diffusion Hamiltonian."""

    axis: np.ndarray
    quantum_potential_grid: np.ndarray
    diffusion_tensor_grid: np.ndarray
    diffusion_divergence_grid: np.ndarray
    beta: float
    diffusion_scale: float
    smallest_eigenvalue: float
    interpolation: str = "cubic"
    _potential: object = field(init=False, repr=False)
    _tensor: object = field(init=False, repr=False)
    _divergence: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        axis = np.asarray(self.axis, dtype=np.float64)
        if axis.ndim != 1 or len(axis) < 2:
            raise ValueError("axis must be one-dimensional with at least two points.")
        if self.beta <= 0.0:
            raise ValueError("beta must be positive.")
        if self.diffusion_scale <= 0.0:
            raise ValueError("diffusion_scale must be positive.")

        n = len(axis)
        potential = np.asarray(self.quantum_potential_grid, dtype=np.float64)
        tensor = np.asarray(self.diffusion_tensor_grid, dtype=np.float64)
        divergence = np.asarray(self.diffusion_divergence_grid, dtype=np.float64)
        if potential.shape != (n, n):
            raise ValueError(f"Expected potential grid shape {(n, n)}, got {potential.shape}.")
        if tensor.shape != (n, n, 2, 2):
            raise ValueError(
                f"Expected diffusion grid shape {(n, n, 2, 2)}, got {tensor.shape}."
            )
        if divergence.shape != (n, n, 2):
            raise ValueError(
                f"Expected divergence grid shape {(n, n, 2)}, got {divergence.shape}."
            )

        self.axis = axis
        self.quantum_potential_grid = potential
        self.diffusion_tensor_grid = tensor
        self.diffusion_divergence_grid = divergence
        if self.interpolation not in ("cubic", "bilinear"):
            raise ValueError("interpolation must be cubic or bilinear")
        interpolate = (PeriodicCubicInterpolator if self.interpolation == "cubic"
                       else PeriodicBilinearInterpolator)
        self._potential = interpolate(potential)
        self._tensor = interpolate(tensor)
        self._divergence = interpolate(divergence)

    def potential(self, points: np.ndarray) -> np.ndarray:
        """Evaluate the tensor-dependent branching potential."""
        return self._potential(points)

    def kinetic_coefficients(
        self, points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the diffusion tensor and its divergence."""
        return self._tensor(points), self._divergence(points)


def build_periodic_dmc_fields(
    energy_model: torch.nn.Module,
    diffusion_model: PeriodicFourierDiffusion,
    *,
    beta: float,
    diffusion_scale: float,
    grid_size: int = 192,
    derivative_chunk_size: int = 4096,
    interpolation: str = "cubic",
) -> PeriodicDMCFields:
    """Tabulate the matched potential, tensor, and tensor divergence.

    The fitted tensor is divided by ``diffusion_scale``. The same normalized
    tensor is used in both the kinetic move and the quantum potential.
    """
    n = int(grid_size)
    if n < 4:
        raise ValueError("grid_size must be at least 4.")

    axis = np.linspace(-np.pi, np.pi, n, endpoint=False)
    phi, psi = np.meshgrid(axis, axis)
    points = np.column_stack((phi.ravel(), psi.ravel()))

    energy = evaluate_energy_derivatives(
        energy_model,
        points,
        chunk_size=int(derivative_chunk_size),
    )
    quantum = build_quantum_potentials(
        diffusion_model,
        points,
        energy,
        beta=float(beta),
        diffusion_scale=float(diffusion_scale),
    )

    tensor, tensor_gradient = diffusion_model.predict_with_gradient(points)
    relative_tensor = tensor / float(diffusion_scale)
    relative_gradient = tensor_gradient / float(diffusion_scale)
    # With gradient axes (tensor row, tensor column, derivative), this is
    # (div a)_j = sum_i partial_i a_ij. Symmetry makes it equivalent to the
    # row-divergence convention used in the Ito drift.
    divergence = np.einsum("niji->nj", relative_gradient)

    eigenvalues = np.linalg.eigvalsh(relative_tensor)
    smallest_eigenvalue = float(np.min(eigenvalues))
    if not np.isfinite(smallest_eigenvalue) or smallest_eigenvalue <= 0.0:
        raise ValueError(
            "The normalized fitted diffusion tensor must be positive definite "
            f"on the DMC grid; smallest eigenvalue is {smallest_eigenvalue:.6g}."
        )

    return PeriodicDMCFields(
        axis=axis,
        quantum_potential_grid=quantum.diffusion.reshape(n, n),
        diffusion_tensor_grid=relative_tensor.reshape(n, n, 2, 2),
        diffusion_divergence_grid=divergence.reshape(n, n, 2),
        beta=float(beta),
        diffusion_scale=float(diffusion_scale),
        smallest_eigenvalue=smallest_eigenvalue,
        interpolation=interpolation,
    )


class PeriodicVariableDiffusionDMC(DiffusionMonteCarlo):
    """DMC for ``-beta^{-1} div(a grad) + V_q[a]`` on the angle torus."""

    def __init__(self, fields: PeriodicDMCFields, **kwargs) -> None:
        if kwargs.get("trial_wavefunction") is not None:
            raise ValueError(
                "PeriodicVariableDiffusionDMC currently implements standard, "
                "not importance-sampled, DMC."
            )
        if "potential_energy" in kwargs:
            raise TypeError("potential_energy is supplied by the DMC fields.")
        if "dimension" in kwargs and int(kwargs["dimension"]) != 2:
            raise ValueError("PeriodicVariableDiffusionDMC has dimension 2.")
        kwargs["dimension"] = 2
        kwargs.setdefault("hbar", np.sqrt(2.0 / float(fields.beta)))
        super().__init__(potential_energy=fields.potential, **kwargs)
        self.fields = fields
        self.beta = float(fields.beta)

    def diffuse(self) -> None:
        """Apply the matched variable-diffusion Euler--Maruyama move."""
        if self.walkers is None:
            raise ValueError("Walkers have not been initialized.")

        tensor, divergence = self.fields.kinetic_coefficients(self.walkers)
        if not np.isfinite(tensor).all() or not np.isfinite(divergence).all():
            raise ValueError("Interpolated diffusion coefficients must be finite.")

        try:
            square_root = np.linalg.cholesky(tensor)
        except np.linalg.LinAlgError as error:
            smallest = float(np.min(np.linalg.eigvalsh(tensor)))
            raise ValueError(
                "Interpolated diffusion tensor is not positive definite; "
                f"smallest eigenvalue is {smallest:.6g}."
            ) from error

        normal = np.random.normal(size=self.walkers.shape)
        noise = np.sqrt(2.0 * self.time_step / self.beta) * np.einsum(
            "nij,nj->ni",
            square_root,
            normal,
        )
        drift = (self.time_step / self.beta) * divergence
        self.walkers = wrap_periodic_angles(self.walkers + drift + noise)
