"""Connect the metadynamics Fourier FES to the existing periodic DMC fields."""

from __future__ import annotations

import numpy as np

from .diffusion import PeriodicFourierDiffusion
from .dmc import PeriodicDMCFields
from .quantum import build_quantum_potentials
from .energy import PeriodicFourierEnergy


def build_periodic_dmc_fields_from_fourier_energy(
    energy_model: PeriodicFourierEnergy,
    diffusion_model: PeriodicFourierDiffusion,
    *,
    beta: float,
    diffusion_scale: float,
    grid_size: int = 192,
    interpolation: str = "cubic",
) -> PeriodicDMCFields:
    """Tabulate a matched variable-diffusion Hamiltonian from Fourier models."""
    n = int(grid_size)
    if n < 4:
        raise ValueError("grid_size must be at least 4")
    if beta <= 0.0 or diffusion_scale <= 0.0:
        raise ValueError("beta and diffusion_scale must be positive")

    axis = np.linspace(-np.pi, np.pi, n, endpoint=False)
    phi, psi = np.meshgrid(axis, axis)
    points = np.column_stack((phi.ravel(), psi.ravel()))
    energy = energy_model.derivatives(points)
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
    divergence = np.einsum("niji->nj", relative_gradient)
    smallest_eigenvalue = float(np.min(np.linalg.eigvalsh(relative_tensor)))
    if not np.isfinite(smallest_eigenvalue) or smallest_eigenvalue <= 0.0:
        raise ValueError(
            "The normalized fitted diffusion tensor must be positive definite; "
            f"smallest eigenvalue is {smallest_eigenvalue:.6g}."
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
