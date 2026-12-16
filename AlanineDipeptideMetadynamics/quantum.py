"""Calculate quantum potentials on an angle grid.

The functions combine derivatives of the neural free energy with the smooth
Fourier diffusion tensor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .diffusion import PeriodicFourierDiffusion


@dataclass(frozen=True)
class EnergyDerivatives:
    """Energy values and their first two angle derivatives.

    The gradient has one phi-psi pair per point. The Hessian has one 2 by 2
    matrix per point.
    """

    energy: np.ndarray
    gradient: np.ndarray
    hessian: np.ndarray


@dataclass(frozen=True)
class QuantumPotentials:
    """Quantum potentials made with constant and fitted diffusion.

    ``diffusion`` uses a tensor divided by ``diffusion_scale``.
    ``diffusion_raw`` restores the scale of the supplied fitted tensor.
    """

    identity: np.ndarray
    diffusion: np.ndarray
    diffusion_raw: np.ndarray
    diffusion_tensor: np.ndarray
    diffusion_scale: float
    smallest_eigenvalue: np.ndarray


def evaluate_energy_derivatives(
    model: torch.nn.Module,
    points: np.ndarray,
    *,
    chunk_size: int = 4096,
) -> EnergyDerivatives:
    """Evaluate energy, gradient, and Hessian with PyTorch autograd.

    Points are handled in chunks to limit memory use. The returned NumPy
    arrays follow the same point order as the input.
    """
    parameter = next(model.parameters())
    device = parameter.device
    dtype = parameter.dtype

    energy_parts = []
    gradient_parts = []
    hessian_parts = []

    for start in range(0, len(points), int(chunk_size)):
        batch = torch.as_tensor(
            points[start : start + int(chunk_size)],
            dtype=dtype,
            device=device,
        ).requires_grad_(True)

        energy = model(batch).squeeze(-1)
        gradient = torch.autograd.grad(
            energy.sum(),
            batch,
            create_graph=True,
        )[0]

        hessian_rows = []
        for component in range(2):
            row = torch.autograd.grad(
                gradient[:, component].sum(),
                batch,
                retain_graph=component == 0,
            )[0]
            hessian_rows.append(row)

        energy_parts.append(energy.detach().cpu().numpy())
        gradient_parts.append(gradient.detach().cpu().numpy())
        hessian_parts.append(
            torch.stack(hessian_rows, dim=1).detach().cpu().numpy()
        )

    return EnergyDerivatives(
        energy=np.concatenate(energy_parts),
        gradient=np.concatenate(gradient_parts),
        hessian=np.concatenate(hessian_parts),
    )


def build_quantum_potentials(
    diffusion_model: PeriodicFourierDiffusion,
    points: np.ndarray,
    energy: EnergyDerivatives,
    *,
    beta: float = 1.0,
    diffusion_scale: float = 1.0,
) -> QuantumPotentials:
    """Build constant- and fitted-diffusion quantum potentials.

    The fitted tensor is divided by ``diffusion_scale`` before it is compared
    with identity diffusion. Tensor derivatives are included in the
    divergence term.
    """
    scale = float(diffusion_scale)
    if scale <= 0.0:
        raise ValueError("diffusion_scale must be positive.")

    tensor, tensor_gradient = diffusion_model.predict_with_gradient(points)
    relative_tensor = tensor / scale
    relative_tensor_gradient = tensor_gradient / scale

    laplacian = np.trace(energy.hessian, axis1=1, axis2=2)
    identity = (
        0.25 * float(beta) * np.sum(energy.gradient**2, axis=1)
        - 0.5 * laplacian
    )

    tensor_divergence = np.einsum(
        "niji->nj",
        relative_tensor_gradient,
    )
    flux_divergence = (
        np.einsum("nj,nj->n", tensor_divergence, energy.gradient)
        + np.einsum("nij,nji->n", relative_tensor, energy.hessian)
    )
    gradient_metric = np.einsum(
        "ni,nij,nj->n",
        energy.gradient,
        relative_tensor,
        energy.gradient,
    )
    diffusion = (
        0.25 * float(beta) * gradient_metric
        - 0.5 * flux_divergence
    )

    return QuantumPotentials(
        identity=identity,
        diffusion=diffusion,
        diffusion_raw=scale * diffusion,
        diffusion_tensor=tensor,
        diffusion_scale=scale,
        smallest_eigenvalue=np.linalg.eigvalsh(tensor)[:, 0],
    )
