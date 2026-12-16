"""Build grid estimates from trajectory samples.

The functions bin the two periodic angles and store the result with a mask
that marks bins containing enough samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FreeEnergyGrid:
    """A density and free-energy estimate on an angle grid.

    The arrays use ``psi`` for rows and ``phi`` for columns. ``support`` marks
    the bins used in later calculations.
    """

    phi_edges: np.ndarray
    psi_edges: np.ndarray
    phi: np.ndarray
    psi: np.ndarray
    counts: np.ndarray
    density: np.ndarray
    free_energy: np.ndarray
    support: np.ndarray


@dataclass(frozen=True)
class DiffusionGrid:
    """A binned diffusion tensor on an angle grid.

    ``tensor[j, i]`` is the average 2 by 2 tensor in the bin centered at
    ``(phi[i], psi[j])``.
    """

    phi: np.ndarray
    psi: np.ndarray
    counts: np.ndarray
    tensor: np.ndarray
    support: np.ndarray

    @property
    def points(self) -> np.ndarray:
        """Return all bin centers as an array with shape ``(number, 2)``."""
        phi_grid, psi_grid = np.meshgrid(self.phi, self.psi)
        return np.column_stack((phi_grid.ravel(), psi_grid.ravel()))


def _centers(edges: np.ndarray) -> np.ndarray:
    """Return the midpoint between each pair of neighboring edges."""
    return 0.5 * (edges[:-1] + edges[1:])


def estimate_free_energy(
    phi: np.ndarray,
    psi: np.ndarray,
    *,
    bins: int = 100,
    min_count: int = 1,
) -> FreeEnergyGrid:
    """Estimate density and dimensionless free energy from sampled angles.

    The angles are binned on ``[-pi, pi)``. The smallest supported free-energy
    value is set to zero, and bins below ``min_count`` are left empty.
    """
    angle_range = [[-np.pi, np.pi], [-np.pi, np.pi]]
    raw_counts, phi_edges, psi_edges = np.histogram2d(
        phi,
        psi,
        bins=int(bins),
        range=angle_range,
    )
    dphi = float(phi_edges[1] - phi_edges[0])
    dpsi = float(psi_edges[1] - psi_edges[0])
    raw_density = raw_counts / (raw_counts.sum() * dphi * dpsi)
    raw_support = raw_counts >= int(min_count)

    with np.errstate(divide="ignore", invalid="ignore"):
        raw_free_energy = -np.log(raw_density)
    raw_free_energy -= np.nanmin(raw_free_energy[raw_support])
    raw_free_energy[~raw_support] = np.nan

    return FreeEnergyGrid(
        phi_edges=phi_edges,
        psi_edges=psi_edges,
        phi=_centers(phi_edges),
        psi=_centers(psi_edges),
        counts=raw_counts.T,
        density=raw_density.T,
        free_energy=raw_free_energy.T,
        support=raw_support.T,
    )


def estimate_diffusion(
    phi: np.ndarray,
    psi: np.ndarray,
    samples: np.ndarray,
    *,
    bins: int = 50,
    min_count: int = 1,
) -> DiffusionGrid:
    """Average the sampled 2 by 2 tensors in each angle bin.

    Each sample must match one ``(phi, psi)`` pair. The result is made
    symmetric by averaging its two off-diagonal values.
    """
    values = np.asarray(samples, dtype=np.float64)
    if values.shape != (len(phi), 2, 2):
        raise ValueError(
            f"Expected diffusion samples with shape ({len(phi)}, 2, 2), "
            f"got {values.shape}."
        )

    edges = np.linspace(-np.pi, np.pi, int(bins) + 1)
    raw_counts = np.histogram2d(phi, psi, bins=[edges, edges])[0]
    counts = raw_counts.T
    support = counts >= int(min_count)

    tensor = np.full((int(bins), int(bins), 2, 2), np.nan, dtype=np.float64)
    for i in range(2):
        for j in range(2):
            raw_sum = np.histogram2d(
                phi,
                psi,
                bins=[edges, edges],
                weights=values[:, i, j],
            )[0]
            component_sum = raw_sum.T
            tensor[..., i, j][support] = component_sum[support] / counts[support]

    cross = 0.5 * (tensor[..., 0, 1] + tensor[..., 1, 0])
    tensor[..., 0, 1] = cross
    tensor[..., 1, 0] = cross

    return DiffusionGrid(
        phi=_centers(edges),
        psi=_centers(edges),
        counts=counts,
        tensor=tensor,
        support=support,
    )
