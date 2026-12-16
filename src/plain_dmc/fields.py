"""Field tables and equilibrium targets for the plain-DMC run.

A model is described by a ``context`` dict with at least

- ``fields``: production DMC fields on the periodic node grid, with either
  ``diffusion_tensor_grid`` / ``diffusion_divergence_grid`` / ``potential_grid``
  or ``tensor.values`` / ``divergence.values`` / ``quantum_potential_grid``;
- ``derivatives``: callable ``nodes -> object`` with ``.energy`` and
  ``.gradient`` of the free energy (beta = 1 units);
- ``energy_fn``: callable ``points -> free energy``;
- ``beta``, ``scale`` (half the trace of the constant tensor), ``config``
  (with ``time_step_normalized``), ``models["constant"].tensor`` and
  ``references`` (FEM rates, key ``tensor`` and optionally ``constant``).
"""

import numpy as np

TENSOR = slice(0, 4)
DIVERGENCE = slice(4, 6)
GRADIENT = slice(6, 8)
ENERGY = 8
POTENTIAL = 9


def field_grids(context):
    """Tensor, divergence, energy gradient and energy at the field nodes.

    Returns an ``(n, n, 9)`` array on the (psi, phi) node grid of the
    production DMC fields, with columns a00 a01 a10 a11, div a, grad A, A - min A.
    """
    fields = context["fields"]
    if hasattr(fields, "diffusion_tensor_grid"):
        tensor, divergence = fields.diffusion_tensor_grid, fields.diffusion_divergence_grid
    else:
        tensor, divergence = fields.tensor.values, fields.divergence.values
    n = tensor.shape[0]
    axis = np.linspace(-np.pi, np.pi, n, endpoint=False)
    phi, psi = np.meshgrid(axis, axis)
    nodes = np.column_stack((phi.ravel(), psi.ravel()))
    derivatives = context["derivatives"](nodes)
    energy = np.asarray(derivatives.energy, dtype=float).reshape(-1)
    return np.column_stack((
        tensor.reshape(-1, 4), divergence.reshape(-1, 2),
        np.asarray(derivatives.gradient), energy - energy.min(),
    )).reshape(n, n, -1)


def dmc_grids(context):
    """``field_grids`` plus the quantum potential as a tenth column."""
    fields = context["fields"]
    potential = fields.potential_grid if hasattr(fields, "potential_grid") else fields.quantum_potential_grid
    return np.concatenate([field_grids(context), np.asarray(potential)[..., None]], -1)


def target_grid(context, size=384):
    """Exact amplitude (psi_0) and Boltzmann densities on a cell-centred grid."""
    axis = -np.pi + (np.arange(size) + .5) * 2 * np.pi / size
    p, q = np.meshgrid(axis, axis)
    z = np.column_stack((p.ravel(), q.ravel()))
    energy = context["energy_fn"](z)
    amplitude = np.exp(-.5 * context["beta"] * (energy - energy.min()))
    amplitude /= amplitude.sum()
    equilibrium = amplitude ** 2
    equilibrium /= equilibrium.sum()
    return z, amplitude, equilibrium
