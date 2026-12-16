"""Importance-sampled DMC of the deca-alanine quantum Hamiltonian.

For the free energy U and tensor a, ``H = -div(a grad) + V_q`` with
``V_q = 1/4 grad U . a grad U - 1/2 div(a grad U)``. The trial amplitude
``exp(-U/2)`` is its exact ground state, so the walkers sample ``exp(-U)``
without weights. The local energy is still computed rather than set to zero;
its potential and kinetic terms share Hutchinson probes.
"""

import numpy as np
import torch
from torch_dmc import TorchDiffusionMonteCarlo, local_energy_from_log_trial, quantum_potential_from_energy


class LearnedHamiltonian:
    """Quantum potential, local energy, and trial drift for one diffusion model."""

    def __init__(self, energy_model, diffusion, divergence, *, trace_generator,
                 trace_probes, batch_size):
        self.energy_model = energy_model
        self.diffusion = diffusion
        self.divergence = divergence
        self.trace_generator = trace_generator
        self.n_trace_probes = trace_probes
        self.batch_size = batch_size

    def potential(self, points, trace_probes=None):
        return quantum_potential_from_energy(
            self.energy_model, points, self.diffusion, batch_size=self.batch_size,
            diffusion_divergence=self.divergence,
            derivative_batch_size=4,
            trace_estimator="hutchinson", n_trace_probes=self.n_trace_probes,
            trace_probes=trace_probes, generator=self.trace_generator,
        )

    def log_trial(self, points):
        return -0.5 * self.energy_model(points).reshape(-1)

    def local_energy(self, points):
        probes = torch.empty(
            (self.n_trace_probes, *points.shape), dtype=points.dtype, device=points.device
        ).bernoulli_(0.5, generator=self.trace_generator).mul_(2).sub_(1)
        return local_energy_from_log_trial(
            self.log_trial,
            lambda angles: self.potential(angles, trace_probes=probes),
            points, self.diffusion, batch_size=self.batch_size,
            diffusion_divergence=self.divergence,
            trace_estimator="hutchinson", n_trace_probes=self.n_trace_probes,
            trace_probes=probes,
        )

    def log_gradient(self, points):
        angles = points.detach().requires_grad_(True)
        return torch.autograd.grad(self.log_trial(angles).sum(), angles)[0]


def run_dmc(energy_model, diffusion, initial_walkers, *, n_steps, time_step, seed,
            trace_probes, batch_size, device, dtype):
    """One DMC run; ``diffusion`` is a0 or a StateDiffusion."""
    if isinstance(diffusion, torch.Tensor):
        tensor, divergence, cholesky = diffusion, None, None
    else:
        tensor, divergence, cholesky = diffusion.tensor, diffusion.divergence, diffusion.cholesky
    trace_generator = torch.Generator(device=device).manual_seed(seed + 1)
    hamiltonian = LearnedHamiltonian(
        energy_model, tensor, divergence, trace_generator=trace_generator,
        trace_probes=trace_probes, batch_size=batch_size,
    )
    simulation = TorchDiffusionMonteCarlo(
        potential_energy=hamiltonian.potential,
        n_walkers=len(initial_walkers),
        n_target=len(initial_walkers),
        time_step=time_step,
        # nextafter keeps the last step when n_steps * time_step rounds down.
        max_time=np.nextafter(n_steps * time_step, np.inf),
        dimension=initial_walkers.shape[1], diffusion_tensor=tensor,
        diffusion_divergence=divergence, diffusion_cholesky=cholesky,
        periodic_bounds=(-np.pi, np.pi), device=device, dtype=dtype,
        seed=seed, trial_log_gradient=hamiltonian.log_gradient,
        local_energy=hamiltonian.local_energy, trial_log_value=hamiltonian.log_trial,
    )
    simulation.run(initial_walkers, verbose=False)
    return {
        "walkers": simulation.walkers.detach().cpu().numpy(),
        "growth_energies": simulation.growth_energies.detach().cpu().numpy(),
        "branch_ess_history": simulation.branch_ess_history.detach().cpu().numpy(),
        "n_steps": np.array(simulation.n_steps),
    }
