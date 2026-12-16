"""Checks that ``sampler.ExactTrialSampler`` is the move of the original DMC.

1. The original local energy (Hutchinson probes shared with V_q) is exactly
   zero on MD frames, for both diffusion models.
2. One step of ``torch_dmc.TorchDiffusionMonteCarlo`` (with that local energy)
   and one step of the sampler, from the same walkers and generator seed, give
   the same walkers, Euler and Metropolis, constant and state-dependent.
   (After the first step the original also draws a resampling offset, so the
   random streams separate; with equal weights the resampling is the identity.)
3. With the local energy evaluated (``local_energy=original_local_energy(...)``)
   the sampler branches every step; because E_L is zero the resampling is the
   identity and it reproduces the default (analytic, no branching) walkers over
   50 steps up to float32 rounding (GPU kernels on gathered copies).
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from DecaAlanine.sampler import ExactTrialSampler, load_model, original_local_energy
from DecaAlanine.diffusion import StateDiffusion
from DecaAlanine.quantum import LearnedHamiltonian
from torch_dmc import TorchDiffusionMonteCarlo


def main():
    device = torch.device("cuda")
    model, dataset, dt = load_model(device)
    a0 = dataset["a0"]
    walkers = dataset["z_gedmd"][::25][:2000]
    tensor = torch.as_tensor(a0, dtype=torch.float32, device=device)
    field = StateDiffusion(a0, dataset["state_coefficients"], dtype=torch.float32, device=device)
    for name, (diffusion, divergence, cholesky, coefficients) in {
        "constant": (tensor, None, None, None),
        "state_dependent": (field.tensor, field.divergence, field.cholesky, dataset["state_coefficients"]),
    }.items():
        hamiltonian = LearnedHamiltonian(
            model, diffusion, divergence, trace_generator=torch.Generator(device=device).manual_seed(1),
            trace_probes=4, batch_size=len(walkers))
        local = hamiltonian.local_energy(torch.as_tensor(walkers, device=device))
        print(f"{name}: local energy max |E_L| = {local.abs().max().item():.3g}, "
              f"V_q std = {hamiltonian.potential(torch.as_tensor(walkers, device=device)).std().item():.0f}")
        assert local.abs().max().item() == 0.0
        for metropolis in (False, True):
            for factor in (1, 16):
                original = TorchDiffusionMonteCarlo(
                    potential_energy=hamiltonian.potential, n_walkers=len(walkers), n_target=len(walkers),
                    time_step=factor * dt, max_time=np.nextafter(factor * dt, np.inf), dimension=16,
                    diffusion_tensor=diffusion, diffusion_divergence=divergence,
                    diffusion_cholesky=cholesky, periodic_bounds=(-np.pi, np.pi), device=device,
                    dtype=torch.float32, seed=7, trial_log_gradient=hamiltonian.log_gradient,
                    local_energy=hamiltonian.local_energy, trial_log_value=hamiltonian.log_trial,
                    metropolis=metropolis)
                original.run(walkers)
                sampler = ExactTrialSampler(model, a0, time_step=factor * dt, metropolis=metropolis,
                                            state_coefficients=coefficients, seed=7, device=device)
                sampler.start(walkers)
                sampler.step()
                difference = torch.remainder(sampler.walkers - original.walkers + np.pi, 2 * np.pi) - np.pi
                moved = (sampler.walkers != torch.as_tensor(walkers, device=device)).any(1).float().mean()
                print(f"  metropolis={metropolis!s:5s} dt x{factor:<2d}: max |difference| "
                      f"{difference.abs().max().item():.2e}, moved {moved.item():.4f}, "
                      f"original ESS {original.branch_ess_history[0].item():.1f}")
                assert difference.abs().max().item() < 1e-4
    for coefficients in (None, dataset["state_coefficients"]):
        runs = []
        for evaluate in (False, True):
            local = (original_local_energy(model, a0, state_coefficients=coefficients, batch_size=len(walkers))
                     if evaluate else None)
            sampler = ExactTrialSampler(model, a0, time_step=16 * dt, state_coefficients=coefficients, seed=3,
                                        device=device, local_energy=local, branching=evaluate)
            sampler.start(walkers[:500])
            for _ in range(50):
                sampler.step()
            runs.append(sampler)
        difference = (torch.remainder(runs[0].walkers - runs[1].walkers + np.pi, 2 * np.pi) - np.pi).abs().max().item()
        print(f"{'state' if coefficients is not None else 'constant'}: evaluated vs analytic local energy, "
              f"50 steps: max |difference| {difference:.2e}, max |E_L| {runs[1].local_energy_max:.3g}, "
              f"min ESS {runs[1].ess_min:.1f} of 500")
        assert difference < 1e-4 and runs[1].local_energy_max == 0.0
    print("All checks passed.")


if __name__ == "__main__":
    main()
