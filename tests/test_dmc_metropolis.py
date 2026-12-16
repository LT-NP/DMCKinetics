"""Check the Metropolis-adjusted importance-sampled DMC move.

With an exact trial state the local energy is constant, so branching does
nothing and the walkers must keep psi_T^2. The harmonic-oscillator step is
large enough that the Euler move visibly broadens the walker density.
"""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dmc import DiffusionMonteCarlo
from torch_dmc import TorchDiffusionMonteCarlo

# H = -1/2 d^2/dx^2 + x^2/2, psi_T = exp(-x^2/2): psi_T^2 has variance 1/2.
# The Euler move x' = (1 - dt) x + sqrt(dt) xi keeps variance 1/(2 - dt).
TIME_STEP, STEPS, WALKERS = 0.2, 150, 20_000


def oscillator_torch(metropolis):
    torch.manual_seed(0)
    simulation = TorchDiffusionMonteCarlo(
        potential_energy=lambda x: 0.5 * x[:, 0] ** 2,
        n_walkers=WALKERS, time_step=TIME_STEP, max_time=STEPS * TIME_STEP + 1e-9,
        dtype=torch.float64, seed=1,
        trial_log_gradient=lambda x: -x,
        local_energy=lambda x: torch.full((len(x),), 0.5, dtype=x.dtype),
        trial_log_value=lambda x: -0.5 * x[:, 0] ** 2,
        metropolis=metropolis,
    )
    start = torch.randn(WALKERS, 1, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    simulation.run(start * np.sqrt(0.5))
    return simulation


class Trial:
    def __call__(self, x):
        return np.exp(-0.5 * x[:, 0] ** 2)

    def grad_log(self, x):
        return -x

    def local_energy(self, x):
        return np.full(len(x), 0.5)


def oscillator_numpy(metropolis):
    np.random.seed(3)
    simulation = DiffusionMonteCarlo(
        potential_energy=lambda x: 0.5 * x[:, 0] ** 2, trial_wavefunction=Trial(),
        n_walkers=WALKERS, time_step=TIME_STEP, max_time=STEPS * TIME_STEP + 1e-9,
        verbosity="WARNING", metropolis=metropolis,
    )
    simulation.run(np.random.normal(0.0, np.sqrt(0.5), (WALKERS, 1)))
    return simulation


class MetropolisDMCTest(unittest.TestCase):
    def check_oscillator(self, variance, metropolis):
        tolerance = 4 * 0.5 * np.sqrt(2 / WALKERS)
        expected = 0.5 if metropolis else 1 / (2 - TIME_STEP)
        self.assertLess(abs(variance - expected), tolerance, (variance, expected))

    def test_torch_oscillator(self):
        for metropolis in (True, False):
            simulation = oscillator_torch(metropolis)
            self.check_oscillator(float(simulation.walkers.var()), metropolis)
        exact = oscillator_torch(True)
        self.assertTrue(exact.metropolis)
        self.assertEqual(len(exact.acceptance_history), exact.n_steps)
        self.assertLess(float(exact.effective_time_step), TIME_STEP)
        self.assertGreater(float(exact.acceptance_history.mean()), 0.8)

    def test_numpy_oscillator(self):
        for metropolis in (True, False):
            simulation = oscillator_numpy(metropolis)
            self.check_oscillator(float(simulation.walkers.var()), metropolis)
        self.assertTrue(oscillator_numpy(None).metropolis)

    def test_torch_periodic_state_dependent_tensor(self):
        """A periodic double well with a variable tensor keeps exp(-A)."""
        def energy(z):
            return 4 * torch.cos(2 * z[:, 0]) + torch.sin(z[:, 0]) + 2 * torch.cos(z[:, 1])

        def gradient(z):
            return torch.stack((-8 * torch.sin(2 * z[:, 0]) + torch.cos(z[:, 0]),
                                -2 * torch.sin(z[:, 1])), 1)

        def tensor(z):
            phi, psi = z[:, 0], z[:, 1]
            a00, a11, a01 = 1.2 + .3 * torch.cos(psi), 1 + .2 * torch.sin(phi), .15 * torch.cos(phi + psi)
            return torch.stack((torch.stack((a00, a01), 1), torch.stack((a01, a11), 1)), 1)

        def divergence(z):  # (div a)_j = sum_i d_i a_ij, with d_phi a00 = d_psi a11 = 0
            value = -.15 * torch.sin(z[:, 0] + z[:, 1])
            return torch.stack((value, value), 1)

        zeros = lambda z: torch.zeros(len(z), dtype=z.dtype)
        n, time_step = 20_000, 0.1
        m = 256
        axis = -np.pi + (np.arange(m) + .5) * 2 * np.pi / m
        grid = torch.tensor(np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2))
        target = torch.exp(-energy(grid))
        target /= target.sum()
        quadrant = lambda z: ((z[:, 0] > 0) & (z[:, 1] > 0)).double()
        expected = float(target @ quadrant(grid))
        start = grid[torch.multinomial(target, n, replacement=True,
                                       generator=torch.Generator().manual_seed(5))]
        for metropolis in (True, False):
            simulation = TorchDiffusionMonteCarlo(
                potential_energy=zeros, n_walkers=n, time_step=time_step,
                max_time=time_step * 300 + 1e-9, dimension=2, diffusion_tensor=tensor,
                diffusion_divergence=divergence, periodic_bounds=(-np.pi, np.pi),
                dtype=torch.float64, seed=4, trial_log_gradient=lambda z: -0.5 * gradient(z),
                local_energy=zeros, trial_log_value=lambda z: -0.5 * energy(z),
                metropolis=metropolis,
            )
            simulation.run(start)
            observed = float(quadrant(simulation.walkers).mean())
            error = abs(observed - expected) / np.sqrt(expected * (1 - expected) / n)
            if metropolis:
                self.assertLess(error, 4, (observed, expected))
                self.assertGreater(float(simulation.acceptance_history.mean()), 0.5)
            else:  # at this step the Euler move is far off (observed about 0.17)
                self.assertGreater(error, 20, (observed, expected))

    def test_inexact_trial_branching(self):
        """psi_T = exp(-alpha x^2/2) with real branching: mixed density and energy.

        E_L = alpha/2 + (1 - alpha^2) x^2/2; psi_T psi_0 has variance 1/(1+alpha)
        and the ground-state energy is 1/2.
        """
        alpha, dt, steps, n = 0.6, 0.02, 300, 20_000
        local = lambda x: alpha / 2 + (1 - alpha**2) * x[:, 0] ** 2 / 2
        expected_variance = 1 / (1 + alpha)
        start = np.random.default_rng(6).normal(0.0, 1.0, (n, 1))

        simulation = TorchDiffusionMonteCarlo(
            potential_energy=lambda x: 0.5 * x[:, 0] ** 2, n_walkers=n, time_step=dt,
            max_time=steps * dt + 1e-9, dtype=torch.float64, seed=7,
            trial_log_gradient=lambda x: -alpha * x, local_energy=local,
            trial_log_value=lambda x: -0.5 * alpha * x[:, 0] ** 2,
        )
        variances = []
        simulation.run(start, snapshot_steps=range(steps // 2, steps + 1),
                       snapshot_callback=lambda step, run: variances.append(float(run.walkers.var())))
        self.assertLess(abs(np.mean(variances) - expected_variance), 0.01)
        self.assertLess(abs(float(simulation.growth_energies[steps // 2:].mean()) - 0.5), 0.01)
        self.assertLess(float(simulation.effective_time_step), dt)

        class InexactTrial:
            def __call__(self, x):
                return np.exp(-0.5 * alpha * x[:, 0] ** 2)

            def grad_log(self, x):
                return -alpha * x

            def local_energy(self, x):
                return local(x)

        class Recording(DiffusionMonteCarlo):
            variances = []

            def branch(self, current_energy=None):
                super().branch(current_energy)
                self.variances.append(float(self.walkers.var()))

        np.random.seed(8)
        simulation = Recording(
            potential_energy=lambda x: 0.5 * x[:, 0] ** 2, trial_wavefunction=InexactTrial(),
            n_walkers=n, time_step=dt, max_time=steps * dt + 1e-9, verbosity="WARNING",
        )
        simulation.run(start)
        self.assertLess(abs(np.mean(simulation.variances[steps // 2:]) - expected_variance), 0.01)
        self.assertLess(abs(np.mean(simulation.eloc_means[steps // 2:]) - 0.5), 0.01)

    def test_log_value_is_required(self):
        with self.assertRaises(ValueError):
            TorchDiffusionMonteCarlo(potential_energy=lambda x: x[:, 0],
                                     trial_log_gradient=lambda x: -x, local_energy=lambda x: x[:, 0])


if __name__ == "__main__":
    unittest.main()
