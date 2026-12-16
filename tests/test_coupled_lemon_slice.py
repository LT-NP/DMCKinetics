"""Check coupled-potential derivatives and the angular coarse model."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from CoupledLemonSlice.potential import CoupledLemonSliceMDPotential
from ModelSystems.LemonSlice.potential import LemonSliceMDPotential


class CoupledPotentialTest(unittest.TestCase):
    def test_zero_coupling_recovers_uncoupled_potential(self):
        points = np.array([[0.6, 0.5], [1.3, -0.7], [-0.9, 0.6]])
        coupled = CoupledLemonSliceMDPotential(epsilon=0)
        uncoupled = LemonSliceMDPotential()
        for name in ("_md_potential", "_md_gradient", "_md_laplacian"):
            np.testing.assert_allclose(getattr(coupled, name)(points), getattr(uncoupled, name)(points))

    def test_cartesian_gradient_and_laplacian(self):
        potential = CoupledLemonSliceMDPotential(epsilon=4)
        points = np.array([[0.7, 0.4], [1.2, -0.8], [-0.9, 0.7]])
        h = 1e-5
        gradient = np.empty_like(points)
        laplacian = np.zeros(len(points))
        for dimension in range(2):
            step = np.zeros(2)
            step[dimension] = h
            gradient[:, dimension] = (potential.potential(points + step) - potential.potential(points - step)) / (2 * h)
            laplacian += (potential._md_gradient(points + step)[:, dimension] - potential._md_gradient(points - step)[:, dimension]) / (2 * h)
        np.testing.assert_allclose(potential._md_gradient(points), gradient, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(potential._md_laplacian(points), laplacian, rtol=1e-7, atol=1e-6)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Install the coupled extra for angular-model tests.")
class AngularModelTest(unittest.TestCase):
    def test_uncoupled_angular_integrals_separate(self):
        from CoupledLemonSlice.angular import angular_free_energy_numerical, angular_diffusion_factor_quadrature
        phi = np.linspace(-2.6, 2.6, 19)
        free_energy = angular_free_energy_numerical(phi, 2, epsilon=0, n_r=800)
        angular_potential = np.cos(4 * phi) + 1 / np.cos(phi / 2)
        np.testing.assert_allclose(free_energy - free_energy[0], angular_potential - angular_potential[0], atol=1e-12)
        diffusion = angular_diffusion_factor_quadrature(phi, 2, epsilon=0, n_r=800)
        np.testing.assert_allclose(diffusion, np.full_like(phi, diffusion[0]), atol=1e-12)

    def test_batched_autograd_preserves_network_derivatives(self):
        import torch
        from CoupledLemonSlice.angular import neural_free_energy_and_derivatives, _neural_derivatives_batch
        from CoupledLemonSlice.force_matching.periodic_angle import build_periodic_one_angle_mlp
        phi = np.linspace(-2.7, 2.7, 23)
        model = build_periodic_one_angle_mlp(
            phi, width=8, depth=2, n_fourier_frequencies=4, device=torch.device("cpu")
        )
        expected = _neural_derivatives_batch(model, phi)
        actual = neural_free_energy_and_derivatives(model, phi, batch_size=7)
        for a, b in zip(actual, expected):
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12)

    def test_constant_diffusion_has_the_expected_variance(self):
        from CoupledLemonSlice.angular import VariableDiffusionAngularDMC
        sampler = VariableDiffusionAngularDMC(
            diffusion=lambda phi: np.full_like(phi, 1.8),
            diffusion_derivative=np.zeros_like, beta=2.0,
            potential_energy=lambda phi: np.zeros(len(phi)), time_step=1e-4,
            dimension=1, verbosity="WARNING",
        )
        sampler.walkers = np.zeros((80_000, 1))
        state = np.random.get_state()
        try:
            np.random.seed(123)
            sampler.diffuse()
        finally:
            np.random.set_state(state)
        self.assertAlmostEqual(float(np.var(sampler.walkers)), 2 * 1.8 * 1e-4 / 2, delta=4e-6)


if __name__ == "__main__":
    unittest.main()
