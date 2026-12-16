"""Check double-well cache handling and reference relaxation rates."""

from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ModelSystems"))
from DoubleWell import compute_data as compute


class DoubleWellReferenceTest(unittest.TestCase):
    def test_convergence_initializations_keep_separate_caches(self):
        settings = {
            "n_beta_values": 1, "tau_values": [0.05], "n_repetitions": 2,
            "n_walkers": 128, "basis_n_features": 4,
        }
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            # Supplied reference inputs keep this cache-routing test independent of FEM.
            np.savez(directory / "fem_reference.npz", betas=[1.0], relaxation_times=[1.0])
            np.savez(directory / "spectrum.npz", fem_rates=[0.0, 1.0], dmc_rates=[0.0, 1.0])
            with patch.dict(compute.DMC_CONFIG, settings), patch.object(compute, "FEM_BETAS", np.array([1.0])):
                compute.prepare_data(directory, convergence_init="localized")
                localized = directory / "dmc_convergence.npz"
                original = localized.read_bytes()
                compute.prepare_data(directory)
                uniform = directory / "dmc_convergence_uniform.npz"
                self.assertEqual(localized.read_bytes(), original)
                with np.load(localized, allow_pickle=False) as saved:
                    self.assertEqual(json.loads(str(saved["config"]))["init_domain"], [-1.01, -0.99])
                with np.load(uniform, allow_pickle=False) as saved:
                    self.assertEqual(json.loads(str(saved["config"]))["init_domain"], [-2.2, 2.2])
                    self.assertTrue(np.all(np.isfinite(saved["relaxation_time_samples"])))
                uniform_original = uniform.read_bytes()
                compute.prepare_data(directory, convergence_init="uniform")
                compute.prepare_data(directory, convergence_init="localized")
                self.assertEqual(localized.read_bytes(), original)
                self.assertEqual(uniform.read_bytes(), uniform_original)
        self.assertNotIn("init_domain", compute.DMC_CONFIG)

    def test_spectrum_matches_reference_rates(self):
        config = compute.SPECTRUM_CONFIG
        run = compute.run_double_well_dmc_sampler(
            K=compute.K, beta=compute.SPECTRUM_BETA,
            n_walkers=config["n_walkers"], time_step=config["time_step"],
            max_time=config["max_time"], init_domain=config["init_domain"],
            seed=config["seed"],
        )
        samples = run["dmc"].walkers
        weights = compute.dmc_reweighting_weights(
            samples[:, 0], K=compute.K, beta=compute.SPECTRUM_BETA
        )
        basis = compute.build_constant_rff_basis(
            n_features=config["n_features"], sigma=config["sigma"],
            seed=config["basis_seed"],
        )
        rates = compute.pymolkin_generator_model_rates_from_samples(
            samples, basis, weights=weights, beta=compute.SPECTRUM_BETA,
            tol=config["tol"],
        )
        # Reference spectrum for the seeded DMC run and feature SVD fit.
        reference = [0.0, 0.02901345, 8.418439, 13.74161, 18.89760, 28.59171]
        # Allow small BLAS-dependent roundoff in the SVD projection.
        np.testing.assert_allclose(rates[:6], reference, rtol=2e-3, atol=1e-9)
        self.assertTrue(np.all(np.isfinite(rates)))
        self.assertTrue(np.all(rates >= 0))


if __name__ == "__main__":
    unittest.main()
