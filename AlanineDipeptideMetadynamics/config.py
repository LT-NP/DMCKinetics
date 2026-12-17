"""Temperature, Fourier diffusion, basis, gEDMD, and FEM parameters."""

from __future__ import annotations

import json

import numpy as np
from py_molkin.models.basis_sets import PolynomialBasis, RandomFourierFeatures
from py_molkin.models.basis_sets.random_fourier_features import (
    PeriodicGaussianSampler,
)

TEMPERATURE_K = 300.0
QUANTUM_BETA = 1.0
DMC_COMPARISON_WALKERS = 5_000
DIFFUSION_SPECTRUM_CONVENTION = "raw_fitted_tensor"

DIFFUSION_FOURIER_CONFIG = {
    "order": 6,
    "ridge": 1.0e-5,
}
GEDMD_BASIS_CONFIG = {
    "n_rff": 96,
    "length_scale": 0.5,
    "frequency_seed": 31415,
    "phase_seed": 27182,
}
GEDMD_CONFIG = {
    "n_modes": 8,
    "mass_tolerance": 1.0e-9,
    "ridge": 1.0e-10,
}
FEM_CONFIG = {
    "mesh_sizes": (48, 72),
    "n_modes": GEDMD_CONFIG["n_modes"],
    "eigen_tolerance": 1.0e-9,
}


def alanine_spectrum_config_signature() -> str:
    """Serialize every setting that must match across spectrum calculations."""
    return json.dumps(
        {
            "temperature_k": TEMPERATURE_K,
            "quantum_beta": QUANTUM_BETA,
            "dmc_walkers": DMC_COMPARISON_WALKERS,
            "diffusion_spectrum_convention": DIFFUSION_SPECTRUM_CONVENTION,
            "diffusion_fourier": DIFFUSION_FOURIER_CONFIG,
            "gedmd_basis": GEDMD_BASIS_CONFIG,
            "gedmd": GEDMD_CONFIG,
            "fem": FEM_CONFIG,
        },
        sort_keys=True,
    )


def build_alanine_gedmd_basis():
    """Build the deterministic periodic RFF-plus-constant comparison basis."""
    sampler = PeriodicGaussianSampler(
        length_scale=GEDMD_BASIS_CONFIG["length_scale"],
        period=2.0 * np.pi,
    )
    frequencies = sampler.sample(
        GEDMD_BASIS_CONFIG["n_rff"],
        2,
        rng=np.random.default_rng(GEDMD_BASIS_CONFIG["frequency_seed"]),
    )
    return RandomFourierFeatures(
        omega=frequencies,
        real=True,
        seed=GEDMD_BASIS_CONFIG["phase_seed"],
        autodiff=False,
    ) + PolynomialBasis(d=2, degree=0)
