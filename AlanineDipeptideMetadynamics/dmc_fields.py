"""DMC fields of the MetaD model, for the long plain-DMC run (``long_dmc.py``).

Builds the model context read by ``src/plain_dmc`` from data/results.npz
(written by ``compute_data.py``): the Fourier free energy and diffusion fits,
the cubic DMC fields, the normalized timestep, the trajectory-mean constant
tensor and the FEM references for both tensors.
"""

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

DATA = Path(__file__).resolve().parent / "data"


def setup(interpolation="cubic"):
    from AlanineDipeptideMetadynamics.constant import ConstantDiffusion
    from AlanineDipeptideMetadynamics.diffusion import PeriodicFourierDiffusion
    from AlanineDipeptideMetadynamics.energy import PeriodicFourierEnergy
    from AlanineDipeptideMetadynamics.fields import build_periodic_dmc_fields_from_fourier_energy

    with np.load(DATA / "results.npz", allow_pickle=False) as saved:
        original = dict(saved)
    source = json.loads(str(original["config"]))
    beta = source["shared"]["quantum_beta"]
    a0 = original["constant_diffusion_tensor"]
    diffusion = PeriodicFourierDiffusion(**source["shared"]["diffusion_fourier"])
    diffusion.coefficients = original["diffusion_coefficients"]
    energy = PeriodicFourierEnergy(**source["energy"])
    energy.coefficients = original["energy_coefficients"]
    fields = build_periodic_dmc_fields_from_fourier_energy(
        energy, diffusion, beta=beta, diffusion_scale=1., grid_size=source["dmc_field_grid_size"],
        interpolation=interpolation)
    return dict(fields=fields, energy_fn=energy.predict, derivatives=energy.derivatives,
                models={"tensor": diffusion, "constant": ConstantDiffusion(a0)}, beta=beta,
                config=dict(time_step_normalized=source["dmc_base_time_step"]),
                scale=float(np.trace(a0) / 2), source=source,
                references={label: original[f"{label}_fem_rates"] for label in ("tensor", "constant")},
                energy_model=energy, interpolation=interpolation)
