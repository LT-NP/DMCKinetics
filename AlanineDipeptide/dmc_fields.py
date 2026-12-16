"""DMC fields of the alanine model, for the long plain-DMC run (``long_dmc.py``).

Builds the model context read by ``src/plain_dmc``: the Fourier diffusion fit,
the cubic DMC fields on the 192 grid and the normalized timestep of
``compute_data.py``, with the FEM spectra saved by ``compute_data.prepare`` as
references. Run ``compute_data.py`` (or ``plot_figures.py``) first.
"""

import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

DATA = Path(__file__).resolve().parent / "data"


def load_npz(path):
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def setup(tensor="constrained", interpolation="cubic"):
    from AlanineDipeptide.compute_data import load_trajectory
    from AlanineDipeptide.diffusion import ConstantDiffusion, estimate_diffusion, fit_fourier_diffusion
    from AlanineDipeptide.force_matching.model import load_energy_model
    from AlanineDipeptide.quantum import DMCFields, PeriodicDMC, energy_derivatives, energy_values

    directory = DATA / tensor
    results = load_npz(directory / "results.npz")
    source = json.loads(str(results["settings"]))
    angles, tensors = load_trajectory(directory / "trajectory.npz")
    a0 = tensors.mean(axis=0)
    grid = estimate_diffusion(*angles, tensors, bins=source["grid_bins"])
    diffusion = fit_fourier_diffusion(grid, **source["diffusion"])
    energy = load_energy_model(directory / "energy_model.pt", torch.device("cpu"))
    config = source["dmc"]
    beta = source["quantum_beta"]
    fields = DMCFields(energy, diffusion, beta=beta, grid_size=config["field_grid_size"],
                       chunk_size=4096, interpolation=interpolation)
    references = {"tensor": load_npz(directory / "fem_spectrum_comparison.npz")["rates"],
                  "constant": load_npz(directory / "fem_constant.npz")["rates"]}
    return dict(fields=fields, energy_fn=lambda points: energy_values(energy, points, chunk_size=4096),
                derivatives=lambda nodes: energy_derivatives(energy, nodes, chunk_size=4096),
                models={"tensor": diffusion, "constant": ConstantDiffusion(a0)}, beta=beta,
                config=config, scale=float(np.trace(a0) / 2), source=source, references=references,
                old_spectrum=None, dmc_class=PeriodicDMC, interpolation=interpolation,
                energy_model=energy)
