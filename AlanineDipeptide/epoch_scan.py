"""Choose the training length with the MD's own sparse-bin occupancy.

The validation force loss cannot see what longer training changes: it is
dominated by well-sampled bins, while the sampler oversamples sparse bins
(barriers), where the noisy forces get fitted. Here the network is trained
for E epochs (the last epoch is kept) for several E, and each model is run
through the gates of ``validate_model``, including the sparse- and empty-bin
occupancy checks. The FEM spectrum is recorded for information only; the
MSM and MetaD comparisons are not used to choose E.
Results: data/epoch_scan/summary.json.
"""

import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from AlanineDipeptide.compute_data import DIFFUSION_CONFIG, GRID_BINS, load_trajectory
from AlanineDipeptide.diffusion import estimate_diffusion, fit_fourier_diffusion
from AlanineDipeptide.force_matching.model import load_energy_model
from AlanineDipeptide.train import train
from AlanineDipeptide.validate_model import DATA, validate
from periodic_fem import estimate_periodic_fem_spectrum

EPOCHS = (1, 2, 3, 5, 8, 12)


def fem_rates(model_path, diffusion):
    model = load_energy_model(model_path, torch.device("cpu"))
    return estimate_periodic_fem_spectrum(model, diffusion, beta=1.0, diffusion_scale=1.0,
                                          mesh_size=72, n_modes=6).normalized_eigenvalues


def main():
    out = DATA / "epoch_scan"
    out.mkdir(parents=True, exist_ok=True)
    angles, tensors = load_trajectory(DATA / "constrained" / "trajectory.npz")
    diffusion = fit_fourier_diffusion(estimate_diffusion(*angles, tensors, bins=GRID_BINS), **DIFFUSION_CONFIG)
    summary_file = out / "summary.json"
    summary = json.loads(summary_file.read_text()) if summary_file.exists() else {}
    for epochs in EPOCHS:
        if str(epochs) in summary:
            continue
        path = out / f"epochs_{epochs}.pt"
        # A very negative min_delta makes train_energy_model keep the last epoch.
        train(output=path, epochs=epochs, patience=epochs + 1, early_stop_min_delta=-1e9)
        report = validate(path, output=None, msm=False)
        rates = fem_rates(path, diffusion)
        summary[str(epochs)] = dict(failures=report["failures"], network=report["models"]["network"],
                                    sparse=report["sparse"], fem_rates=rates.tolist())
        print(f"=== {epochs} epochs: {len(report['failures'])} failed gate(s); FEM lambda_1-3 {np.round(rates[1:4], 4)}",
              flush=True)
        summary_file.write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
