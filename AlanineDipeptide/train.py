"""Train the free-energy network on the constraint-aware forces.

Same network, loss, sampler and optimizer as the original
(``AlanineDipeptide.force_matching.training`` with
``AlanineDipeptide.compute_data.FORCE_MATCHING_CONFIG``). Only the settings in
``OVERRIDES`` differ; they were chosen with the short pilots in
``pilot_training.py`` (results in the README):

- No curvature penalties (``max_laplacian_penalty = max_hessian_penalty = 0``).
  With the original caps the calibrated weights sit at the caps (1e-3, 1e-4),
  which makes the penalty about 0.5 against a force-fit signal of about 0.07
  (force loss 1.93 vs 2.0 for a zero model). In 5-epoch pilots the full caps
  gave an over-smoothed surface (RMS 0.88 kT vs the MD histogram, 20% at
  phi>0, 11% of the weight on unvisited bins), 0.1x the caps gave 0.45 kT,
  and no penalty gave 0.15 kT with every model gate passed.
- ``penalty_warmup_epochs = 1`` (irrelevant without penalties). The original
  keeps the epoch with the lowest validation total while the penalty weights
  were still warming up, so later epochs were scored with larger penalties
  than epoch 1; the original run kept epoch 1.
- ``epochs = 5``, keeping the last epoch (``early_stop_min_delta = -1e9``)
  instead of 320 epochs selected by validation loss. The per-frame forces are
  noise-dominated: the validation force loss moves by about 1e-4 while
  longer training lowers the phi=0 barrier (oversampled sparse bins get their
  noise fitted). ``epoch_scan.py`` trained 1, 2, 3, 5, 8 and 12 epochs and
  ran the gates of ``validate_model.py``, which compare the model with the
  MD's occupancy, including sparse and empty bins. Epochs 1-5 pass; 8 and 12
  fail (and so did a 19-epoch run). Among the passing ones, 5 epochs agrees
  best with the sparse-bin occupancy. Kinetic references (MSM, MetaD) were
  not used for this choice.
"""

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from AlanineDipeptide.compute_data import FORCE_MATCHING_CONFIG
from AlanineDipeptide.force_matching.training import train_energy_model

DIRECTORY = Path(__file__).resolve().parent
OVERRIDES = dict(penalty_warmup_epochs=1, max_laplacian_penalty=0.0, max_hessian_penalty=0.0,
                 epochs=5, patience=6, early_stop_min_delta=-1e9)


def train(trajectory=DIRECTORY / "data" / "trajectory.npz", output=DIRECTORY / "data" / "energy_model.pt",
          **overrides):
    config = {**FORCE_MATCHING_CONFIG, **OVERRIDES, **overrides}
    with np.load(trajectory, allow_pickle=False) as saved:
        dihedrals, forces = saved["dihedrals"], saved["forces_cg_ref"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.time()
    _, checkpoint = train_energy_model(dihedrals, forces, config, device=device)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    summary = dict(best_epoch=checkpoint["best_epoch"], epochs_run=len(checkpoint["history"]),
                   minutes=(time.time() - started) / 60, config=config,
                   laplacian_penalty=checkpoint["selected_laplacian_penalty"],
                   hessian_penalty=checkpoint["selected_hessian_penalty"],
                   history=checkpoint["history"])
    output.with_suffix(".json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"Saved {output}: best epoch {checkpoint['best_epoch']} of {len(checkpoint['history'])}, "
          f"{summary['minutes']:.0f} min", flush=True)
    return output


if __name__ == "__main__":
    train()
