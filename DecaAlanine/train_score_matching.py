"""Rebuild dataset.npz and energy_model.pt from raw MD using the paper settings on CPU."""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("repo", nargs="?", type=Path, default=Path(__file__).resolve().parents[1],
                    help="DMCKinetics root (defaults to this checkout)")
parser.add_argument("reference", nargs="?", type=Path,
                    help="Optional directory containing the paper files for comparison")
args = parser.parse_args()
repo, reference = args.repo.resolve(), args.reference
sys.path[:0] = [str(repo), str(repo / "src")]

import numpy as np
import torch

from DecaAlanine.inputs import MD_DIR, ORIGINAL_DIR, RUN_SPLIT, TEMPERATURE_K
from DecaAlanine.preprocessing import preprocess, score_angles
from DecaAlanine.score_matching.training import (
    SCORE_MATCHING_CONFIG, score_checkpoint, train_score_model,
)

assert ORIGINAL_DIR.resolve().is_relative_to(repo), ORIGINAL_DIR
ORIGINAL_DIR.mkdir(parents=True, exist_ok=False)

preprocess(MD_DIR, ORIGINAL_DIR / "dataset.npz", train_runs=RUN_SPLIT["train"], stride=5,
           gedmd_rows=50_000, state_ridge=1.0e-2, check_frames=10_000)

angles, labels, signature = score_angles(MD_DIR, RUN_SPLIT, TEMPERATURE_K)
model, history = train_score_model(angles["train"], angles["validation"],
                                   config=SCORE_MATCHING_CONFIG, device="cpu")
torch.save(score_checkpoint(model, config=SCORE_MATCHING_CONFIG, history=history,
                            torsion_labels=labels, dataset_signature=signature,
                            temperature_k=TEMPERATURE_K),
           ORIGINAL_DIR / "energy_model.pt")

if reference is None:
    sys.exit(0)

new = torch.load(ORIGINAL_DIR / "energy_model.pt", map_location="cpu", weights_only=False)["state_dict"]
old = torch.load(reference / "energy_model.pt", map_location="cpu", weights_only=False)["state_dict"]
same = new.keys() == old.keys() and all(torch.equal(new[k], old[k]) for k in old)
print("SCORE-MATCHED NETWORK:", "IDENTICAL to the paper network" if same else "DIFFERENT from the paper network")
a, b = np.load(ORIGINAL_DIR / "dataset.npz"), np.load(reference / "dataset.npz")
worst = max(float(np.max(np.abs(a[k] - b[k]))) if a[k].dtype.kind == "f" else float(not np.array_equal(a[k], b[k]))
            for k in b.files)
print(f"DATASET (a0, s(z), gEDMD frames): largest difference from the paper file {worst:.1e}")
