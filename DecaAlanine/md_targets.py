"""MD targets for the free-energy model: ``data/md_targets.json``.

    python DecaAlanine/md_targets.py

Every statistic of ``observables.py`` is computed for each of the eight 500 ns
runs. The target is the mean over the runs, the uncertainty the run-to-run
standard error (the runs start from the same structure but are statistically
consistent, see the README). A small floor keeps near-zero statistics from
getting a vanishing error.
"""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from DecaAlanine.observables import RARE_LEVEL, pooled_histogram, statistics

FLOORS = dict(region=5e-4, helix_count=2e-3, helix_mean=0.02, helix_pairs=2e-3, rare=2e-4)
PATH = Path(__file__).resolve().parent / "data" / "md_targets.json"


def md_runs():
    from DecaAlanine.inputs import MD_DIR
    from DecaAlanine.preprocessing import COARSE_ORDER, angle_runs
    return [np.asarray(run[:, COARSE_ORDER], dtype=np.float32) for run in angle_runs(MD_DIR)]


def load_targets():
    targets = json.loads(PATH.read_text())
    targets["rare_mask"] = np.array(targets["rare_mask"], dtype=bool)
    return targets


def main():
    runs = md_runs()
    pooled = sum(pooled_histogram(run) for run in runs) / len(runs)
    rare_mask = pooled <= RARE_LEVEL
    per_run = [statistics(run, rare_mask) for run in runs]
    mean = {k: np.mean([s[k] for s in per_run], 0) for k in per_run[0]}
    se = {k: np.std([s[k] for s in per_run], 0, ddof=1) / np.sqrt(len(runs)) for k in per_run[0]}
    train = {k: np.mean([s[k] for s in per_run[:5]], 0) for k in per_run[0]}
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(dict(
        mean={k: v.tolist() for k, v in mean.items()}, se={k: v.tolist() for k, v in se.items()},
        train_runs_mean={k: v.tolist() for k, v in train.items()}, floor=FLOORS,
        rare_mask=rare_mask.tolist(), rare_level=RARE_LEVEL, n_runs=len(runs)), indent=1))
    print(f"Saved {PATH}")
    np.set_printoptions(precision=4, suppress=True)
    for k in mean:
        print(k, "\n mean", mean[k], "\n se  ", se[k])


if __name__ == "__main__":
    main()
