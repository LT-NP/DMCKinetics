"""Score sampled model populations against the MD targets.

    python DecaAlanine/validate_model.py LABEL RUN [RUN ...] [--burn-in T]

Pools the snapshots with t >= burn-in of the named ``data/runs/RUN.npz``
populations, scores each run alone and the pool against
``data/md_targets.json`` (``observables.score``), and writes
``data/validation/LABEL.json``. ``--verbose`` prints the scores. Runs from different starts that agree with each
other and with the MD are the evidence that a model is good and equilibrated.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from DecaAlanine.md_targets import load_targets
from DecaAlanine.observables import score, statistics

HERE = Path(__file__).resolve().parent


def summarize(name, result, verbose=False):
    if not verbose:
        return
    groups = {k: v for k, v in result.items() if isinstance(v, dict)}
    parts = [f"{k} rms {v['rms_z']:.1f} max {v['max_abs_z']:.1f}" for k, v in groups.items()]
    helix = groups["helix_mean"]["value"][0]
    alpha_l = np.mean(np.array(groups["region"]["value"])[:, 3])
    print(f"{name:28s} {'PASS' if result['passed'] else 'fail'} | helix {helix:.3f}, alphaL {100 * alpha_l:.2f}% | "
          + "; ".join(parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("label")
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--burn-in", type=float, default=0.0)
    parser.add_argument("--verbose", action="store_true", help="print the score of each run and of the pool")
    args = parser.parse_args()
    targets = load_targets()
    out, pooled = {}, []
    for name in args.runs:
        run = np.load(HERE / "data" / "runs" / f"{name}.npz")
        keep = run["snapshot_times"] >= args.burn_in - 1e-9
        sample = run["snapshots"][keep].reshape(-1, 16)
        pooled.append(sample)
        out[name] = score(statistics(sample, targets["rare_mask"]), targets)
        summarize(name, out[name], args.verbose)
    out["pooled"] = score(statistics(np.concatenate(pooled), targets["rare_mask"]), targets)
    summarize("pooled", out["pooled"], args.verbose)
    path = HERE / "data" / "validation" / f"{args.label}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(runs=args.runs, burn_in=args.burn_in, results=out), indent=1))


if __name__ == "__main__":
    main()
