"""gEDMD rates against basis size on MD frames or on saved DMC samples.

    python DecaAlanine/basis_study.py md            # all 800,008 MD frames
    python DecaAlanine/basis_study.py run [NAME...] # snapshots of data/runs/NAME.npz (t >= --burn-in)

Without names, run uses the four paper populations, a burn-in of 20,
CUDA and at most 641 functions.

For every basis the rates are computed on all samples and on independent
parts (MD: runs 0-3 / 4-7; DMC: each named population, or even / odd
snapshots of a single one), which shows when the basis starts to fit
sampling noise. Galerkin rates can only fall as a nested basis
grows; a fall that the halves do not share is noise. Writes
``data/basis/<label>.json``.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from DecaAlanine import PAPER_MODEL, PAPER_RUNS
from DecaAlanine.gedmd import Accumulator, cross_validated, rff_frequencies, solve, structured_frequencies

OUT = Path(__file__).resolve().parent / "data" / "basis"
LADDER = {
    "paper RFF (90)": dict(rff=True),
    "single 1": dict(single=1, residue=0, neighbour=0),
    "single 4": dict(single=4, residue=0, neighbour=0),
    "+ residue 2": dict(single=4, residue=2, neighbour=0),
    "+ residue 3": dict(single=4, residue=3, neighbour=0),
    "+ residue 4": dict(single=4, residue=4, neighbour=0),
    "+ neighbour 1": dict(single=4, residue=4, neighbour=1),
    "+ neighbour 2": dict(single=4, residue=4, neighbour=2),
    "+ triple 1": dict(single=4, residue=4, neighbour=2, triple=1),
    "+ triple 2": dict(single=4, residue=4, neighbour=2, triple=2),
    "+ all pairs 2": dict(single=4, residue=4, neighbour=2, triple=2, pairs="all"),
    "+ all pairs 3": dict(single=4, residue=4, neighbour=2, triple=2, all_pairs_order=3),
}


def frequencies(spec):
    if spec.get("rff"):
        return rff_frequencies()
    spec = dict(spec)
    order = spec.pop("all_pairs_order", None)
    if order is None:
        return structured_frequencies(**spec)
    # Neighbour couplings to order ``neighbour`` plus every torsion pair to ``order``.
    from DecaAlanine.gedmd import _canonical
    base = structured_frequencies(**{**spec, "pairs": "neighbour"})
    wide = structured_frequencies(single=0, residue=0, neighbour=order, pairs="all")
    return _canonical(np.vstack((base, wide)))


def study(groups, a0, *, state=None, device, cutoff, label, max_functions=None):
    """``groups``: list of lists of sample batches; rates on all and on each group.

    With two or more groups, ``cv`` holds cross-validated rates: functions
    fitted on the first half of the groups, measured on the second, and the
    reverse (``gedmd.cross_validated``)."""
    results = {}
    for name, spec in LADDER.items():
        if max_functions and 1 + 2 * len(frequencies(spec)) > max_functions:
            continue
        k = frequencies(spec)
        started = time.monotonic()
        accumulators = []
        for group in groups:
            accumulator = Accumulator(k, a0, state_coefficients=state, device=device)
            for batch in group:
                accumulator.add(batch)
            accumulators.append(accumulator)
        matrices = [a.matrices() for a in accumulators]
        weights = np.array([a.count for a in accumulators], dtype=float)
        pooled = tuple(sum(w * m[i] for w, m in zip(weights, matrices)) / weights.sum() for i in range(2))
        rates, rank = solve(*pooled, cutoff=cutoff)
        halves = [solve(*m, cutoff=cutoff)[0] for m in matrices]
        cv = []
        if len(matrices) >= 2:
            split = len(matrices) // 2
            parts = []
            for chosen, wts in ((matrices[:split], weights[:split]), (matrices[split:], weights[split:])):
                parts.append(tuple(sum(w * m[i] for w, m in zip(wts, chosen)) / wts.sum() for i in range(2)))
            cv = [cross_validated(parts[0], parts[1], cutoff=cutoff).tolist(),
                  cross_validated(parts[1], parts[0], cutoff=cutoff).tolist()]
        results[name] = dict(functions=1 + 2 * len(k), rank=rank, rates=rates.tolist(),
                             halves=[h.tolist() for h in halves], cv=cv)
        print(f"{label:12s} {name:16s} {1 + 2 * len(k):5d} fns: " + " ".join(f"{r:7.3f}" for r in rates[:6])
              + "   halves mode 1: " + " / ".join(f"{h[0]:.3f}" for h in halves)
              + ("   cv mode 1: " + " / ".join(f"{c[0]:.3f}" for c in cv) if cv else "")
              + f"   ({time.monotonic() - started:.0f} s)", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=("md", "run"))
    parser.add_argument("names", nargs="*")
    parser.add_argument("--burn-in", type=float)
    parser.add_argument("--state", action="store_true", help="Use s(z) a0 in the Dirichlet form.")
    parser.add_argument("--device")
    parser.add_argument("--cutoff", type=float, default=1e-6)
    parser.add_argument("--label", default=None)
    parser.add_argument("--max-functions", type=int, default=None, help="Skip larger bases.")
    args = parser.parse_args()

    paper = args.source == "run" and not args.names
    if args.burn_in is None:
        args.burn_in = 20.0 if paper else 0.0
    if args.device is None:
        args.device = "cuda" if paper else "cpu"
    if paper:
        args.names = list(PAPER_RUNS)
        if args.max_functions is None:
            args.max_functions = 641
        if args.label is None:
            args.label = PAPER_MODEL + ("_state" if args.state else "")

    from DecaAlanine.inputs import ORIGINAL_DIR, load_npz
    dataset = load_npz(ORIGINAL_DIR / "dataset.npz")
    state = dataset["state_coefficients"] if args.state else None
    if args.source == "md":
        from DecaAlanine.inputs import MD_DIR
        from DecaAlanine.preprocessing import COARSE_ORDER, angle_runs
        runs = [np.asarray(run[:, COARSE_ORDER], dtype=np.float32) for run in angle_runs(MD_DIR)]
        groups = [runs[:4], runs[4:]]
        label = args.label or "md" + ("_state" if args.state else "")
    else:
        per_run = []
        for name in args.names:
            run = np.load(Path(__file__).resolve().parent / "data/runs" / f"{name}.npz")
            per_run.append(list(run["snapshots"][run["snapshot_times"] >= args.burn_in - 1e-9]))
        # Independent populations are the halves when there are several; else even/odd snapshots.
        groups = per_run if len(per_run) > 1 else [per_run[0][0::2], per_run[0][1::2]]
        label = args.label or "_".join(args.names)
    results = study(groups, dataset["a0"], state=state, device=args.device, cutoff=args.cutoff, label=label,
                    max_functions=args.max_functions)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{label}.json").write_text(json.dumps(dict(source=args.source, names=args.names, burn_in=args.burn_in,
                                                       state=args.state, cutoff=args.cutoff, results=results), indent=1))


if __name__ == "__main__":
    main()
