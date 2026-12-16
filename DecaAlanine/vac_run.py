"""Time-lagged rates of an equilibrated model population, accumulated on the fly.

    python DecaAlanine/vac_run.py LABEL --weights W --start-file RUN.npz [options]

Walkers start from an equilibrated population (``final_walkers`` of a
``run.py`` output) and move with a small Metropolis-adjusted step (default
twice the original, acceptance ~99.5%, so the clock is the dynamics' clock).
Every ``--record`` time units the angles of ``--tracked`` walkers enter a ring
buffer; for each lag, the reversible correlation matrices of a Fourier basis
(``vac.LaggedAccumulator``) are accumulated between the newest record and the
one ``lag`` records earlier. Writes ``data/vac/LABEL.json`` with the implied
rates per lag; like gEDMD rates they are upper bounds, but they decrease
towards the true rates as the lag grows.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "src"))

from DecaAlanine.basis_study import LADDER, frequencies
from DecaAlanine.sampler import ExactTrialSampler, load_model
from DecaAlanine.vac import LaggedAccumulator


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("label")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--start-file", required=True)
    parser.add_argument("--walkers", type=int, default=50_000)
    parser.add_argument("--tracked", type=int, default=20_000)
    parser.add_argument("--dt-factor", type=float, default=2.0)
    parser.add_argument("--time", type=float, default=40.0)
    parser.add_argument("--record", type=float, default=0.05)
    parser.add_argument("--lags", type=int, nargs="+", default=[1, 2, 5, 10, 20, 40, 80])
    parser.add_argument("--bases", nargs="+", default=["single 4", "+ neighbour 2"])
    parser.add_argument("--state", action="store_true")
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--branching", action=argparse.BooleanOptionalAction, default=True,
                        help="Evaluate the local energy and branch every step (default); "
                             "--no-branching skips it (about 30 times faster, identical walkers).")
    args = parser.parse_args()

    model, dataset, base_dt = load_model(weights=args.weights)
    rng = np.random.default_rng(args.seed)
    pool = np.load(args.start_file)["final_walkers"]
    walkers = pool[rng.choice(len(pool), args.walkers, replace=len(pool) < args.walkers)]
    dt = args.dt_factor * base_dt
    sampler = ExactTrialSampler(model, dataset["a0"], time_step=dt, seed=args.seed + 1,
                                state_coefficients=dataset["state_coefficients"] if args.state else None,
                                branching=args.branching)
    sampler.start(walkers)
    record_steps = max(1, int(round(args.record / dt)))
    record_time = record_steps * dt
    n_records = int(round(args.time / record_time))
    accumulators = {name: LaggedAccumulator(frequencies(LADDER[name]), args.lags) for name in args.bases}
    window = max(args.lags) + 1
    buffer = []
    started = time.monotonic()
    out = HERE / "data" / "vac" / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    def save(records, final=False):
        result = dict(settings=vars(args), record_time=record_time, records=records,
                      rates={name: {f"{lag * record_time:.4g}": acc.rates(lag, record_time).tolist()
                                    for lag in args.lags if acc.count[lag]}
                             for name, acc in accumulators.items()}, final=final)
        out.write_text(json.dumps(result, indent=1))
        return result

    for record in range(n_records + 1):
        if record:
            for _ in range(record_steps):
                sampler.step()
        buffer.append(sampler.walkers[:args.tracked].clone())
        if len(buffer) > window:
            buffer.pop(0)
        for acc in accumulators.values():
            for lag in args.lags:
                if len(buffer) > lag:
                    acc.add_pair(buffer[-1 - lag], buffer[-1], lag)
        if record and record % max(1, n_records // 10) == 0:
            result = save(record)
            last = args.bases[-1]
            print(f"{args.label}: t = {record * record_time:.2f}, acceptance {sampler.acceptance:.4f}, "
                  + ", ".join(f"lag {k}: {v[0]:.4f}" for k, v in result["rates"][last].items())
                  + f" ({time.monotonic() - started:.0f} s)", flush=True)
    save(n_records, final=True)
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
