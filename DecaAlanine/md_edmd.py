"""Reversible EDMD (VAC) of the MD time series with the structured bases.

    python DecaAlanine/md_edmd.py

Implied rates (ns^-1) of the eight 500 ns runs at lags 0.1-25 ns, for two
nested bases, all runs and the two halves (runs 0-3 / 4-7). This is the MD's
own kinetics; its rates have physical units and are compared with the model
only through ratios. Writes ``data/md_edmd.json``.
"""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from DecaAlanine.gedmd import structured_frequencies
from DecaAlanine.vac import LaggedAccumulator

FRAME_NS = 0.005
LAGS = [20, 100, 200, 400, 1000, 2000, 5000]
BASES = {"single 4": dict(single=4, residue=0, neighbour=0),
         "+ neighbour 2": dict(single=4, residue=4, neighbour=2)}


def main():
    from DecaAlanine.inputs import MD_DIR
    from DecaAlanine.preprocessing import COARSE_ORDER, angle_runs
    runs = [np.asarray(run[:, COARSE_ORDER], dtype=np.float32) for run in angle_runs(MD_DIR)]
    out = {}
    for name, spec in BASES.items():
        k = structured_frequencies(**spec)
        groups = {"all": runs, "runs 0-3": runs[:4], "runs 4-7": runs[4:]}
        out[name] = {}
        for label, group in groups.items():
            accumulator = LaggedAccumulator(k, LAGS)
            for run in group:
                accumulator.add(run[:, None, :], batch=1)
            out[name][label] = {f"{lag * FRAME_NS:g}": accumulator.rates(lag, FRAME_NS).tolist() for lag in LAGS}
            for lag in LAGS:
                rates = out[name][label][f"{lag * FRAME_NS:g}"]
                print(f"{name:14s} {label:9s} lag {lag * FRAME_NS:6.2f} ns: "
                      + " ".join(f"{r:7.4f}" for r in rates[:6]), flush=True)
    path = Path(__file__).resolve().parent / "data" / "md_edmd.json"
    path.write_text(json.dumps(dict(frame_ns=FRAME_NS, lags=LAGS, results=out), indent=1))


if __name__ == "__main__":
    main()
