"""Long plain branching DMC of the MetaD model, pooled into reversible gEDMD.

Unguided DMC with branching (no trial wavefunction, no importance sampling),
the production move and timestep, and walkers started uniformly on the torus.
After the burn-in, snapshots are pooled into gEDMD with the complete Fourier
basis of order 10 and half-Boltzmann weights. The run loop is
``src/plain_dmc/run.py``; this script only supplies the model
(``dmc_fields.py``) and the settings. The defaults are those of the reported
run (4 x 1,000,000 walkers to t = 40, about 4.7 h on an RTX A3000).

Outputs in data/long_dmc/ (or ``--output``): history.json, snapshots/ and
results.npz. An existing results.npz is never overwritten unless
``--overwrite`` is given.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from AlanineDipeptideMetadynamics.dmc_fields import setup
from plain_dmc.run import add_run_arguments, check_output, run_plain_dmc

DIRECTORY = Path(__file__).resolve().parent
OUTPUT = DIRECTORY / "data" / "long_dmc"
SEED = 20261115


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_arguments(parser, walkers=1_000_000, total_time=40.0, burn_in=20.0, windows=4, seed=SEED,
                      output=OUTPUT)
    args = parser.parse_args()
    check_output(args)
    run_plain_dmc(setup("cubic"), args, args.output, label="metadynamics")


if __name__ == "__main__":
    main()
