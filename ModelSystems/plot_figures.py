"""Generate both model-system figure sets, then their combined potential figure."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_report import add_refresh_arguments, apply_refresh, run_scripts

REFRESH_STAGES = ("potentials", "fem", "spectrum", "convergence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_refresh_arguments(parser, REFRESH_STAGES)
    parser.add_argument("--convergence-init", choices=("localized", "uniform"), default="uniform",
                        help="Choose the DoubleWell convergence initialization.")
    args = parser.parse_args()
    stages = apply_refresh(parser, args, REFRESH_STAGES)
    directory = Path(__file__).resolve().parent
    options = ["--refresh", ",".join(stages)] if stages else []
    # The two system scripts refresh potentials too, so the combined figure
    # only reads them.
    runs = [
        ("DoubleWell/plot_figures.py",
         [*options, "--convergence-init", args.convergence_init]),
        ("LemonSlice/plot_figures.py", options),
        ("plot_potentials.py", []),
    ]
    run_scripts(
        [[sys.executable, directory / script, *script_options] for script, script_options in runs],
        "ModelSystems",
    )


if __name__ == "__main__":
    main()
