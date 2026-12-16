"""Plot double-well spectra and DMC convergence from saved data.

Cached data in data/ is reused. Use --refresh STAGES (potentials, fem,
spectrum, convergence, or all) to recompute; FEM needs the FEM environment.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from figures import FONT_SIZE, plot_convergence, plot_spectrum, plt, save_figure
from potential_plots import prepare_potentials
from run_report import add_refresh_arguments, apply_refresh, summary

REFRESH_STAGES = ("potentials", "fem", "spectrum", "convergence")

SPECTRUM_LEGEND_POSITIONS = {
    "eigenvalues_y": 0.72,
    "timescales_y": 0.25,
}

# Convergence plot settings: font sizes are in points; figure size is in inches.
DMC_TIME_MAX = 2.0  # Show cached DMC runs up to this time.
CONVERGENCE_PLOT = {
    "figure_size": (10.8, 6.0),
    "x_tick_spacing": 0.5,
    "title_size": 22.4,
    "x_label_size": 18,
    "y_label_size": 18,
    "right_y_label_size": 18,  # Beta labels for the FEM reference lines.
    "x_tick_size": 15,
    "y_tick_size": 15,
    "right_y_tick_size": 15,
    "legend_size": 17,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_refresh_arguments(parser, REFRESH_STAGES)
    parser.add_argument(
        "--convergence-init",
        choices=("localized", "uniform"),
        default="uniform",
        help="Convergence walkers: near the left minimum or uniform over both wells.",
    )
    args = parser.parse_args()
    apply_refresh(parser, args, REFRESH_STAGES)
    directory = Path(__file__).resolve().parent
    data_dir = directory / "data"
    figure_dir = directory / "figures"

    # Refresh the potential grids for the combined figure in ModelSystems/figures/.
    prepare_potentials()

    convergence_name = (
        "dmc_convergence.npz"
        if args.convergence_init == "localized"
        else "dmc_convergence_uniform.npz"
    )
    from compute_data import prepare_data

    prepare_data(data_dir, convergence_init=args.convergence_init)

    with plt.rc_context({"font.size": FONT_SIZE}):
        with np.load(data_dir / "spectrum.npz", allow_pickle=False) as saved:
            plot_spectrum(
                dict(saved), figure_dir, legend_positions=SPECTRUM_LEGEND_POSITIONS
            )
        with np.load(data_dir / convergence_name, allow_pickle=False) as saved:
            convergence = dict(saved)
        left, right = json.loads(str(convergence["config"]))["init_domain"]
        fig, ax = plt.subplots(
            figsize=CONVERGENCE_PLOT["figure_size"], layout="constrained"
        )
        ax_beta = plot_convergence(
            convergence, figure_dir, ax=ax, max_time=DMC_TIME_MAX
        )
        ax.yaxis.set_major_locator(MultipleLocator(4))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_formatter(StrMethodFormatter("{x:g}"))
        ax.set_xlim(0, DMC_TIME_MAX + 0.1)
        ax.xaxis.set_major_locator(MultipleLocator(CONVERGENCE_PLOT["x_tick_spacing"]))
        ax.xaxis.label.set_size(CONVERGENCE_PLOT["x_label_size"])
        ax.yaxis.label.set_size(CONVERGENCE_PLOT["y_label_size"])
        ax_beta.yaxis.label.set_size(CONVERGENCE_PLOT["right_y_label_size"])
        ax.tick_params(axis="x", labelsize=CONVERGENCE_PLOT["x_tick_size"])
        ax.tick_params(axis="y", labelsize=CONVERGENCE_PLOT["y_tick_size"])
        ax_beta.tick_params(axis="y", labelsize=CONVERGENCE_PLOT["right_y_tick_size"])
        plt.setp(ax.get_legend().get_texts(), fontsize=CONVERGENCE_PLOT["legend_size"])
        ax.set_title(
            r"DMC reweighted gEDMD relaxation estimates",
            fontsize=CONVERGENCE_PLOT["title_size"],
        )
        save_figure(fig, figure_dir, "dmc_convergence")
    summary(f"DoubleWell ({args.convergence_init} convergence initialization)")


if __name__ == "__main__":
    main()
