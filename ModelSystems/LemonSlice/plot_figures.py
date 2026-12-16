"""Plot LemonSlice spectra and DMC convergence from saved data.

Cached data in data/ is reused. Use --refresh STAGES (potentials, fem,
spectrum, convergence, or all) to recompute; FEM needs the FEM environment.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import StrMethodFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from figures import FONT_SIZE, plot_convergence, plot_spectrum, plt, save_figure
from potential_plots import prepare_potentials
from run_report import add_refresh_arguments, apply_refresh, summary

REFRESH_STAGES = ("potentials", "fem", "spectrum", "convergence")

# Convergence plot font sizes.
CONVERGENCE_FONTS = {
    "title": 22.4,
    "label": 18,
    "tick": 15,
    "legend": 17,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_refresh_arguments(parser, REFRESH_STAGES)
    args = parser.parse_args()
    apply_refresh(parser, args, REFRESH_STAGES)
    directory = Path(__file__).resolve().parent
    data_dir = directory / "data"
    figure_dir = directory / "figures"

    # Refresh the potential grids for the combined figure in ModelSystems/figures/.
    prepare_potentials()

    from compute_data import prepare_data

    prepare_data(data_dir)

    with plt.rc_context({"font.size": FONT_SIZE}):
        with np.load(data_dir / "spectrum.npz", allow_pickle=False) as saved:
            plot_spectrum(dict(saved), figure_dir)

    with plt.rc_context({"font.size": FONT_SIZE}):
        fig, ax = plt.subplots(figsize=(10.8, 6.0), layout="constrained")
        with np.load(data_dir / "dmc_convergence.npz", allow_pickle=False) as saved:
            ax_beta = plot_convergence(dict(saved), figure_dir, ax=ax)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_formatter(StrMethodFormatter("{x:g}"))
        ax.title.set_size(CONVERGENCE_FONTS["title"])
        ax.xaxis.label.set_size(CONVERGENCE_FONTS["label"])
        ax.yaxis.label.set_size(CONVERGENCE_FONTS["label"])
        ax_beta.yaxis.label.set_size(CONVERGENCE_FONTS["label"])
        ax.tick_params(axis="both", labelsize=CONVERGENCE_FONTS["tick"])
        ax_beta.tick_params(axis="y", labelsize=CONVERGENCE_FONTS["tick"])
        plt.setp(ax.get_legend().get_texts(), fontsize=CONVERGENCE_FONTS["legend"])
        save_figure(fig, figure_dir, "dmc_convergence_lemonslice")
    summary("LemonSlice")


if __name__ == "__main__":
    main()
