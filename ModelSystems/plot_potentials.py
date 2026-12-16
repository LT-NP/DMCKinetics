"""Prepare both systems before assembling the two-row paper potential figure."""

import argparse
from pathlib import Path

from DoubleWell.potential_plots import prepare_potentials as prepare_double_well
from DoubleWell.potential_plots import plot_potentials as plot_double_well
from LemonSlice.potential_plots import prepare_potentials as prepare_lemon_slice
from LemonSlice.potential_plots import plot_potentials as plot_lemon_slice
from figures import FONT_SIZE, plt, save_figure
from run_report import add_refresh_arguments, apply_refresh, summary

REFRESH_STAGES = ("potentials",)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_refresh_arguments(parser, REFRESH_STAGES)
    args = parser.parse_args()
    apply_refresh(parser, args, REFRESH_STAGES)

    # Resolve both sets of numerical inputs before creating any axes.
    double_well = prepare_double_well()
    lemon_slice = prepare_lemon_slice()
    with plt.rc_context({"font.size": FONT_SIZE}):
        fig = plt.figure(figsize=(18, 11.1), layout="constrained")
        rows = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.09])
        top = rows[0].subgridspec(1, 2)
        bottom = rows[1].subgridspec(1, 3)
        double_well_axes = [fig.add_subplot(top[0, i]) for i in range(2)]
        lemon_slice_axes = [fig.add_subplot(bottom[0, i]) for i in range(3)]
        plot_double_well(double_well, double_well_axes)
        colorbars = plot_lemon_slice(lemon_slice, lemon_slice_axes, fig, colorbar_shrink=0.72)

        for ax in double_well_axes:
            ax.title.set_fontsize(38)
        for ax in lemon_slice_axes:
            ax.set_title(ax.get_title().split(" $", 1)[0], fontsize=32)
            ax.set(xlabel=r"$x_1$", ylabel=r"$x_2$")

        for ax in (*double_well_axes, *lemon_slice_axes):
            ax.xaxis.label.set_fontsize(32)
            ax.yaxis.label.set_fontsize(32)
            ax.tick_params(labelsize=22)
        for colorbar in colorbars:
            # Leave room to the left of the digits for the minus sign.
            pad = 50 if colorbar.vmin < 0 else 32
            colorbar.ax.tick_params(axis="y", labelsize=22, pad=pad)
            plt.setp(colorbar.ax.get_yticklabels(), ha="right")
        plt.setp(double_well_axes[1].get_legend().get_texts(), fontsize=28)
        for ax in lemon_slice_axes[1:]:
            plt.setp(ax.texts, fontsize=28)

        save_figure(fig, Path(__file__).resolve().parent / "figures", "classical_quantum_potentials_v2")
    summary("ModelSystems potentials")


if __name__ == "__main__":
    main()
