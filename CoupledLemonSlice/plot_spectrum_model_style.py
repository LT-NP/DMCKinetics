"""Plot the coupled LemonSlice spectrum in the double-well/LemonSlice style.

Single-panel version of the spectrum figure: eigenvalues on the left axis,
timescales on the right. Colors mark the method, markers the quantity, and the
dashed line the constant-diffusion control. Reads data/spectrum.npz and, for
the a_0 control, data/spectrum_a0.npz (see constant_diffusion_a0.py). Writes
figures/eigenvalues_timescales_model_system_style.pdf. Cached data is reused;
use --refresh STAGES to recompute. plot_figures.py writes only the
eigenvalue-only version. This script also writes a two-row version, *_v2.pdf, and an eigenvalue-only
version, *_v3.pdf.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ModelSystems.figures import FONT_SIZE, plt, save_figure
from CoupledLemonSlice import compute_data as cd
from run_report import summary

# "a0" uses the mean local diffusion a_0; "unit" uses a = 1.
CONSTANT_DIFFUSION = "a0"

FEM_COLOR = "black"
LOW_TEMPERATURE_COLOR = "tab:blue"
HIGH_TEMPERATURE_COLOR = "tab:red"
EIGENVALUE_MARKER = "o"
TIMESCALE_MARKER = "^"
LINE_WIDTH = 2
EIGENVALUE_MARKER_SIZE = 8
TIMESCALE_MARKER_SIZE = 9
# Thin black outline around every marker.
MARKER_EDGE = {"markeredgecolor": "black", "markeredgewidth": 0.8}
STATE_DEPENDENT_LINE_WIDTH = 3.2  # High-temperature, state-dependent diffusion.

# Spectrum plot font sizes in points.
SPECTRUM_FONTS = {
    "title": 23.4,
    "label": 20,
    "tick": 15,
    "legend": 17,  # Method legend below the figure.
    "quantity_legend": 17,  # Eigenvalues and Timescales inside the plot.
    "annotation": 24,  # Parameter text: beta and DMC time.
}

# Centers of the Eigenvalues and Timescales keys, as fractions of the plot
# height, placed next to the eigenvalue and timescale curves at modes 4-5.
QUANTITY_LEGEND = {
    "x": 0.99,
    "eigenvalues_y": 0.76,
    "timescales_y": 0.26,
}

# Center of the beta / DMC-time box, between the two quantity keys.
ANNOTATION_POSITION = {"x": 0.99, "y": 0.51}

SPECTRUM_ANNOTATION_BOX = {
    "boxstyle": "round,pad=0.3",
    "facecolor": "white",
    "edgecolor": "0.85",
    "linewidth": 0.8,
    "alpha": 0.85,
}


def plot_spectrum(data, directory):
    """Compare FEM, DMC-gEDMD, and constant-diffusion rates and timescales."""
    # Omit the stationary mode j=0; the first relaxing mode keeps index j=1.
    modes = np.arange(1, len(data["fem_rates"]))
    fig, ax = plt.subplots(figsize=(10.8, 6.8), layout="constrained")
    ax_time = ax.twinx()
    ax.set_yscale("symlog", linthresh=1e-5)
    ax_time.set_yscale("log")
    methods = (
        ("fem_rates", "2D FEM reference", FEM_COLOR, "-", LINE_WIDTH),
        ("low_rates", "Low-temperature samples", LOW_TEMPERATURE_COLOR, "-", LINE_WIDTH),
        (
            "high_rates", "High-temperature, state-dependent diffusion",
            HIGH_TEMPERATURE_COLOR, "-", STATE_DEPENDENT_LINE_WIDTH,
        ),
        (
            "constant_rates", "High-temperature, constant diffusion",
            HIGH_TEMPERATURE_COLOR, "--", LINE_WIDTH,
        ),
    )
    for key, _, color, linestyle, width in methods:
        rates = data[key][1:]
        ax.plot(
            modes, rates, linestyle=linestyle, marker=EIGENVALUE_MARKER,
            color=color, lw=width, ms=EIGENVALUE_MARKER_SIZE, **MARKER_EDGE,
        )
        positive = rates > 1e-12
        ax_time.plot(
            modes[positive], 1 / rates[positive], linestyle=linestyle,
            marker=TIMESCALE_MARKER, color=color, lw=width,
            ms=TIMESCALE_MARKER_SIZE, **MARKER_EDGE,
        )
    ax.set(
        title="Eigenvalues and timescales",
        xlabel=r"mode index $j$",
        ylabel=r"generator eigenvalue $\lambda_j$",
        xticks=modes,
    )
    ax_time.set_ylabel(r"relaxation time $1/\lambda_j$")
    ax.title.set_size(SPECTRUM_FONTS["title"])
    ax.xaxis.label.set_size(SPECTRUM_FONTS["label"])
    ax.yaxis.label.set_size(SPECTRUM_FONTS["label"])
    ax_time.yaxis.label.set_size(SPECTRUM_FONTS["label"])
    ax.tick_params(axis="both", which="both", labelsize=SPECTRUM_FONTS["tick"])
    ax_time.tick_params(axis="y", which="both", labelsize=SPECTRUM_FONTS["tick"])
    ax.grid(True, alpha=0.25)
    # Filled column-wise: FEM and low temperature on the left, the two
    # high-temperature diffusion models on the right.
    fig.legend(
        [
            Line2D([], [], color=color, linestyle=linestyle, lw=width)
            for _, _, color, linestyle, width in methods
        ],
        [label for _, label, *_ in methods],
        loc="outside lower center",
        ncol=2,
        fontsize=SPECTRUM_FONTS["legend"],
        frameon=False,
    )
    for axis, marker, size, label, y in (
        (
            ax, EIGENVALUE_MARKER, EIGENVALUE_MARKER_SIZE, "Eigenvalues",
            QUANTITY_LEGEND["eigenvalues_y"],
        ),
        (
            ax_time, TIMESCALE_MARKER, TIMESCALE_MARKER_SIZE, "Timescales",
            QUANTITY_LEGEND["timescales_y"],
        ),
    ):
        axis.legend(
            handles=(
                Line2D(
                    [], [], color="0.2", marker=marker, ms=size, label=label,
                    **MARKER_EDGE,
                ),
            ),
            fontsize=SPECTRUM_FONTS["quantity_legend"],
            frameon=False,
            loc="center right",
            bbox_to_anchor=(QUANTITY_LEGEND["x"], y),
        )
    ax.text(
        ANNOTATION_POSITION["x"],
        ANNOTATION_POSITION["y"],
        str(data["annotation"]),
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=SPECTRUM_FONTS["annotation"],
        bbox=SPECTRUM_ANNOTATION_BOX,
    )
    save_figure(fig, directory, "eigenvalues_timescales_model_system_style")


# Two-row version (v2): FEM in gray, low temperature in blue, high temperature in
# red (dashed, open markers: constant diffusion).
TWO_ROW_FIGURE_SIZE = (10.8, 9.6)
TWO_ROW_METHODS = (
    ("fem_rates", "FEM reference", "0.65", dict(ls="-", lw=3.8, marker="s", ms=9.5)),
    ("low_rates", "Low temperature", LOW_TEMPERATURE_COLOR, dict(ls="-", lw=2.2, marker="o", ms=8)),
    ("high_rates", "High temperature", HIGH_TEMPERATURE_COLOR, dict(ls="-", lw=2.2, marker="o", ms=8)),
    (
        "constant_rates", r"High temperature, constant $a_0$", HIGH_TEMPERATURE_COLOR,
        dict(ls="--", lw=2.2, marker="o", ms=8, mfc="white", mew=2),
    ),
)


def plot_spectrum_two_rows(data, directory):
    """Same data as plot_spectrum, with eigenvalues above and timescales below."""
    modes = np.arange(1, len(data["fem_rates"]))
    fig, axes = plt.subplots(2, 1, figsize=TWO_ROW_FIGURE_SIZE, sharex=True, layout="constrained")
    for key, label, color, style in TWO_ROW_METHODS:
        rates = data[key][1:]
        for ax, values in zip(axes, (rates, 1 / rates)):
            ax.plot(modes, values, color=color, label=label, **style)
    axes[0].set(title="Eigenvalues", ylabel=r"Generator eigenvalue $\lambda_j$", yscale="log")
    axes[1].set(
        title="Timescales", ylabel=r"Relaxation time $1/\lambda_j$", yscale="log",
        xlabel=r"Mode index $j$", xticks=modes,
    )
    for ax in axes:
        ax.title.set_size(SPECTRUM_FONTS["title"])
        ax.xaxis.label.set_size(SPECTRUM_FONTS["label"])
        ax.yaxis.label.set_size(SPECTRUM_FONTS["label"])
        ax.tick_params(axis="both", which="both", labelsize=SPECTRUM_FONTS["tick"])
        ax.grid(True, alpha=0.25)
    axes[0].legend(loc="upper left", fontsize=SPECTRUM_FONTS["legend"], frameon=False)
    axes[1].text(
        0.03, 0.07, str(data["annotation"]), transform=axes[1].transAxes, va="bottom",
        fontsize=SPECTRUM_FONTS["annotation"], bbox=SPECTRUM_ANNOTATION_BOX,
    )
    save_figure(fig, directory, "eigenvalues_timescales_model_system_style_v2")


def plot_eigenvalues_only(data, directory):
    """Single panel with the eigenvalues only (v3), in the two-row version's style."""
    modes = np.arange(1, len(data["fem_rates"]))
    fig, ax = plt.subplots(figsize=(10.8, 6.8), layout="constrained")
    # Legend labels of the first version.
    labels = (
        "2D FEM reference", "Low-temperature samples",
        "High-temperature, state-dependent diffusion", "High-temperature, constant diffusion",
    )
    for (key, _, color, style), label in zip(TWO_ROW_METHODS, labels):
        ax.plot(modes, data[key][1:], color=color, label=label, **style)
    ax.set(
        title="Eigenvalues", xlabel=r"Mode index $j$",
        ylabel=r"Generator eigenvalue $\lambda_j$", yscale="log", xticks=modes,
    )
    ax.title.set_size(SPECTRUM_FONTS["title"])
    ax.xaxis.label.set_size(SPECTRUM_FONTS["label"])
    ax.yaxis.label.set_size(SPECTRUM_FONTS["label"])
    ax.tick_params(axis="both", which="both", labelsize=SPECTRUM_FONTS["tick"])
    ax.grid(True, alpha=0.25)
    fig.legend(
        loc="outside lower center", ncol=2, fontsize=SPECTRUM_FONTS["legend"], frameon=False
    )
    ax.text(
        0.97, 0.07, str(data["annotation"]), transform=ax.transAxes, ha="right", va="bottom",
        fontsize=SPECTRUM_FONTS["annotation"], bbox=SPECTRUM_ANNOTATION_BOX,
    )
    save_figure(fig, directory, "eigenvalues_timescales_model_system_style_v3")


def load_spectrum(data_dir):
    """Collect FEM, both DMC-gEDMD models, and constant-diffusion rates."""
    with np.load(data_dir / "spectrum.npz", allow_pickle=False) as saved:
        spectrum = dict(saved)
    if CONSTANT_DIFFUSION == "a0":
        from CoupledLemonSlice.constant_diffusion_a0 import prepare_spectrum

        control = prepare_spectrum(data_dir)
        constant_rates = control["constant_diffusion_rates"]
    else:
        constant_rates = spectrum["constant_diffusion_rates"]
    low_rates, high_rates = spectrum["learned_rates"]
    n_modes = min(len(high_rates), len(constant_rates))
    return {
        "fem_rates": spectrum["fem_rates"][:n_modes],
        "low_rates": low_rates[:n_modes],
        "high_rates": high_rates[:n_modes],
        "constant_rates": constant_rates[:n_modes],
        "annotation": (
            rf"$\beta={float(spectrum['beta']):g}$, "
            rf"$\tau_{{\mathrm{{DMC}}}}={float(spectrum['tau']):g}$"
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cd.add_coupled_refresh_arguments(parser, extra_stages=("a0",))
    args = parser.parse_args()
    cd.apply_coupled_refresh(parser, args, extra_stages=("a0",))
    directory = Path(__file__).resolve().parent
    cd.prepare_data(directory / "data")
    with plt.rc_context({"font.size": FONT_SIZE}):
        spectrum = load_spectrum(directory / "data")
        plot_spectrum(spectrum, directory / "figures")
        plot_spectrum_two_rows(spectrum, directory / "figures")
        plot_eigenvalues_only(spectrum, directory / "figures")
    summary("CoupledLemonSlice (model-system style)")


if __name__ == "__main__":
    main()
