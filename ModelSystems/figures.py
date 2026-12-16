"""Plot model-system potentials, spectra, and DMC convergence."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_report import figure_saved

DPI = 300
FONT_SIZE = 12

# Spectrum plot font sizes in points.
SPECTRUM_FONTS = {
    "title": 23.4,
    "label": 20,
    "tick": 15,
    "legend": 17,
    "annotation": 24,  # Parameter text: beta, DMC time, or K.
}

SPECTRUM_LEGEND = {
    "text_alpha": 0.75,
    "eigenvalues_y": 0.80,  # Legend centers as fractions of the plot height.
    "timescales_y": 0.32,
}

# Convergence plots: one colour per beta, red (hot, small beta) through purple
# to blue (cold, large beta); FEM reference lines are grey for every beta.
BETA_CMAP = LinearSegmentedColormap.from_list("hot_to_cold", ["#c62828", "#8e2a8a", "#1f5fbf"])
FEM_REFERENCE_LINE = dict(color="0.6", ls="--", lw=1.6)

SPECTRUM_ANNOTATION_BOX = {
    "boxstyle": "round,pad=0.3",
    "facecolor": "white",
    "edgecolor": "0.85",
    "linewidth": 0.8,
    "alpha": 0.85,
}


def save_figure(figure, directory, name):
    """Write a paper figure as PDF."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.pdf"
    figure.savefig(path, dpi=DPI, bbox_inches="tight")
    figure_saved(path)
    plt.close(figure)


def style_potential_axes(axes):
    """Use the spectrum font sizes for potential panels."""
    for ax in axes:
        ax.title.set_size(SPECTRUM_FONTS["title"])
        ax.xaxis.label.set_size(SPECTRUM_FONTS["label"])
        ax.yaxis.label.set_size(SPECTRUM_FONTS["label"])
        ax.tick_params(axis="both", which="both", labelsize=SPECTRUM_FONTS["tick"])


def plot_spectrum(data, directory, *, legend_positions=None):
    """Compare FEM and DMC-gEDMD rates and their reciprocal timescales."""
    legend_style = {**SPECTRUM_LEGEND, **(legend_positions or {})}
    # Omit the stationary mode j=0; the first relaxing mode keeps index j=1.
    modes = np.arange(1, len(data["fem_rates"]))
    fig, ax = plt.subplots(figsize=(10.8, 6.0), layout="constrained")
    ax_time = ax.twinx()
    ax.set_yscale("symlog", linthresh=1e-5)
    ax_time.set_yscale("log")
    for key, label, rate_color, time_color, style in (
        ("fem_rates", "FEM", "tab:gray", "tab:gray", "s--"),
        ("dmc_rates", "DMC+gEDMD", "tab:green", "tab:blue", "o-"),
    ):
        rates = data[key][1:]
        ax.plot(modes, rates, style, color=rate_color, lw=2, label=label)
        positive = rates > 1e-12
        ax_time.plot(
            modes[positive],
            1 / rates[positive],
            style,
            color=time_color,
            lw=1.8,
            label=label,
        )
    if "dmc_rate_std" in data:
        std = data["dmc_rate_std"][1:]
        valid = np.isfinite(std) & (std >= 0)
        ax.errorbar(
            modes[valid],
            data["dmc_rates"][1:][valid],
            yerr=std[valid],
            fmt="none",
            color="tab:green",
            capsize=3,
            alpha=0.65,
        )
    ax.set(
        title="Eigenvalues and timescales",
        xlabel=r"Mode index $j$",
        ylabel=r"Generator eigenvalue $\lambda_j$",
        xticks=modes,
    )
    ax_time.set_ylabel(r"Relaxation time $1/\lambda_j$")
    ax.title.set_size(SPECTRUM_FONTS["title"])
    ax.xaxis.label.set_size(SPECTRUM_FONTS["label"])
    ax.yaxis.label.set_size(SPECTRUM_FONTS["label"])
    ax_time.yaxis.label.set_size(SPECTRUM_FONTS["label"])
    ax.tick_params(axis="both", which="both", labelsize=SPECTRUM_FONTS["tick"])
    ax_time.tick_params(axis="y", which="both", labelsize=SPECTRUM_FONTS["tick"])
    ax.grid(True, alpha=0.25)
    eigenvalue_legend = ax.legend(
        title="Eigenvalues",
        loc="center right",
        bbox_to_anchor=(0.99, legend_style["eigenvalues_y"]),
        frameon=False,
        fontsize=SPECTRUM_FONTS["legend"],
        title_fontsize=SPECTRUM_FONTS["legend"],
    )
    timescale_legend = ax_time.legend(
        title="Timescales",
        loc="center right",
        bbox_to_anchor=(0.99, legend_style["timescales_y"]),
        frameon=False,
        fontsize=SPECTRUM_FONTS["legend"],
        title_fontsize=SPECTRUM_FONTS["legend"],
    )
    for legend in (eigenvalue_legend, timescale_legend):
        plt.setp(
            [legend.get_title(), *legend.get_texts()],
            alpha=legend_style["text_alpha"],
        )
    ax.text(
        0.03,
        0.05,
        str(data["annotation"]),
        transform=ax.transAxes,
        va="bottom",
        fontsize=SPECTRUM_FONTS["annotation"],
        bbox=SPECTRUM_ANNOTATION_BOX,
    )
    save_figure(fig, directory, "eigenvalues_timescales")


def plot_convergence(data, directory, *, ax=None, max_time=None):
    """Plot repetition statistics and FEM references; return the second y-axis."""
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(10.8, 6.0), layout="constrained")
    tau = data["tau_values"]
    visible = np.ones(tau.shape, dtype=bool) if max_time is None else tau <= max_time
    tau = tau[visible]
    colors = BETA_CMAP(np.linspace(0.0, 1.0, len(data["betas"])))
    references = data["fem_relaxation_times"]
    for beta, times, reference, color in zip(
        data["betas"], data["relaxation_time_samples"], references, colors
    ):
        times = times[visible]
        counts = np.sum(np.isfinite(times), axis=1)
        means = np.array(
            [np.mean(t[np.isfinite(t)]) if n else np.nan for t, n in zip(times, counts)]
        )
        stds = np.array(
            [
                np.std(t[np.isfinite(t)], ddof=1) if n > 1 else np.nan
                for t, n in zip(times, counts)
            ]
        )
        if not np.any(counts):
            raise ValueError(
                f"No accepted DMC estimates for beta={beta:g}; inspect the saved failures."
            )
        valid = np.isfinite(means) & (means > 0)
        ax.plot(tau[valid], means[valid], "o-", color=color, lw=2, ms=5)
        # Show error bars only when the standard deviation is at most 5 times the mean.
        errors = valid & np.isfinite(stds) & (stds / means <= 5.0)
        ax.errorbar(
            tau[errors],
            means[errors],
            yerr=stds[errors],
            fmt="none",
            color=color,
            capsize=3.5,
        )
        omitted = valid & ~errors
        ax.scatter(tau[omitted], means[omitted], marker="x", s=55, color=color)
        if np.any(omitted):
            print(
                f"beta={beta:g}: marked {np.sum(omitted)} points with unavailable or >500% uncertainty"
            )
        ax.axhline(reference, zorder=0, **FEM_REFERENCE_LINE)
    ax.set(
        title="DMC reweighted gEDMD relaxation estimates",
        yscale="linear",
        xlabel=r"DMC simulation time $\tau_{\mathrm{DMC}}$",
        ylabel=r"Relaxation time $\;1/\lambda_1$",
    )
    # Pad below by 10% and above by 5%, in the current axis scale.
    ax.margins(y=0)
    scale = ax.yaxis.get_transform()
    low, high = scale.transform(ax.get_ylim())
    span = high - low
    ax.set_ylim(scale.inverted().transform([low - 0.10 * span, high + 0.05 * span]))
    ax.grid(True, which="major", alpha=0.25)
    ax_beta = ax.twinx()
    ax_beta.set(
        yscale="linear",
        ylim=ax.get_ylim(),
        yticks=references,
        yticklabels=[f"{beta:g}" for beta in data["betas"]],
        ylabel=r"$\beta$ for FEM reference lines",
    )
    ax_beta.minorticks_off()
    ax_beta.tick_params(axis="y", length=0)
    for label, color in zip(ax_beta.get_yticklabels(), colors):
        label.set_color(color)
    ax.legend(
        handles=[
            Line2D([0], [0], color="0.15", marker="o", lw=2, label="DMC+gEDMD"),
            Line2D([0], [0], label="FEM reference", **FEM_REFERENCE_LINE),
        ],
        frameon=False,
        fontsize=9,
    )
    if standalone:
        save_figure(fig, directory, "dmc_convergence")
    return ax_beta
