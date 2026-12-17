"""Plot COUPLED LemonSlice potentials, learned free energies, and spectra.

Writes the three coupled LemonSlice paper figures: the potential and free
energies, the learned free energy and quantum potential, and the eigenvalue
spectrum from plot_spectrum_model_style.py. Cached data in data/ is reused.
Use --refresh STAGES (landscape, samples, models, profiles, spectrum, a0, or all) to
recompute; the FEM reference is rebuilt only by compute_data.py --fem-only.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ModelSystems.figures import (
    FONT_SIZE,
    SPECTRUM_ANNOTATION_BOX,
    plt,
    save_figure,
)
from CoupledLemonSlice import compute_data as cd
from run_report import summary

DIRECT_COLOR = "tab:blue"
REWEIGHTED_COLOR = "tab:red"
MODEL_LABELS = ("Low-temperature samples", "High-temperature samples")


# Default font sizes in points. Each figure can override these below.
COMMON_FONTS = {
    "title": 23.4,
    "xlabel": 22,
    "ylabel": 22,
    "xtick": 15,
    "ytick": 15,
    "annotation": 24,  # Text inside the rounded parameter boxes.
}

# Legend font sizes in points.
BETA_LEGEND_FONT_SIZE = 30  # Shared beta labels below free energies and densities.

POTENTIAL_FONTS = {
    **COMMON_FONTS,
    "xlabel": 34,
    "ylabel": 34,
    "xtick": 20,
    "ytick": 20,
    "legend": BETA_LEGEND_FONT_SIZE,
    "colorbar_tick": 20,
}

# Axis fonts for the bottom free-energy and density panels only.
POTENTIAL_BOTTOM_ROW_FONTS = {
    **POTENTIAL_FONTS,
    "title": 29,
    "xlabel": 30,
    "ylabel": 30,
    "xtick": 22,
    "ytick": 22,
}

POTENTIAL_LAYOUT = {
    "figure_size": (13, 12.2),
    "row_height_ratios": (1.3, 1, 0.14),  # Potential, angular plots, beta legend.
    "colorbar_gap": 0.035,  # Fractions of the square potential panel's width.
    "colorbar_width": 0.04,
}

# Font sizes in points for the free-energy / coarse-grained quantum-potential figure.
# Edit these values independently of the other figures.
FREE_ENERGY_QUANTUM_POTENTIAL_FONTS = {
    "title": 33,
    "xlabel": 31,
    "ylabel": 31,
    "xtick": 28,
    "ytick": 28,
    "annotation": 35,  # Beta inside the rounded parameter boxes.
    "legend": 30,  # Radial-quadrature reference and both learned models.
}

# Slightly smaller fonts for the right-hand quantum-potential panel only.
COARSE_GRAINED_QUANTUM_POTENTIAL_FONTS = {
    **FREE_ENERGY_QUANTUM_POTENTIAL_FONTS,
    "title": 30,
    "xlabel": 29,
    "ylabel": 29,
    "xtick": 26,
    "ytick": 26,
    "annotation": 32,
}

FREE_ENERGY_QUANTUM_POTENTIAL_LAYOUT = {
    "figure_size": (18, 7.5),
    "legend_row_height_ratio": 0.15,  # Each legend row, relative to the plot row.
}

SPECTRUM_FONTS = {
    **COMMON_FONTS,
    "legend": 17,  # FEM and sampling methods above the figure.
    "quantity_legend": 17,  # Eigenvalues and Timescales inside the top panel.
    "timescale_label": 20,  # Right vertical axis.
    "timescale_tick": 15,
    "error_title": 23.4,  # Bottom panel.
    "error_label": 20,
    "error_tick": 15,
}


def style_axes(axes, fonts):
    """Set title, label, and tick fonts for a group of axes."""
    for ax in axes:
        ax.title.set_size(fonts["title"])
        ax.xaxis.label.set_size(fonts["xlabel"])
        ax.yaxis.label.set_size(fonts["ylabel"])
        ax.tick_params(axis="x", which="both", labelsize=fonts["xtick"])
        ax.tick_params(axis="y", which="both", labelsize=fonts["ytick"])
        ax.xaxis.get_offset_text().set_fontsize(fonts["xtick"])
        ax.yaxis.get_offset_text().set_fontsize(fonts["ytick"])


def plot_potential_free_energy(data, directory):
    """Show the coupled landscape, angular free energies, and densities."""
    fig = plt.figure(figsize=POTENTIAL_LAYOUT["figure_size"], layout="constrained")
    grid = fig.add_gridspec(
        3, 2, height_ratios=POTENTIAL_LAYOUT["row_height_ratios"], wspace=0.06
    )
    axes = [fig.add_subplot(grid[0, :])]
    axes.extend(fig.add_subplot(grid[1, column]) for column in range(2))
    epsilon = json.loads(str(data["metadata"]))["epsilon"]
    levels = np.linspace(0, 20, 24)
    potential = np.minimum(data["potential"], levels[-1])
    contour = axes[0].contourf(
        data["x"], data["y"], potential, levels=levels, cmap="magma", extend="max"
    )
    # Match filled edges to avoid pale seams in the PDF.
    contour.set_edgecolor("face")
    axes[0].contour(
        data["x"],
        data["y"],
        potential,
        levels=np.linspace(2, 18, 8),
        colors="white",
        linewidths=0.4,
        alpha=0.30,
    )
    axes[0].set(
        title="Coupled Lemon Slice Potential",
        xlabel=r"$x_1$",
        ylabel=r"$x_2$",
        aspect="equal",
        anchor="C",
    )
    axes[0].text(
        0.95,
        0.95,
        rf"$\varepsilon={epsilon:g}$",
        transform=axes[0].transAxes,
        ha="right",
        va="top",
        fontsize=POTENTIAL_FONTS["annotation"],
        bbox=SPECTRUM_ANNOTATION_BOX,
    )
    colorbar_ax = axes[0].inset_axes(
        [1 + POTENTIAL_LAYOUT["colorbar_gap"], 0, POTENTIAL_LAYOUT["colorbar_width"], 1]
    )
    colorbar = fig.colorbar(contour, cax=colorbar_ax, ticks=MaxNLocator(nbins=5))
    colorbar.ax.tick_params(labelsize=POTENTIAL_FONTS["colorbar_tick"])
    temperatures = 1 / data["betas"]
    colors = plt.cm.coolwarm(
        Normalize(temperatures.min(), temperatures.max())(temperatures)
    )
    for beta, free_energy, density, color in zip(
        data["betas"], data["shifted_free_energies"], data["densities"], colors
    ):
        axes[1].plot(
            data["phi"], free_energy, color=color, lw=2, label=rf"$\beta={beta:g}$"
        )
        axes[2].plot(
            data["phi"], density, color=color, lw=2, label=rf"$\beta={beta:g}$"
        )
    axes[1].set(
        title="Free Energies",
        xlabel=r"$\varphi$",
        ylabel=r"$F_\beta(\varphi)-\min F_\beta$",
        ylim=(-0.2, 4.0),
    )
    axes[2].set(
        title="Coarse-grained Densities",
        xlabel=r"$\varphi$",
        ylabel=r"$\nu_\beta(\varphi)$",
    )
    axes[1].set_yticks(np.arange(5))
    axes[2].yaxis.set_major_locator(MaxNLocator(nbins=4))
    for ax in axes[1:]:
        ax.set_xlim(data["phi"][[0, -1]])
        ax.grid(alpha=0.25)
    legend_ax = fig.add_subplot(grid[2, :])
    legend_ax.set_axis_off()
    legend_ax.legend(
        *axes[1].get_legend_handles_labels(),
        loc="center",
        ncol=3,
        fontsize=POTENTIAL_FONTS["legend"],
        frameon=False,
    )
    style_axes(axes, POTENTIAL_FONTS)
    style_axes(axes[1:], POTENTIAL_BOTTOM_ROW_FONTS)
    save_figure(fig, directory, "potential_free_energy")


def plot_free_energy_quantum_potential(data, directory):
    """Compare learned and quadrature profiles at the target temperature."""
    fig = plt.figure(
        figsize=FREE_ENERGY_QUANTUM_POTENTIAL_LAYOUT["figure_size"],
        layout="constrained",
    )
    legend_row_height = FREE_ENERGY_QUANTUM_POTENTIAL_LAYOUT["legend_row_height_ratio"]
    grid = fig.add_gridspec(
        3, 2, height_ratios=(1, legend_row_height, legend_row_height)
    )
    axes = [fig.add_subplot(grid[0, column]) for column in range(2)]
    mask = data["mask"]
    phi = data["phi"][mask]
    phi_limit = float(json.loads(str(data["metadata"]))["phi_limit"])
    for ax, reference_key, learned_key, title, ylabel in (
        (
            axes[0],
            "reference_free_energy",
            "learned_free_energies",
            "Free energy",
            r"$F_\beta(\varphi)-\min F_\beta$",
        ),
        (
            axes[1],
            "reference_quantum_potential",
            "learned_quantum_potentials",
            "Coarse-grained quantum potential",
            r"$V_{\mathrm{cg}}(\varphi)-\min V_{\mathrm{cg}}$",
        ),
    ):
        ax.plot(
            phi,
            data[reference_key][mask],
            "k--",
            lw=3.2,
            label="Radial-quadrature reference",
            zorder=2,
        )
        for values, label, color in zip(
            data[learned_key], MODEL_LABELS, (DIRECT_COLOR, REWEIGHTED_COLOR)
        ):
            ax.plot(phi, values[mask], color=color, lw=2.1, label=label)
        values = np.concatenate(
            [data[reference_key][mask], data[learned_key][:, mask].ravel()]
        )
        low, high = values.min(), values.max()
        padding = 0.10 * max(high - low, 1e-8)
        ax.set(
            title=title,
            xlabel=r"$\varphi$",
            ylabel=ylabel,
            xlim=(-phi_limit, phi_limit),
            ylim=(low - padding, high + padding),
        )
        ax.grid(alpha=0.25)
        ax.text(
            0.96,
            0.95,
            rf"$\beta={float(data['beta']):g}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=(
                FREE_ENERGY_QUANTUM_POTENTIAL_FONTS["annotation"]
                if ax is axes[0]
                else COARSE_GRAINED_QUANTUM_POTENTIAL_FONTS["annotation"]
            ),
            bbox=SPECTRUM_ANNOTATION_BOX,
        )
    handles, labels = axes[0].get_legend_handles_labels()
    legend_ax = fig.add_subplot(grid[1, :])
    legend_ax.set_axis_off()
    legend_ax.legend(
        handles[1:],
        labels[1:],
        loc="center",
        ncol=2,
        fontsize=FREE_ENERGY_QUANTUM_POTENTIAL_FONTS["legend"],
        frameon=False,
    )
    reference_legend_ax = fig.add_subplot(grid[2, :])
    reference_legend_ax.set_axis_off()
    reference_legend_ax.legend(
        handles[:1],
        labels[:1],
        loc="center",
        fontsize=FREE_ENERGY_QUANTUM_POTENTIAL_FONTS["legend"],
        frameon=False,
    )
    style_axes(axes, FREE_ENERGY_QUANTUM_POTENTIAL_FONTS)
    style_axes(axes[1:], COARSE_GRAINED_QUANTUM_POTENTIAL_FONTS)
    save_figure(fig, directory, "free_energy_quantum_potential")


def plot_eigenvalues_timescales(data, directory):
    """Compare relaxation spectra and timescale errors relative to 2D FEM."""
    n_modes = min(
        6,
        len(data["fem_rates"]),
        data["learned_rates"].shape[1],
        len(data["constant_diffusion_rates"]),
    )
    modes = np.arange(1, n_modes)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 10),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": (1.35, 1)},
    )
    ax_times = axes[0].twinx()
    spectra = (
        (data["fem_rates"], "2D FEM reference", "black", "s"),
        (data["learned_rates"][0], MODEL_LABELS[0], DIRECT_COLOR, "o"),
        (data["learned_rates"][1], MODEL_LABELS[1], REWEIGHTED_COLOR, "^"),
        (
            data["constant_diffusion_rates"],
            "high-temperature + constant diffusion",
            "0.65",
            "D",
        ),
    )
    reference_rates = np.asarray(data["fem_rates"][1:n_modes])
    errors = []
    for index, (rates, label, color, marker) in enumerate(spectra):
        rates = np.array(rates[1:n_modes], copy=True)
        rates[np.abs(rates) < 1e-10] = 0.0
        axes[0].plot(
            modes, rates, marker=marker, color=color, lw=2, ms=5.5, label=label
        )
        positive = (modes > 0) & np.isfinite(rates) & (rates > 1e-12)
        ax_times.plot(
            modes[positive],
            1 / rates[positive],
            "--",
            marker=marker,
            markerfacecolor="white",
            color=color,
            lw=1.6,
            ms=5.5,
            alpha=0.85,
        )
        if index > 0:
            valid = positive & np.isfinite(reference_rates) & (reference_rates > 1e-12)
            relative_error = 100 * (reference_rates[valid] / rates[valid] - 1)
            errors.extend(relative_error)
            axes[1].plot(
                modes[valid], relative_error, marker=marker, color=color, lw=2, ms=6
            )
    axes[0].set(
        title="Eigenvalues and Relaxation Timescales",
        ylabel=r"eigenvalue $\lambda_j$",
    )
    axes[0].set_yscale("symlog", linthresh=1e-5)
    ax_times.set(ylabel=r"timescale $1/\lambda_j$", yscale="log")
    limit = max(10.0, 1.12 * max(np.abs(errors), default=0.0))
    axes[1].axhline(0, color="black", lw=1, alpha=0.65)
    axes[1].set(
        title="Timescale Error Relative to 2D FEM",
        xlabel=r"mode index $j$",
        ylabel="Relative timescale error (%)",
        ylim=(-limit, limit),
        xticks=modes,
    )
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        fontsize=SPECTRUM_FONTS["legend"],
        frameon=False,
    )
    axes[0].legend(
        handles=(
            Line2D([], [], color="0.2", marker="s", label="Eigenvalues"),
            Line2D(
                [],
                [],
                color="0.2",
                marker="s",
                markerfacecolor="white",
                linestyle="--",
                label="Timescales",
            ),
        ),
        fontsize=SPECTRUM_FONTS["quantity_legend"],
        frameon=False,
        loc="center right",
    )
    axes[0].text(
        0.03,
        0.05,
        rf"$\beta={float(data['beta']):g}$, $\tau_{{\mathrm{{DMC}}}}={float(data['tau']):g}$",
        transform=axes[0].transAxes,
        va="bottom",
        fontsize=SPECTRUM_FONTS["annotation"],
        bbox=SPECTRUM_ANNOTATION_BOX,
    )
    style_axes([*axes, ax_times], SPECTRUM_FONTS)
    ax_times.yaxis.label.set_size(SPECTRUM_FONTS["timescale_label"])
    ax_times.tick_params(
        axis="y", which="both", labelsize=SPECTRUM_FONTS["timescale_tick"]
    )
    ax_times.yaxis.get_offset_text().set_fontsize(SPECTRUM_FONTS["timescale_tick"])
    axes[1].title.set_size(SPECTRUM_FONTS["error_title"])
    axes[1].yaxis.label.set_size(SPECTRUM_FONTS["error_label"])
    axes[1].tick_params(axis="y", which="both", labelsize=SPECTRUM_FONTS["error_tick"])
    axes[1].yaxis.get_offset_text().set_fontsize(SPECTRUM_FONTS["error_tick"])
    save_figure(fig, directory, "eigenvalues_timescales_with_errors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cd.add_coupled_refresh_arguments(parser, extra_stages=("a0",))
    args = parser.parse_args()
    cd.apply_coupled_refresh(parser, args, extra_stages=("a0",))
    directory = Path(__file__).resolve().parent
    data_dir, figure_dir = directory / "data", directory / "figures"
    inputs = (
        "potential_free_energy.npz",
        "free_energy_quantum_potential.npz",
    )
    cd.prepare_data(data_dir)
    with plt.rc_context({"font.size": FONT_SIZE}):
        for name, plot in zip(
            inputs,
            (plot_potential_free_energy, plot_free_energy_quantum_potential),
        ):
            with np.load(data_dir / name, allow_pickle=False) as saved:
                plot(dict(saved), figure_dir)

    # The eigenvalue spectrum, with the a_0 constant-diffusion control.
    from CoupledLemonSlice import plot_spectrum_model_style

    with plt.rc_context({"font.size": FONT_SIZE}):
        plot_spectrum_model_style.plot_eigenvalues_only(
            plot_spectrum_model_style.load_spectrum(data_dir), figure_dir
        )
    summary("CoupledLemonSlice")


if __name__ == "__main__":
    main()
