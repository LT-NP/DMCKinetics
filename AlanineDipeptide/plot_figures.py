"""Figures of the alanine-dipeptide model built from the 500 ns MD.

Reads saved results, running the pipeline only if missing or requested, and writes the three
paper figures to figures/:

- free_energy_diffusion_v4.pdf: histogram vs network free energy, binned tensor;
- QuantumPotentials.pdf: quantum potentials, bins without MD samples left white;
- eigenvalues_timescales_combined.pdf: spectrum of the long plain-DMC run
  (``long_dmc.py``, data/long_dmc), if present.

With ``--tensor unconstrained`` the figures go to figures/unconstrained/.
"""

import argparse
import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from AlanineDipeptide.compute_data import DATA, TENSORS, prepare

FIGURES = Path(__file__).resolve().parent / "figures"
LONG_DMC = DATA / "long_dmc"

# Eigenvalue and timescale figure.
SPECTRUM_FIGURE_SIZE = (12.8, 4.7)
SPECTRUM_LEGEND_SIZE = 8
TENSOR_LABEL = "state-dependent diffusion"
CONSTANT_LABEL = "constant diffusion"

# Combined spectrum figure, matching the DoubleWell and LemonSlice style.
COMBINED_SPECTRUM_FIGURE_SIZE = (10.8, 6.0)
COMBINED_SPECTRUM_TITLE_SIZE = 23.4
COMBINED_SPECTRUM_AXIS_LABEL_SIZE = 20
COMBINED_SPECTRUM_TICK_LABEL_SIZE = 15
COMBINED_SPECTRUM_LEGEND_SIZE = 17
COMBINED_SPECTRUM_EIGENVALUE_LEGEND_Y = 0.72
COMBINED_SPECTRUM_TIMESCALE_LEGEND_Y = 0.28
# Error bars: +- one standard error over the independent DMC populations.
ERRORBAR_STYLE = dict(capsize=4, elinewidth=1.4, capthick=1.4)

# Quantum-potential figure. Change FONT_SIZE to scale all text.
FONT_SIZE = 30
TITLE_SIZE = FONT_SIZE + 2
LABEL_SIZE = FONT_SIZE
TICK_SIZE = FONT_SIZE - 4
COLORBAR_TICK_STEP = 1000  # Rounded ticks in the raw potential units.
COLORBAR_PAD = 0.03  # Gap between the panels and the colorbar below them.
COLORBAR_SHRINK = 0.8  # Colorbar length as a fraction of the panel row.
COLORBAR_ASPECT = 30  # Colorbar length over thickness.
POTENTIAL_FIGURE_SIZE = (12.8, 8.2)
PANEL_GAP = 0.04  # Fractional spacing between the two panels.
POTENTIAL_PAD_INCHES = 0.05  # White margin kept around the cropped figure.
QUANTUM_LEVELS = 64  # Filled colour levels (smooth shading, no visible bands).
QUANTUM_LINE_STYLE = dict(colors="white", linewidths=0.35, alpha=0.35)  # Lines at the colorbar ticks only.

# Free-energy and diffusion-tensor figure.
LANDSCAPE_FIGURE_SIZE = (17.2, 13.0)
LANDSCAPE_V2_FIGURE_SIZE = (17.2, 16.2)  # v2: colorbars below a larger bottom row.
# v4: every colorbar below its panels, so the top row can use the full width.
LANDSCAPE_V4_FIGURE_SIZE = (17.2, 19.6)
LANDSCAPE_V4_ROW_HEIGHTS = [1.3, 1.0]
LANDSCAPE_ROW_GAP = 0.08  # Extra vertical space between the two rows.
FREE_ENERGY_LEVELS = np.linspace(0.0, 14.0, 29)

# Top row: free-energy surfaces (font sizes in points).
TOP_ROW_TITLE_SIZE = 34
TOP_ROW_AXIS_LABEL_SIZE = 32
TOP_ROW_TICK_LABEL_SIZE = 24
TOP_ROW_COLORBAR_LABEL_SIZE = 32
TOP_ROW_COLORBAR_TICK_LABEL_SIZE = 26

# Bottom row: diffusion-tensor components (font sizes in points).
BOTTOM_ROW_TITLE_SIZE = 33
BOTTOM_ROW_AXIS_LABEL_SIZE = 32
BOTTOM_ROW_TICK_LABEL_SIZE = 24
BOTTOM_ROW_COLORBAR_LABEL_SIZE = 32
BOTTOM_ROW_COLORBAR_TICK_LABEL_SIZE = 26


def print_timescale_ratios(results):
    """Print ratios of the first three nonstationary relaxation times."""
    print("Timescale ratios (nonstationary modes 1, 2, 3):")
    for prefix, label in (("tensor", TENSOR_LABEL), ("constant", CONSTANT_LABEL)):
        times = np.asarray(results[f"{prefix}_timescales"], dtype=float)[1:4]
        if len(times) < 3 or not np.isfinite(times).all() or np.any(times <= 0):
            print(f"  {label}: t2/t1 and t3/t1 unavailable (need three finite positive timescales)")
            continue
        print(f"  {label}: t2/t1 = {times[1]/times[0]:.6g}, "
              f"t3/t1 = {times[2]/times[0]:.6g}")


def plot_eigenvalues_timescales(results, path):
    """Eigenvalues (left) and relaxation timescales (right) for both tensors."""
    print_timescale_ratios(results)
    count = min(len(results["tensor_rates"]), len(results["constant_rates"]))
    modes = np.arange(count)
    fig, axes = plt.subplots(
        1, 2, figsize=SPECTRUM_FIGURE_SIZE, constrained_layout=True
    )
    rates = []
    for prefix, label, style, color in (
        ("tensor", TENSOR_LABEL, "o-", "tab:orange"),
        ("constant", CONSTANT_LABEL, "o:", "tab:blue"),
    ):
        values = results[f"{prefix}_rates"][:count]
        axes[0].plot(modes, values, style, color=color, alpha=1.0, label=label)
        axes[1].plot(
            modes[1:],
            results[f"{prefix}_timescales"][1:count],
            style,
            color=color,
            alpha=1.0,
            label=label,
        )
        rates.append(values)

    positive = np.concatenate([values[values > 0.0] for values in rates])
    axes[0].set_yscale("symlog", linthresh=max(float(np.min(positive)) * 0.1, 1.0e-12))
    axes[0].set(
        title=r"Eigenvalues", xlabel="mode index", ylabel=r"$\lambda_i$", xticks=modes
    )
    axes[1].set(
        title=r"Relaxation timescales ",
        xlabel="mode index",
        ylabel=r"$1/\lambda_i$",
        yscale="log",
        xticks=modes[1:],
    )
    for axis in axes:
        axis.grid(alpha=0.25, which="both")
        axis.legend(fontsize=SPECTRUM_LEGEND_SIZE)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved {path}")


def plot_eigenvalues_timescales_combined(results, path, errors=False):
    """Plot both diffusion models on shared mode indices with two y-axes.

    With ``errors``, each series gets +- one standard error from
    ``results['<prefix>_rates_se']`` on the eigenvalues and the propagated
    error ``se / lambda^2`` on the timescales.
    """
    count = min(len(results["tensor_rates"]), len(results["constant_rates"]))
    # Match the model-system plots: omit the stationary mode j=0.
    modes = np.arange(1, count)
    fig, ax = plt.subplots(figsize=COMBINED_SPECTRUM_FIGURE_SIZE, layout="constrained")
    ax_time = ax.twinx()
    ax.set_yscale("symlog", linthresh=1e-5)
    ax_time.set_yscale("log")
    for prefix, label, rate_color, time_color, style in (
        ("constant", CONSTANT_LABEL, "tab:green", "tab:blue", "s--"),
        ("tensor", TENSOR_LABEL, "tab:green", "tab:blue", "o-"),
    ):
        ax.plot(
            modes,
            results[f"{prefix}_rates"][1:count],
            style,
            color=rate_color,
            lw=2,
            label=label,
        )
        ax_time.plot(
            modes,
            results[f"{prefix}_timescales"][1:count],
            style,
            color=time_color,
            lw=1.8,
            label=label,
        )
    if errors:
        # Keep the axis limits of the plain figure; errorbar would rescale the symlog axis.
        limits = ax.get_ylim(), ax_time.get_ylim()
        for prefix, rate_color, time_color in (("constant", "tab:green", "tab:blue"),
                                               ("tensor", "tab:green", "tab:blue")):
            rates = results[f"{prefix}_rates"][1:count]
            se = results[f"{prefix}_rates_se"][1:count]
            ax.errorbar(modes, rates, yerr=se, fmt="none", ecolor=rate_color, **ERRORBAR_STYLE)
            ax_time.errorbar(modes, 1 / rates, yerr=se / rates**2, fmt="none",
                             ecolor=time_color, **ERRORBAR_STYLE)
        ax.set_ylim(limits[0])
        ax_time.set_ylim(limits[1])

    ax.set(
        title="Eigenvalues and timescales",
        xlabel=r"Mode index $j$",
        ylabel=r"Generator eigenvalue $\lambda_j$",
        xticks=modes,
    )
    ax_time.set_ylabel(r"Relaxation time $1/\lambda_j$")
    ax.title.set_size(COMBINED_SPECTRUM_TITLE_SIZE)
    for axis in (ax, ax_time):
        axis.xaxis.label.set_size(COMBINED_SPECTRUM_AXIS_LABEL_SIZE)
        axis.yaxis.label.set_size(COMBINED_SPECTRUM_AXIS_LABEL_SIZE)
        axis.tick_params(
            axis="both", which="both", labelsize=COMBINED_SPECTRUM_TICK_LABEL_SIZE
        )
    ax.grid(True, alpha=0.25)
    for axis, title, y in (
        (ax, "Eigenvalues", COMBINED_SPECTRUM_EIGENVALUE_LEGEND_Y),
        (ax_time, "Timescales", COMBINED_SPECTRUM_TIMESCALE_LEGEND_Y),
    ):
        legend = axis.legend(
            title=title,
            loc="center right",
            bbox_to_anchor=(0.99, y),
            frameon=False,
            fontsize=COMBINED_SPECTRUM_LEGEND_SIZE,
            title_fontsize=COMBINED_SPECTRUM_LEGEND_SIZE,
        )
        plt.setp([legend.get_title(), *legend.get_texts()], alpha=0.75)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def colorbar_extend(levels, *fields):
    """Colorbar arrows only on the sides where some finite value leaves the levels."""
    values = np.concatenate([np.ravel(f) for f in fields])
    values = values[np.isfinite(values)]
    below, above = values.min() < levels[0], values.max() > levels[-1]
    return {(False, False): "neither", (True, False): "min",
            (False, True): "max", (True, True): "both"}[below, above]


def style_angle_axis(ax):
    """Label an axis as the periodic (phi, psi) square."""
    ticks = [-np.pi, 0.0, np.pi]
    labels = [r"$-\pi$", "0", r"$\pi$"]
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-np.pi, np.pi)
    ax.set_xlabel(r"$\phi$")
    ax.set_ylabel(r"$\psi$")
    ax.set_aspect("equal")


def plot_quantum_potentials(results, path, masked=True):
    """Quantum potentials for the trajectory-averaged and fitted tensors.

    With ``masked``, bins without MD samples are left white. Otherwise the whole
    grid is drawn; the shift and colour scale still come from the sampled bins,
    so both versions share one colour scale.
    """
    phi, psi, support = results["phi"], results["psi"], results["support"]
    raw = (results["quantum_potential_constant"], results["quantum_potential_tensor"])
    sampled = [np.where(support, v - np.min(v[support]), np.nan) for v in raw]
    levels = np.linspace(0, np.nanpercentile(sampled, 97.5), QUANTUM_LEVELS + 1)
    surfaces = sampled if masked else [v - np.min(v[support]) for v in raw]
    line_levels = np.arange(COLORBAR_TICK_STEP, levels[-1], COLORBAR_TICK_STEP)
    extend = colorbar_extend(levels, *surfaces)
    titles = (r"$V_q^{( \mathbf{a}_0)}$", r"$V_q^{( \mathbf{a}(z))}$")

    with plt.rc_context(
        {
            "axes.titlesize": TITLE_SIZE,
            "axes.labelsize": LABEL_SIZE,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
        }
    ):
        fig, axes = plt.subplots(
            1,
            2,
            figsize=POTENTIAL_FIGURE_SIZE,
            sharex=True,
            sharey=True,
            layout="compressed",
        )
        fig.get_layout_engine().set(wspace=PANEL_GAP)
        for ax, surface, title in zip(axes, surfaces, titles):
            contour = ax.contourf(
                phi, psi, surface, levels=levels, cmap="magma", extend=extend
            )
            # Fill the gaps between bands so PDF viewers show no seams.
            contour.set_edgecolor("face")
            contour.set_linewidth(0.1)
            ax.contour(phi, psi, surface, levels=line_levels, **QUANTUM_LINE_STYLE)
            ax.set_rasterization_zorder(2.1)
            ax.set_title(title)
            style_angle_axis(ax)
        # The right panel shares psi but still shows its own tick labels.
        axes[1].tick_params(axis="y", labelleft=True)
        # Ticks in units of 10^3; the multiplier sits to the right of the bar.
        formatter = FuncFormatter(lambda value, _: f"{value / 1000:g}")
        colorbar = fig.colorbar(
            contour,
            ax=axes,
            location="bottom",
            shrink=COLORBAR_SHRINK,
            aspect=COLORBAR_ASPECT,
            pad=COLORBAR_PAD,
            label="Quantum potential",
            ticks=np.arange(0, levels[-1], COLORBAR_TICK_STEP),
            format=formatter,
        )
        colorbar.minorticks_off()
        # Clear the max-arrow, which extends 5% of the bar length past its end.
        colorbar.ax.text(1.07, 0.5, r"$\times 10^3$", transform=colorbar.ax.transAxes,
                         ha="left", va="center", fontsize=TICK_SIZE)
        # The compressed layout settles over two renders; the published figure
        # was saved after a PNG render, so render once before saving the PDF.
        fig.savefig(io.BytesIO(), format="png", dpi=300)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=POTENTIAL_PAD_INCHES)
    plt.close(fig)
    print(f"Saved {path}")


def plot_free_energy_diffusion(results, path, large_bottom=False, horizontal_top=False,
                               cross_cmap="coolwarm"):
    """Histogram and neural free energies (top) and binned a(z) components (bottom).

    With ``large_bottom``, the tensor colorbars go below their panels, which
    leaves the full figure width to the three bottom panels. With
    ``horizontal_top`` (implies ``large_bottom``), the free-energy colorbar also
    goes below its panels and the top row is made taller to use the width.
    ``cross_cmap="coolwarm"`` centres a_phipsi on zero; any other colormap
    spans its sampled range, as the diagonal components do.
    """
    phi, psi, support = results["phi"], results["psi"], results["support"]
    tensor = results["diffusion_tensor_binned"]
    large_bottom = large_bottom or horizontal_top
    if horizontal_top:
        size, heights = LANDSCAPE_V4_FIGURE_SIZE, LANDSCAPE_V4_ROW_HEIGHTS
    elif large_bottom:
        size, heights = LANDSCAPE_V2_FIGURE_SIZE, [1.0, 1.0]
    else:
        size, heights = LANDSCAPE_FIGURE_SIZE, [1.35, 1.0]
    fig = plt.figure(figsize=size, constrained_layout=True)
    rows = fig.add_gridspec(2, 1, height_ratios=heights, hspace=LANDSCAPE_ROW_GAP)
    energy_row, tensor_row = rows[0].subgridspec(1, 2), rows[1].subgridspec(1, 3)
    axes_energy = [fig.add_subplot(energy_row[0, i]) for i in range(2)]
    axes_tensor = [fig.add_subplot(tensor_row[0, i]) for i in range(3)]

    for ax, surface, title in zip(
        axes_energy,
        (results["free_energy_empirical"], results["free_energy_neural"]),
        (
            "Free energy from\nsimulation histogram",
            "Free energy from\nneural network",
        ),
    ):
        contour = ax.contourf(
            phi, psi, surface, levels=FREE_ENERGY_LEVELS, cmap="magma", extend="max"
        )
        ax.contour(
            phi,
            psi,
            surface,
            levels=FREE_ENERGY_LEVELS[::2],
            colors="white",
            linewidths=0.30,
            alpha=0.45,
        )
        ax.set_title(title, fontsize=TOP_ROW_TITLE_SIZE)
    if horizontal_top:
        energy_options = dict(location="bottom", shrink=0.8, aspect=34, pad=0.03)
    else:
        energy_options = dict(shrink=0.90)
    energy_colorbar = fig.colorbar(contour, ax=axes_energy, **energy_options)
    # Both panels are free energies in k_B T (histogram: -log density), each
    # shifted to a zero minimum, so the label must not name the network F_theta.
    energy_colorbar.set_label(
        "Free energy",
        fontsize=TOP_ROW_COLORBAR_LABEL_SIZE,
    )

    diagonal = np.concatenate((tensor[..., 0, 0][support], tensor[..., 1, 1][support]))
    diagonal_levels = np.linspace(np.min(diagonal), np.max(diagonal), 24)
    cross = tensor[..., 0, 1][support]
    if cross_cmap == "coolwarm":
        cross_limit = np.max(np.abs(cross))
        cross_levels = np.linspace(-cross_limit, cross_limit, 25)
    else:
        cross_levels = np.linspace(np.min(cross), np.max(cross), 24)
    panels = (
        (tensor[..., 0, 0], diagonal_levels, "viridis", r"$a_{\phi\phi}(\phi,\psi)$"),
        (tensor[..., 1, 1], diagonal_levels, "viridis", r"$a_{\psi\psi}(\phi,\psi)$"),
        (tensor[..., 0, 1], cross_levels, cross_cmap, r"$a_{\phi\psi}(\phi,\psi)$"),
    )
    # The two diagonal panels share one colorbar, so they share its arrows.
    diagonal_extend = colorbar_extend(
        diagonal_levels, tensor[..., 0, 0][support], tensor[..., 1, 1][support]
    )
    extends = (diagonal_extend, diagonal_extend, colorbar_extend(cross_levels, cross))
    filled = []
    for ax, (values, levels, cmap, title), extend in zip(axes_tensor, panels, extends):
        filled.append(
            ax.contourf(phi, psi, values, levels=levels, cmap=cmap, extend=extend)
        )
        ax.set_title(title, fontsize=BOTTOM_ROW_TITLE_SIZE)
    if large_bottom:
        diagonal_options = dict(location="bottom", shrink=0.8, aspect=34, pad=0.03)
        cross_options = dict(location="bottom", shrink=0.95, aspect=17, pad=0.03)
        # Two lines: on one line the off-diagonal label is wider than its panel.
        diagonal_label, cross_label = "Diagonal\ntensor value", "Off-diagonal\ntensor value"
    else:
        diagonal_options = cross_options = dict(shrink=0.75)
        diagonal_label, cross_label = "Diagonal tensor value", "Off-diagonal tensor value"
    diagonal_colorbar = fig.colorbar(
        filled[0], ax=axes_tensor[:2], label=diagonal_label, **diagonal_options
    )
    cross_colorbar = fig.colorbar(
        filled[2], ax=axes_tensor[2], label=cross_label, **cross_options
    )

    for axes, label_size, tick_size in (
        (axes_energy, TOP_ROW_AXIS_LABEL_SIZE, TOP_ROW_TICK_LABEL_SIZE),
        (axes_tensor, BOTTOM_ROW_AXIS_LABEL_SIZE, BOTTOM_ROW_TICK_LABEL_SIZE),
    ):
        for ax in axes:
            # Rasterize the contours (zorder 1-2) so they look as in the notebook;
            # PDF viewers draw thin vector lines and band seams much stronger.
            ax.set_rasterization_zorder(2.1)
            style_angle_axis(ax)
            ax.set_xlabel(r"$\phi$", fontsize=label_size)
            ax.set_ylabel(r"$\psi$", fontsize=label_size)
            ax.tick_params(axis="both", labelsize=tick_size)
    for colorbar in (diagonal_colorbar, cross_colorbar):
        colorbar.ax.xaxis.label.set_fontsize(BOTTOM_ROW_COLORBAR_LABEL_SIZE)
        colorbar.ax.yaxis.label.set_fontsize(BOTTOM_ROW_COLORBAR_LABEL_SIZE)
    for colorbar, tick_size in (
        (energy_colorbar, TOP_ROW_COLORBAR_TICK_LABEL_SIZE),
        (diagonal_colorbar, BOTTOM_ROW_COLORBAR_TICK_LABEL_SIZE),
        (cross_colorbar, BOTTOM_ROW_COLORBAR_TICK_LABEL_SIZE),
    ):
        colorbar.ax.tick_params(labelsize=tick_size)
        # Keep a few ticks strictly inside each colorbar's range.
        ticks = MaxNLocator(nbins=4).tick_values(colorbar.vmin, colorbar.vmax)
        colorbar.set_ticks(ticks[(ticks >= colorbar.vmin) & (ticks <= colorbar.vmax)])
        colorbar.minorticks_off()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved {path}")


def rates_to_spectrum(rates_by_label):
    """{label: rates} -> the {label}_rates / {label}_timescales dict the plots read."""
    spectrum = {}
    for label, rates in rates_by_label.items():
        rates = np.asarray(rates, dtype=float)
        spectrum[f"{label}_rates"] = rates
        spectrum[f"{label}_timescales"] = np.r_[np.inf, 1 / rates[1:]]
    return spectrum


def fem_spectrum(directory):
    return rates_to_spectrum({
        label: np.load(directory / name)["rates"]
        for label, name in (("tensor", "fem_spectrum_comparison.npz"), ("constant", "fem_constant.npz"))
    })


def plot_model_check(path):
    """Populations of the MD frame counts and of the networks (from model_validation.json)."""
    import json

    report = json.loads((DATA / "model_validation.json").read_text())
    md = report["md"]
    names = list(md["populations"])
    rows = [("MD frame counts", md["populations"], md["errors"])]
    rows += [(label, entry["populations"], None) for label, entry in report["models"].items()
             if label != "Fourier force fit"]
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    width = 0.8 / len(rows)
    for i, (label, pops, errors) in enumerate(rows):
        x = np.arange(len(names)) + (i - (len(rows) - 1) / 2) * width
        ax.bar(x, [100 * pops[n] for n in names], width, label=label,
               yerr=None if errors is None else [100 * errors[n] for n in names], capsize=3)
    ax.set_xticks(np.arange(len(names)), [r"$\phi>0$", r"$\alpha_R$", r"$\beta$ / C7eq"])
    ax.set_ylabel("population (%)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


def plot_long_dmc(directory, figures):
    """Spectrum of the long plain-DMC run in ``directory``."""
    results = dict(np.load(directory / "results.npz"))
    spectrum = rates_to_spectrum({label: results[f"{label}_rates"] for label in ("tensor", "constant")})
    plot_eigenvalues_timescales_combined(spectrum, figures / "eigenvalues_timescales_combined.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tensor", choices=tuple(TENSORS), default="constrained")
    parser.add_argument("--refresh-data", action="store_true", help="recompute results.npz and the FEM references")
    parser.add_argument("--retrain", action="store_true", help="train the network again")
    args = parser.parse_args()
    results_file = DATA / args.tensor / "results.npz"
    if args.refresh_data or args.retrain or not results_file.is_file():
        results_file = prepare(tensor=args.tensor, refresh=args.refresh_data, retrain=args.retrain)
    figures = FIGURES if args.tensor == "constrained" else FIGURES / args.tensor
    figures.mkdir(parents=True, exist_ok=True)
    with np.load(results_file, allow_pickle=False) as saved:
        results = dict(saved)
    plot_free_energy_diffusion(results, figures / "free_energy_diffusion_v4.pdf",
                               horizontal_top=True, cross_cmap="viridis")
    plot_quantum_potentials(results, figures / "QuantumPotentials.pdf")
    if args.tensor == "constrained" and (LONG_DMC / "results.npz").exists():
        plot_long_dmc(LONG_DMC, figures)
    elif args.tensor == "constrained":
        print(f"No long DMC run in {LONG_DMC}; run long_dmc.py for the DMC spectrum figures.")


if __name__ == "__main__":
    main()
