"""Compare equilibrium/MetaD free energies above the fitted MetaD diffusion."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

DIRECTORY = Path(__file__).resolve().parent
EQUILIBRIUM_RESULTS = DIRECTORY.parent / "AlanineDipeptide/data/original/results.npz"
FIGURE_SIZE = (17.2, 11.3)
ROW_HEIGHTS = (1.35, 1.0)
FREE_ENERGY_LEVELS = np.linspace(0.0, 50.0, 29)  # kJ/mol.
GAS_CONSTANT_KJ_MOL_K = 8.314462618e-3
FREE_ENERGY_COLORBAR_LABEL = r"$F(\phi,\psi)-\min \, F$"
ENERGY_CMAP = "magma"
DIAGONAL_CMAP = "viridis"
CROSS_CMAP = "coolwarm"
DIFFUSION_LEVELS = 24
TOP_FONTS = dict(title=20, label=20, tick=18, colorbar_label=18, colorbar_tick=16)
BOTTOM_FONTS = dict(title=26, label=24, tick=18, colorbar_label=22, colorbar_tick=16)
SAVE_DPI = 300


def contour_field(ax, phi, psi, values, levels, cmap, *, extend, contour_lines=True):
    """Wrap neighboring cells so contours cover the periodic domain edges."""
    x = np.r_[phi[-1] - 2 * np.pi, phi, phi[0] + 2 * np.pi]
    y = np.r_[psi[-1] - 2 * np.pi, psi, psi[0] + 2 * np.pi]
    field = np.pad(values, 1, mode="wrap")
    filled = ax.contourf(x, y, field, levels=levels, cmap=cmap, extend=extend)
    # Matching edges avoid hairline seams between vector-filled regions.
    filled.set_edgecolor("face")
    filled.set_linewidth(0.1)
    if contour_lines:
        ax.contour(
            x, y, field, levels=levels[::2], colors="white", linewidths=0.3, alpha=0.45
        )
    return filled


def plot_free_energy_diffusion(data, output):
    """Compare saved equilibrium neural and PLUMED energies without recomputing."""
    temperature = json.loads(str(data["config"]))["shared"]["temperature_k"]
    thermal_energy = GAS_CONSTANT_KJ_MOL_K * temperature
    with np.load(EQUILIBRIUM_RESULTS, allow_pickle=False) as equilibrium:
        equilibrium_temperature = json.loads(str(equilibrium["settings"]))["temperature_k"]
        equilibrium_thermal_energy = GAS_CONSTANT_KJ_MOL_K * equilibrium_temperature
        energy_panels = (
            (
                equilibrium["phi"], equilibrium["psi"],
                equilibrium_thermal_energy * equilibrium["free_energy_neural"],
                "Equilibrium MD free energy",
            ),
            (
                data["phi"], data["psi"], thermal_energy * data["fes"],
                "Metadynamics free energy",
            ),
        )
    fig = plt.figure(figsize=FIGURE_SIZE, layout="constrained")
    rows = fig.add_gridspec(2, 1, height_ratios=ROW_HEIGHTS)
    top = rows[0].subgridspec(1, 2)
    bottom = rows[1].subgridspec(1, 3)
    energy_axes = [fig.add_subplot(top[0, i]) for i in range(2)]
    tensor_axes = [fig.add_subplot(bottom[0, i]) for i in range(3)]
    for ax, (phi, psi, surface, title) in zip(energy_axes, energy_panels):
        image = contour_field(
            ax,
            phi,
            psi,
            surface - np.min(surface),
            FREE_ENERGY_LEVELS,
            ENERGY_CMAP,
            extend="max",
        )
        ax.set_title(title, fontsize=TOP_FONTS["title"])
    energy_bar = fig.colorbar(
        image, ax=energy_axes, shrink=0.90, label=FREE_ENERGY_COLORBAR_LABEL
    )

    tensor = data["diffusion_fitted"]
    n = tensor.shape[0]
    axis = np.linspace(-np.pi, np.pi, n, endpoint=False) + np.pi / n
    diagonal = np.r_[tensor[..., 0, 0].ravel(), tensor[..., 1, 1].ravel()]
    diagonal_levels = np.linspace(diagonal.min(), diagonal.max(), DIFFUSION_LEVELS)
    cross_limit = np.max(np.abs(tensor[..., 0, 1]))
    cross_levels = np.linspace(-cross_limit, cross_limit, DIFFUSION_LEVELS + 1)
    images = []
    for ax, (i, j), levels, cmap, title in zip(
        tensor_axes,
        ((0, 0), (1, 1), (0, 1)),
        (diagonal_levels, diagonal_levels, cross_levels),
        (DIAGONAL_CMAP, DIAGONAL_CMAP, CROSS_CMAP),
        (
            r"$a_{\phi\phi}(\phi,\psi)$",
            r"$a_{\psi\psi}(\phi,\psi)$",
            r"$a_{\phi\psi}(\phi,\psi)$",
        ),
    ):
        images.append(
            contour_field(
                ax, axis, axis, tensor[..., i, j], levels, cmap,
                extend="both", contour_lines=False
            )
        )
        ax.set_title(title, fontsize=BOTTOM_FONTS["title"])
    diagonal_bar = fig.colorbar(
        images[0], ax=tensor_axes[:2], shrink=0.88, label="diagonal tensor value"
    )
    cross_bar = fig.colorbar(
        images[2], ax=tensor_axes[2], shrink=0.88, label="off-diagonal tensor value"
    )
    ticks, labels = [-np.pi, 0.0, np.pi], [r"$-\pi$", "0", r"$\pi$"]
    for axes, fonts in ((energy_axes, TOP_FONTS), (tensor_axes, BOTTOM_FONTS)):
        for ax in axes:
            # Rasterize contours so PDF viewers do not exaggerate thin lines.
            ax.set_rasterization_zorder(2.1)
            ax.set(xlim=(-np.pi, np.pi), ylim=(-np.pi, np.pi), aspect="equal")
            ax.set_xticks(ticks, labels)
            ax.set_yticks(ticks, labels)
            ax.set_xlabel(r"$\phi$", fontsize=fonts["label"])
            ax.set_ylabel(r"$\psi$", fontsize=fonts["label"])
            ax.tick_params(labelsize=fonts["tick"])
    for bar, fonts in (
        (energy_bar, TOP_FONTS),
        (diagonal_bar, BOTTOM_FONTS),
        (cross_bar, BOTTOM_FONTS),
    ):
        bar.set_label(bar.ax.yaxis.label.get_text(), fontsize=fonts["colorbar_label"])
        bar.ax.tick_params(labelsize=fonts["colorbar_tick"])
        ticks = MaxNLocator(nbins=4).tick_values(bar.vmin, bar.vmax)
        bar.set_ticks(ticks[(ticks >= bar.vmin) & (ticks <= bar.vmax)])
        bar.minorticks_off()
    output.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.compression": 9}):
        fig.savefig(output, dpi=SAVE_DPI)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    with np.load(DIRECTORY / "data/results.npz", allow_pickle=False) as saved:
        data = dict(saved)
    plot_free_energy_diffusion(data, DIRECTORY / "figures/free_energy_diffusion.pdf")
