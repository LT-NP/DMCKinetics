"""Calculate and plot classical and quantum LemonSlice potentials."""

import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

from figures import SPECTRUM_ANNOTATION_BOX, SPECTRUM_FONTS, style_potential_axes
from run_report import data_saved, needs_update

BETAS = [1.0, 3.0]
DOMAIN = (-2.5, 2.5)
GRID_SIZE = 200
LEVELS_CLASSICAL = np.linspace(0, 20, 20)
LEVELS_QUANTUM = np.linspace(-20, 60, 10)
COLORBAR_MAX_TICKS = 6


def prepare_potentials(refresh=False):
    """Load or calculate both classical and quantum plotting arrays."""
    path = Path(__file__).resolve().parent / "data/potentials.npz"
    if not needs_update(path, "potentials", force=refresh):
        with np.load(path, allow_pickle=False) as saved:
            return dict(saved)

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from LemonSlice.potential import LemonSliceMDPotential

    x = np.linspace(*DOMAIN, GRID_SIZE)
    X, Y = np.meshgrid(x, x)
    points = np.column_stack((X.ravel(), Y.ravel()))
    classical = LemonSliceMDPotential(beta=BETAS[0])._md_potential(points).reshape(X.shape)
    quantum = np.array([
        LemonSliceMDPotential(beta=beta)(points).reshape(X.shape) for beta in BETAS
    ])
    data = {
        "x": x, "y": x, "classical": classical, "quantum": quantum,
        "betas": np.array(BETAS),
        "metadata": np.array(json.dumps({
            "source_notebook": "Notebooks/Paper/ModelSystems.ipynb",
            "betas": BETAS, "domain": DOMAIN, "grid_size": GRID_SIZE,
            "quantum_convention": "beta/4 * gradient_squared - laplacian/2",
        })),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    data_saved(path)
    return data


def plot_potentials(data, axes, figure, *, colorbar_shrink=1.0):
    """Draw the classical landscape and two quantum landscapes and return their colorbars."""
    surfaces = [data["classical"], *data["quantum"]]
    titles = [r"Classical potential $V(x)$", *[
        r"Quantum potential $V_q(x)$" for _ in data["betas"]
    ]]
    colorbars = []
    for i, (ax, surface, title) in enumerate(zip(axes, surfaces, titles)):
        contour = ax.contourf(
            data["x"], data["y"], surface,
            levels=LEVELS_CLASSICAL if i == 0 else LEVELS_QUANTUM,
            cmap="magma", extend="both",
        )
        ax.set(title=title, xlabel="x", ylabel="y", aspect="equal")
        colorbar = figure.colorbar(
            contour, ax=ax, shrink=colorbar_shrink,
            ticks=MaxNLocator(nbins=COLORBAR_MAX_TICKS - 1),
        )
        colorbar.ax.tick_params(labelsize=SPECTRUM_FONTS["tick"])
        colorbars.append(colorbar)
        if i > 0:
            ax.text(
                0.95, 0.95, rf"$\beta={data['betas'][i - 1]:g}$",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=SPECTRUM_FONTS["annotation"], bbox=SPECTRUM_ANNOTATION_BOX,
            )
    style_potential_axes(axes)
    return colorbars
