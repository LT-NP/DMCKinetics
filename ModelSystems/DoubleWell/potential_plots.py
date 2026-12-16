"""Calculate and plot classical and quantum double-well potentials."""

import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator

from figures import plt
from run_report import data_saved, needs_update

K = 2.5
BETAS = [1.0, 2.0, 3.0]
DOMAIN = (-2.0, 2.0)
GRID_SIZE = 900

# Font sizes in points for the two-panel classical/quantum potential figure.
# These settings are independent of the spectrum and convergence figures.
DOUBLE_WELL_POTENTIAL_FONTS = {
    "title": 33,
    "xlabel": 24,
    "ylabel": 24,
    "xtick": 18,
    "ytick": 18,
    "legend": 23,  # Beta labels in the quantum-potential panel.
}


def prepare_potentials(refresh=False):
    """Load or calculate both classical and quantum plotting arrays."""
    path = Path(__file__).resolve().parent / "data/potentials.npz"
    if not needs_update(path, "potentials", force=refresh):
        with np.load(path, allow_pickle=False) as saved:
            return dict(saved)

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from DoubleWell.potential import DoubleWellMDPotential

    x = np.linspace(*DOMAIN, GRID_SIZE)
    points = x[:, None]
    classical = DoubleWellMDPotential(K=K, beta=BETAS[0])._md_potential(points)
    quantum = np.array(
        [DoubleWellMDPotential(K=K, beta=beta)(points) for beta in BETAS]
    )
    data = {
        "x": x,
        "classical": classical,
        "quantum": quantum,
        "betas": np.array(BETAS),
        "K": np.array(K),
        "metadata": np.array(
            json.dumps(
                {
                    "source_notebook": "Notebooks/Paper/ModelSystems.ipynb",
                    "K": K,
                    "betas": BETAS,
                    "domain": DOMAIN,
                    "grid_size": GRID_SIZE,
                    "quantum_convention": "beta/4 * gradient_squared - laplacian/2",
                }
            )
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    data_saved(path)
    return data


def plot_potentials(data, axes):
    """Draw the classical and quantum double well on two supplied axes."""
    axes[0].plot(data["x"], data["classical"], color="black", lw=2.5)
    axes[0].set(
        title="Classical double-well potential", ylabel=r"$V(x)$", ylim=(-0.5, 5)
    )
    temperatures = 1.0 / np.asarray(data["betas"])
    temperature_scale = Normalize(vmin=temperatures.min(), vmax=temperatures.max())
    colors = plt.cm.coolwarm(temperature_scale(temperatures))
    for beta, quantum, color in zip(data["betas"], data["quantum"], colors):
        axes[1].plot(
            data["x"], quantum, color=color, lw=2.2, label=rf"$\beta={beta:g}$"
        )
    axes[1].set(
        title="Quantum potential",
        ylabel=r"$V_q(x)$",
        ylim=(np.min(data["quantum"]), 15),
    )
    axes[1].axhline(0, color="tab:gray", lw=1, alpha=0.7)
    axes[1].legend(frameon=False, fontsize=DOUBLE_WELL_POTENTIAL_FONTS["legend"])
    for ax in axes:
        ax.axvline(-1, color="tab:gray", lw=1, ls="--", alpha=0.7)
        ax.axvline(1, color="tab:gray", lw=1, ls="--", alpha=0.7)
        ax.axvline(0, color="tab:red", lw=1, ls=":", alpha=0.8)
        ax.set_xlabel("x")
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.grid(True, alpha=0.3)
    for ax in axes:
        ax.title.set_size(DOUBLE_WELL_POTENTIAL_FONTS["title"])
        ax.xaxis.label.set_size(DOUBLE_WELL_POTENTIAL_FONTS["xlabel"])
        ax.yaxis.label.set_size(DOUBLE_WELL_POTENTIAL_FONTS["ylabel"])
        ax.tick_params(
            axis="x", which="both", labelsize=DOUBLE_WELL_POTENTIAL_FONTS["xtick"]
        )
        ax.tick_params(
            axis="y", which="both", labelsize=DOUBLE_WELL_POTENTIAL_FONTS["ytick"]
        )
