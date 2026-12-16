"""Why the MD and MetaD models give different timescale ratios (one figure).

Top: the free energy along phi (psi integrated out) of the force-matched MD
network, of the MetaD Fourier free energy, and of the MD histogram where the MD
has frames. Bottom: the fitted diffusion component a_phiphi along phi for both
data sets, averaged over psi with the same weight (the MetaD Boltzmann weight at
each phi), and the MD constant tensor a0.

The point: the tensor is the same for both data sets and largest on the
phi = 0 barrier; there the MD free energy is about 1 kT lower because the MD
crosses it only about 20 times.

Reads ../AlanineDipeptideMetadynamics/data/results.npz as data only (no code
from that folder). Writes figures/md_vs_metad_barrier.pdf.
"""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from AlanineDipeptide.compute_data import DATA, DIFFUSION_CONFIG, GRID_BINS, load_trajectory
from AlanineDipeptide.diffusion import estimate_diffusion, fit_fourier_diffusion
from AlanineDipeptide.force_matching.model import load_energy_model
from AlanineDipeptide.quantum import energy_values

METAD = ROOT / "AlanineDipeptideMetadynamics" / "data" / "results.npz"
OUTPUT = Path(__file__).resolve().parent / "figures" / "md_vs_metad_barrier.pdf"
GRID = 180                 # (phi, psi) evaluation grid
HISTOGRAM_BINS = 72        # phi bins of the MD histogram
BARRIER = (-0.3, 0.3)      # shaded phi range
MD_COLOR, METAD_COLOR = "tab:blue", "tab:red"
FONT = dict(label=15, tick=12, legend=12, note=12)


def marginal(beta_f):
    """-ln of the psi-integrated Boltzmann weight of a [psi, phi] grid, zero minimum."""
    profile = -np.log(np.exp(-(beta_f - beta_f.min())).sum(axis=0))
    return profile - profile.min()


def periodic_interpolator(axis, values):
    """Periodic linear interpolation of a [psi, phi] grid on ``axis`` (both angles)."""
    extended = np.r_[axis[-1] - 2 * np.pi, axis, axis[0] + 2 * np.pi]
    return RegularGridInterpolator((extended, extended), np.pad(values, 1, mode="wrap"))


def main():
    if not METAD.exists():
        raise SystemExit(f"{METAD} not found; this figure compares with the MetaD model.")
    with np.load(METAD, allow_pickle=False) as saved:
        metad = dict(saved)
    centres = -np.pi + (np.arange(GRID) + 0.5) * 2 * np.pi / GRID
    psi_grid, phi_grid = np.meshgrid(centres, centres, indexing="ij")          # [psi, phi]
    points = np.column_stack((phi_grid.ravel(), psi_grid.ravel()))              # (phi, psi)
    grid_points = np.column_stack((psi_grid.ravel(), phi_grid.ravel()))         # (psi, phi)

    # Free energies on the common grid (beta = 1 units).
    network = load_energy_model(DATA / "energy_model.pt", torch.device("cpu"))
    md_f = np.asarray(energy_values(network, points, chunk_size=4096)).reshape(GRID, GRID)
    metad_f = periodic_interpolator(metad["phi"], metad["energy_fit"])(grid_points).reshape(GRID, GRID)

    # MD histogram along phi, only where the MD has frames.
    dihedrals, tensors = load_trajectory(DATA / "constrained" / "trajectory.npz")
    counts, edges = np.histogram(dihedrals[0], bins=HISTOGRAM_BINS, range=(-np.pi, np.pi))
    visited = counts > 0
    hist_f = -np.log(counts[visited] / counts.sum())
    hist_f -= hist_f.min()
    hist_phi = 0.5 * (edges[1:] + edges[:-1])[visited]

    # Fitted a_phiphi of both data sets, averaged over psi with the MetaD Boltzmann weight.
    md_fit = fit_fourier_diffusion(estimate_diffusion(*dihedrals, tensors, bins=GRID_BINS), **DIFFUSION_CONFIG)
    md_a = np.asarray(md_fit.predict(points))[:, 0, 0].reshape(GRID, GRID)
    n = metad["diffusion_fitted"].shape[0]
    tensor_axis = np.linspace(-np.pi, np.pi, n, endpoint=False) + np.pi / n
    metad_a = periodic_interpolator(tensor_axis, metad["diffusion_fitted"][..., 0, 0])(grid_points).reshape(GRID, GRID)
    weight = np.exp(-(metad_f - metad_f.min()))
    weight /= weight.sum(axis=0, keepdims=True)
    md_a_phi, metad_a_phi = (weight * md_a).sum(axis=0), (weight * metad_a).sum(axis=0)
    md_a0 = tensors.mean(axis=0)[0, 0]

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.2, 6.6), sharex=True, layout="constrained",
                                      gridspec_kw=dict(height_ratios=(1.3, 1.0)))
    for ax in (top, bottom):
        ax.axvspan(*BARRIER, color="0.9", zorder=0)
    top.plot(hist_phi, hist_f, "o", ms=4, mfc="white", mec=MD_COLOR, mew=1.0, zorder=3, label="MD histogram")
    top.plot(centres, marginal(md_f), "-", lw=2.2, color=MD_COLOR, label="MD, force-matched network")
    top.plot(centres, marginal(metad_f), "--", lw=2.2, color=METAD_COLOR, label="Metadynamics")
    top.set_ylim(0, 14)
    top.set_ylabel(r"$\beta F(\phi)$", fontsize=FONT["label"])
    top.legend(loc="upper left", frameon=False, fontsize=FONT["legend"])
    top.text(0.0, 2.6, "about 20 MD\ncrossings\nin 500 ns", ha="center", va="top", fontsize=FONT["note"])

    bottom.plot(centres, md_a_phi, "-", lw=2.2, color=MD_COLOR, label=r"MD, fitted $a(z)$")
    bottom.plot(centres, metad_a_phi, "--", lw=2.2, color=METAD_COLOR, label=r"Metadynamics, fitted $a(z)$")
    bottom.axhline(md_a0, color=MD_COLOR, lw=1.0, ls=":", label=r"MD, constant $a_0$")
    bottom.set_ylabel(r"$\langle a_{\phi\phi}\rangle_\psi$", fontsize=FONT["label"])
    bottom.set_xlabel(r"$\phi$", fontsize=FONT["label"])
    bottom.legend(loc="upper left", frameon=False, fontsize=FONT["legend"])
    bottom.set_xlim(-np.pi, np.pi)
    bottom.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi],
                      [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    for ax in (top, bottom):
        ax.tick_params(labelsize=FONT["tick"])
        ax.grid(alpha=0.2)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    plt.close(fig)

    barrier = np.abs(centres) < BARRIER[1]
    report = dict(barrier_md=float(marginal(md_f)[barrier].max()),
                  barrier_metad=float(marginal(metad_f)[barrier].max()),
                  a_phiphi_barrier_md=float(md_a_phi[barrier].mean()),
                  a_phiphi_barrier_metad=float(metad_a_phi[barrier].mean()),
                  a_phiphi_md_a0=float(md_a0))
    print(json.dumps(report, indent=1))
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
