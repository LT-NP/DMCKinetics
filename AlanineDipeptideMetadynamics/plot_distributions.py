"""MetaD sampling distribution next to the relaxed plain-DMC walkers.

Three histograms on the (phi, psi) torus, all drawn with the same logarithmic
density scale:

1. The frames of the 20 ns well-tempered metadynamics run (COLVAR_REWEIGHT).
   The bias flattens this distribution.
2. The final walkers of the long plain-DMC run (data/long_dmc/results.npz).
   They sample the ground state psi_0 = exp(-beta F / 2).
3. The same walkers reweighted by exp(-beta F / 2). They sample the Boltzmann
   distribution exp(-beta F).

White lines in panels 2 and 3 are contours of the exact densities from the
fitted MetaD free energy. Writes figures/long_dmc_distributions.pdf.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from AlanineDipeptideMetadynamics.dmc_fields import setup

BINS = 60
FONTS = dict(title=15, label=15, tick=13)


def wrap(angles):
    return (np.asarray(angles) + np.pi) % (2 * np.pi) - np.pi


def density(phi, psi, weights=None):
    counts, _, _ = np.histogram2d(
        wrap(phi), wrap(psi), bins=BINS, range=[[-np.pi, np.pi]] * 2, weights=weights
    )
    cell = (2 * np.pi / BINS) ** 2
    return counts / counts.sum() / cell


def main():
    colvar = np.loadtxt(DIRECTORY / "data/raw/COLVAR_REWEIGHT", comments="#")
    metad_phi, metad_psi = colvar[:, 1], colvar[:, 2]

    with np.load(DIRECTORY / "data/long_dmc/results.npz") as saved:
        walkers = saved["final_walkers"].reshape(-1, 2)
    context = setup("cubic")
    beta = float(context["beta"])
    # Chunked: the Fourier energy builds a feature matrix per point.
    energy = np.concatenate(
        [
            np.asarray(context["energy_fn"](walkers[i : i + 200_000]))
            for i in range(0, len(walkers), 200_000)
        ]
    )
    boltzmann_weights = np.exp(-0.5 * beta * (energy - energy.min()))

    centres = -np.pi + (np.arange(BINS) + 0.5) * 2 * np.pi / BINS
    P, Q = np.meshgrid(centres, centres, indexing="ij")
    exact = np.asarray(
        context["energy_fn"](np.column_stack((P.ravel(), Q.ravel())))
    ).reshape(P.shape)
    exact = beta * (exact - exact.min())
    cell = (2 * np.pi / BINS) ** 2

    def normalized(power):
        values = np.exp(-power * exact)
        return values / values.sum() / cell

    panels = [
        (density(metad_phi, metad_psi), None, "Metadynamics samples"),
        (
            density(walkers[:, 0], walkers[:, 1]),
            normalized(0.5),
            r"DMC walkers, $\psi_0\propto e^{-\beta F/2}$",
        ),
        (
            density(walkers[:, 0], walkers[:, 1], boltzmann_weights),
            normalized(1.0),
            r"Reweighted DMC walkers, $e^{-\beta F}$",
        ),
    ]
    vmax = max(p[0].max() for p in panels)
    norm = LogNorm(vmin=vmax * 1e-4, vmax=vmax)

    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(cmap(0.0))  # empty bins drawn like the colour floor
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), layout="constrained")
    edges = np.linspace(-np.pi, np.pi, BINS + 1)
    for ax, (values, reference, title) in zip(axes, panels):
        shown = np.where(values > 0, values, np.nan)
        image = ax.pcolormesh(
            edges, edges, shown.T, cmap=cmap, norm=norm, rasterized=True
        )
        if reference is not None:
            levels = vmax * np.logspace(-3, 0, 7)
            x = np.r_[centres[-1] - 2 * np.pi, centres, centres[0] + 2 * np.pi]
            ax.contour(
                x,
                x,
                np.pad(reference, 1, mode="wrap").T,
                levels=levels,
                colors="white",
                linewidths=0.7,
                alpha=0.8,
            )
        ax.set_title(title, fontsize=FONTS["title"])
        ticks, labels = [-np.pi, 0.0, np.pi], [r"$-\pi$", "0", r"$\pi$"]
        ax.set(xlim=(-np.pi, np.pi), ylim=(-np.pi, np.pi), aspect="equal")
        ax.set_xticks(ticks, labels)
        ax.set_yticks(ticks, labels)
        ax.set_xlabel(r"$\phi$", fontsize=FONTS["label"])
        ax.set_ylabel(r"$\psi$", fontsize=FONTS["label"])
        ax.tick_params(labelsize=FONTS["tick"])
    bar = fig.colorbar(image, ax=axes, shrink=0.85)
    bar.set_label(r"probability density", fontsize=FONTS["label"])
    bar.ax.tick_params(labelsize=FONTS["tick"])

    output = DIRECTORY / "figures/long_dmc_distributions.pdf"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=300)
    print(f"Saved {output}")

    # Numbers for the text: fraction of the torus each distribution covers, and
    # the positive-phi weight against its target.
    for values, reference, title in panels:
        covered = np.mean(values > vmax * 1e-4)
        positive = values[centres > 0].sum() / values.sum()
        line = f"{title.splitlines()[0]}: covers {100 * covered:.0f}% of bins above the colour floor; phi>0 weight {positive:.4f}"
        if reference is not None:
            line += f" (exact {reference[centres > 0].sum() / reference.sum():.4f})"
        print(line)


if __name__ == "__main__":
    main()
