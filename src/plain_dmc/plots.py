"""Relaxation of the basin weight and the pooled spectrum for a plain-DMC run."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_relaxation(history, results, path):
    """Boltzmann phi>0 fraction per population against time, and the pooled spectrum vs FEM."""
    t = np.asarray(history["time"])
    boltz = np.asarray(history["boltzmann_phi_positive"])
    target = history["targets"]["boltzmann_phi_positive"]
    burn = history["settings"]["burn_in"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    for r in range(boltz.shape[1]):
        left.plot(t, boltz[:, r], lw=1, label=f"population {r + 1}")
    left.axhline(target, color="k", ls="--", lw=1, label="Boltzmann target")
    left.axvspan(burn, t[-1], color="0.9", zorder=0, label="pooled")
    left.set(xlabel="imaginary time", ylabel=r"Boltzmann-weighted fraction $\phi>0$")
    left.legend(fontsize=7)

    fem = results["fem_tensor_rates"]
    j = np.arange(1, 8)
    right.semilogy(j, fem[j], "ks", mfc="none", label="FEM")
    right.semilogy(j, results["tensor_rates"][j], "o", label="plain DMC, pooled")
    per = results["tensor_rates_window_replica"].reshape(-1, results["tensor_rates"].size)
    for row in per:
        right.semilogy(j, row[j], ".", color="C0", alpha=0.3)
    right.set(xlabel="mode $j$", ylabel=r"$\lambda_j$")
    right.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")
