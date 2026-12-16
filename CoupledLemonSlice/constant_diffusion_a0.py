"""Spectrum figure whose constant-diffusion control uses a_0 instead of one.

a_0 is the weighted sample mean of the local diffusion 1/r^2 over the
reweighted high-temperature samples, Eq. (constant-diffusion) in the paper.
The saved reweighted DMC walkers and weights are reused; only the gEDMD
diffusion of the control changes. Writes data/spectrum_a0.npz (stage a0) and
figures/eigenvalues_timescales_a0.pdf. Cached data is reused; use --refresh
STAGES to recompute. plot_figures.py also writes this figure.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from CoupledLemonSlice import compute_data as cd
from CoupledLemonSlice import plot_figures as pf
from CoupledLemonSlice.potential import CoupledLemonSliceMDPotential
from run_report import data_saved, needs_update, summary

TITLE = r"Eigenvalues and Relaxation Timescales (constant diffusion $a_0$)"
CONTROL_LABEL = r"high-temperature + constant diffusion $a_0$"


def constant_diffusion_a0(data_dir):
    """Return the weighted mean of 1/r^2 over the reweighted training samples."""
    from CoupledLemonSlice import angular
    from CoupledLemonSlice.sampling import sample_stationary_coupled_lemon

    potential = CoupledLemonSliceMDPotential(beta=cd.TARGET_BETA, epsilon=cd.EPSILON)
    high_pool = sample_stationary_coupled_lemon(
        output_dir=data_dir / "stationary", beta=cd.SOURCE_BETA, epsilon=cd.EPSILON,
        seed=cd.REWEIGHTED_SEED, **cd.SAMPLING_CONFIG,
    )
    permutation = np.random.default_rng(cd.REWEIGHTED_SEED).choice(
        len(high_pool), size=len(high_pool), replace=False
    )
    high_xy = high_pool[permutation[:cd.REWEIGHTED_SAMPLE_COUNT]]
    log_weights = -(cd.TARGET_BETA - cd.SOURCE_BETA) * potential.potential(high_xy)
    weights = np.exp(log_weights - np.nanmax(log_weights))
    _, targets, valid = angular.angular_diffusion_targets_from_xy(high_xy)
    return float(np.average(targets, weights=weights[valid]))


def prepare_spectrum(data_dir, refresh=False):
    """Return spectrum.npz with the a_0 control, cached in data/spectrum_a0.npz."""
    data_dir = Path(data_dir)
    path = data_dir / "spectrum_a0.npz"
    run_path = data_dir / "dmc_high-temperature-reweighted.npz"
    if not needs_update(path, "a0", force=refresh, depends_on=(run_path,)):
        with np.load(path, allow_pickle=False) as saved:
            return dict(saved)
    cd.require_torch(path.name)
    from CoupledLemonSlice import angular

    a0 = constant_diffusion_a0(data_dir)
    with np.load(run_path, allow_pickle=False) as run:
        samples, weights = run["samples"], run["weights"]
    basis = angular.build_angular_gaussian_basis(
        cd.PHI_LIMIT, cd.DMC_CONFIG["n_basis_centers"], cd.DMC_CONFIG["basis_sigma"]
    )
    constant_rates = angular.gedmd_rates_with_diffusion(
        samples, weights, lambda values: np.full(np.asarray(values).size, a0),
        beta=cd.TARGET_BETA, basis=basis, n_modes=cd.DMC_CONFIG["n_gedmd_modes"],
    )
    with np.load(data_dir / "spectrum.npz", allow_pickle=False) as saved:
        spectrum = dict(saved)
    metadata = json.loads(str(spectrum["metadata"]))
    metadata["constant_diffusion_a0"] = a0
    spectrum.update(
        constant_diffusion_rates=constant_rates, constant_diffusion_a0=a0,
        metadata=np.array(json.dumps(metadata)),
    )
    np.savez_compressed(path, **spectrum)
    data_saved(path)
    print(f"a_0 = {a0:.6g}; constant-diffusion rates: {constant_rates}", flush=True)
    return spectrum


def plot_spectrum_a0(spectrum, figure_dir):
    """Draw the spectrum figure with the a_0 control and save it with suffix _a0."""
    save_figure = pf.save_figure

    def save_relabelled(fig, figure_dir, name):
        title = fig.axes[0].title
        title.set_text(TITLE)
        for text in fig.legends[0].get_texts():
            if "constant diffusion" in text.get_text():
                text.set_text(CONTROL_LABEL)
        save_figure(fig, figure_dir, f"{name}_a0")

    pf.save_figure = save_relabelled
    try:
        with pf.plt.rc_context({"font.size": pf.FONT_SIZE}):
            pf.plot_eigenvalues_timescales(spectrum, figure_dir)
    finally:
        pf.save_figure = save_figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cd.add_coupled_refresh_arguments(parser, extra_stages=("a0",))
    args = parser.parse_args()
    cd.apply_coupled_refresh(parser, args, extra_stages=("a0",))
    directory = Path(__file__).resolve().parent
    cd.prepare_data(directory / "data")
    plot_spectrum_a0(prepare_spectrum(directory / "data"), directory / "figures")
    summary("CoupledLemonSlice (a_0 control)")


if __name__ == "__main__":
    main()
