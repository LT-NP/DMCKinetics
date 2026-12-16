"""Alanine dipeptide from the 500 ns MD: free energy, diffusion, quantum potentials, FEM.

Pipeline (``prepare``), each step reusing saved output unless refreshed:

1. ``preprocessing.py``: dihedrals, coarse forces and diffusion tensors that
   respect the MD's X-H bond constraints (data/trajectory.npz).
2. ``validate_forces.py`` (and ``validate_constraints.py``): model-free checks
   of those forces. Stops on failure.
3. ``train.py``: the force-matching network; then ``validate_model.py`` gates
   it against the MD. Stops on failure.
4. ``compute_results``: Fourier diffusion fit, quantum potentials, a short
   4,000-step DMC and RFF gEDMD (data/<tensor>/results.npz).
5. FEM references for the fitted tensor (``plot_spectrum_with_fem.py``) and for
   the constant trajectory-averaged tensor.

Steps 4-5 use the constraint-projected diffusion tensor by default; pass
``--tensor unconstrained`` for the original ``J M^-1 J^T``. The long plain-DMC
run of this model is ``long_dmc.py``.
"""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from py_molkin.models.basis_sets import PolynomialBasis, RandomFourierFeatures
from py_molkin.models.basis_sets.random_fourier_features import PeriodicGaussianSampler

from AlanineDipeptide.diffusion import ConstantDiffusion, estimate_diffusion, fit_fourier_diffusion
from AlanineDipeptide.quantum import (
    DMCFields,
    PeriodicDMC,
    boltzmann_weights,
    constant_quantum_potential,
    effective_sample_size,
    energy_derivatives,
    energy_values,
    gedmd_spectrum,
    quantum_potential,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
MD_DIR = DATA_DIR / "md"

TEMPERATURE_K = 300.0
QUANTUM_BETA = 1.0
GRID_BINS = 50  # (phi, psi) grid for the binned tensor and quantum potentials.
DIFFUSION_CONFIG = {"order": 6, "ridge": 1.0e-5}
DERIVATIVE_CHUNK_SIZE = 4096
DMC_CONFIG = {
    "n_walkers": 5_000, "n_steps": 4_000, "time_step_normalized": 5.0e-4,
    "field_grid_size": 192, "seed": 20260730, "pop_control_gamma": 0.05,
    "eref_smoothing": 0.05, "branch_exponent_clip": 20.0,
    "field_interpolation": "cubic",
}
GEDMD_CONFIG = {
    "n_rff": 96, "length_scale": 0.5, "frequency_seed": 31415,
    "phase_seed": 27182, "n_modes": 8, "tolerance": 1.0e-6, "batch_size": 4096,
}
FORCE_MATCHING_CONFIG = {
    "seed": 0, "validation_fraction": 0.1, "width": 256, "depth": 5,
    "n_fourier_frequencies": 5, "batch_size": 8192, "epochs": 320,
    "learning_rate": 8e-4, "min_lr_factor": 0.01, "plateau_factor": 0.5,
    "plateau_patience": 10, "weight_decay": 1e-6, "gradient_clip": 5.0,
    "patience": 100, "early_stop_min_delta": 5e-7, "sampler_bins": 60,
    "sampler_alpha": 0.5, "penalty_warmup_epochs": 40, "prerun_batches": 8,
    "prerun_batch_size": 2048, "target_laplacian_fraction": 0.05,
    "target_hessian_fraction": 0.01, "max_laplacian_penalty": 1e-3,
    "max_hessian_penalty": 1e-4,
}


def settings_array():
    """Record the parameters alongside numerical arrays."""
    return np.array(json.dumps({
        "temperature_k": TEMPERATURE_K, "quantum_beta": QUANTUM_BETA,
        "grid_bins": GRID_BINS, "diffusion": DIFFUSION_CONFIG,
        "dmc": DMC_CONFIG, "gedmd": GEDMD_CONFIG,
        "force_matching": FORCE_MATCHING_CONFIG,
    }))


def gedmd_basis():
    """96 periodic random Fourier features plus a constant."""
    sampler = PeriodicGaussianSampler(length_scale=GEDMD_CONFIG["length_scale"], period=2.0 * np.pi)
    frequencies = sampler.sample(
        GEDMD_CONFIG["n_rff"], 2, rng=np.random.default_rng(GEDMD_CONFIG["frequency_seed"])
    )
    return RandomFourierFeatures(
        omega=frequencies, real=True, seed=GEDMD_CONFIG["phase_seed"], autodiff=False
    ) + PolynomialBasis(d=2, degree=0)


def load_trajectory(path):
    """Dihedrals (2, n) and per-frame diffusion tensors (n, 2, 2)."""
    with np.load(path, allow_pickle=False) as saved:
        dihedrals = saved["dihedrals"]
        tensors = np.moveaxis(saved["sig_traj"].reshape(2, 2, -1), -1, 0)
    return dihedrals, tensors


def landscape(phi, psi, grid_energy, support, diffusion_grid):
    """Histogram and neural free energies, shifted to zero, and the binned tensor."""
    density = np.histogram2d(phi, psi, bins=GRID_BINS, range=[[-np.pi, np.pi], [-np.pi, np.pi]],
                             density=True)[0].T
    empirical = -np.log(np.maximum(density, 1e-12))
    empirical -= np.min(empirical[support])
    empirical[~support] = np.nan
    neural = np.asarray(grid_energy, dtype=float).reshape(support.shape)
    return {
        "free_energy_empirical": empirical,
        "free_energy_neural": neural - np.min(neural[support]),
        "diffusion_tensor_binned": diffusion_grid.tensor,
    }


def compute_results(variant_dir):
    """Diffusion fit, quantum potentials, DMC, and gEDMD for one variant."""
    from AlanineDipeptide.force_matching.model import load_energy_model

    dihedrals, tensors = load_trajectory(variant_dir / "trajectory.npz")
    phi, psi = dihedrals[0], dihedrals[1]
    mean_tensor = tensors.mean(axis=0)
    scale = 0.5 * float(np.trace(mean_tensor))

    counts, edges, _ = np.histogram2d(phi, psi, bins=GRID_BINS, range=[[-np.pi, np.pi], [-np.pi, np.pi]])
    centers = (edges[:-1] + edges[1:]) / 2.0
    support = counts.T >= 1
    grid_phi, grid_psi = np.meshgrid(centers, centers)
    points = np.column_stack((grid_phi.ravel(), grid_psi.ravel()))

    diffusion_grid = estimate_diffusion(phi, psi, tensors, bins=GRID_BINS)
    diffusion_model = fit_fourier_diffusion(diffusion_grid, **DIFFUSION_CONFIG)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    energy_model = load_energy_model(variant_dir / "energy_model.pt", device)
    derivatives = energy_derivatives(energy_model, points, chunk_size=DERIVATIVE_CHUNK_SIZE)
    shape = grid_phi.shape
    potential_tensor = quantum_potential(
        diffusion_model, points, derivatives, beta=QUANTUM_BETA, diffusion_scale=scale
    ).reshape(shape)
    potential_constant = constant_quantum_potential(
        mean_tensor, derivatives, beta=QUANTUM_BETA
    ).reshape(shape)

    print("Running DMC...", flush=True)
    time_step = DMC_CONFIG["time_step_normalized"] / scale
    fields = DMCFields(energy_model, diffusion_model, beta=QUANTUM_BETA,
                       grid_size=DMC_CONFIG["field_grid_size"], chunk_size=DERIVATIVE_CHUNK_SIZE,
                       interpolation=DMC_CONFIG["field_interpolation"])
    rng = np.random.default_rng(DMC_CONFIG["seed"])
    np.random.seed(DMC_CONFIG["seed"])
    initial = rng.uniform(-np.pi, np.pi, size=(DMC_CONFIG["n_walkers"], 2))
    dmc = PeriodicDMC(
        fields, n_walkers=DMC_CONFIG["n_walkers"], n_target=DMC_CONFIG["n_walkers"],
        time_step=time_step,
        # nextafter keeps the last step when n_steps * time_step rounds down.
        max_time=np.nextafter(DMC_CONFIG["n_steps"] * time_step, np.inf),
        reference_energy=float(np.mean(fields.potential_grid)),
        pop_control_gamma=DMC_CONFIG["pop_control_gamma"],
        eref_smoothing=DMC_CONFIG["eref_smoothing"],
        branch_exponent_clip=DMC_CONFIG["branch_exponent_clip"],
        branching_mode="fixed", resampling="systematic", verbosity="WARNING",
    )
    dmc.run(init_walkers=initial, verbose=False)
    walkers = np.asarray(dmc.walkers)

    print("Running gEDMD...", flush=True)
    basis = gedmd_basis()
    weights = boltzmann_weights(
        energy_values(energy_model, walkers, chunk_size=DERIVATIVE_CHUNK_SIZE), beta=QUANTUM_BETA
    )
    options = dict(beta=QUANTUM_BETA, n_modes=GEDMD_CONFIG["n_modes"],
                   tolerance=GEDMD_CONFIG["tolerance"], batch_size=GEDMD_CONFIG["batch_size"])
    tensor_rates, tensor_times, rank = gedmd_spectrum(basis, walkers, weights, diffusion_model, **options)
    constant_rates, constant_times, _ = gedmd_spectrum(
        basis, walkers, weights, ConstantDiffusion(mean_tensor), **options
    )
    for mode, (a, b) in enumerate(zip(tensor_rates, constant_rates)):
        print(f"mode {mode}: lambda a(z) = {a:.7g}, constant a = {b:.7g}")

    np.savez_compressed(
        variant_dir / "results.npz",
        phi=centers, psi=centers, support=support,
        quantum_potential_tensor=potential_tensor,
        quantum_potential_constant=potential_constant,
        tensor_rates=tensor_rates, tensor_timescales=tensor_times,
        constant_rates=constant_rates, constant_timescales=constant_times,
        effective_sample_size=effective_sample_size(weights), mass_rank=rank,
        **landscape(phi, psi, derivatives.energy, support, diffusion_grid),
        settings=settings_array(),
    )
    print(f"Saved {variant_dir / 'results.npz'}", flush=True)

DATA = DATA_DIR
TENSORS = {"constrained": "sig_traj", "unconstrained": "sig_traj_unconstrained"}
FEM_SLOW_MODE_TOLERANCE = 0.03  # relative change of lambda_1-3 between the 48 and 72 meshes


def stop_on_failures(report_file, label):
    if json.loads(Path(report_file).read_text())["failures"]:
        raise SystemExit(f"{label} failed (see {report_file}); stopping.")


def variant_directory(tensor):
    """data/<tensor>/ with the trajectory keys compute_results reads and a link to the model."""
    directory = DATA / tensor
    directory.mkdir(parents=True, exist_ok=True)
    trajectory = directory / "trajectory.npz"
    source = DATA / "trajectory.npz"
    if not trajectory.exists() or trajectory.stat().st_mtime < source.stat().st_mtime:
        with np.load(source, allow_pickle=False) as saved:
            np.savez_compressed(trajectory, dihedrals=saved["dihedrals"], sig_traj=saved[TENSORS[tensor]],
                                forces_cg_ref=saved["forces_cg_ref"])
    link = directory / "energy_model.pt"
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink(os.path.relpath(DATA / "energy_model.pt", directory), link)
    return directory


def constant_fem(directory, results, refresh=False):
    """FEM reference for the trajectory-averaged constant tensor."""
    from AlanineDipeptide.force_matching.model import load_energy_model
    from AlanineDipeptide.plot_spectrum_with_fem import FEM_MESHES, FEM_TOLERANCE
    from periodic_fem import estimate_periodic_fem_spectrum

    output = directory / "fem_constant.npz"
    if output.exists() and not refresh:
        return dict(np.load(output))
    settings = json.loads(str(results["settings"]))
    _, tensors = load_trajectory(directory / "trajectory.npz")
    diffusion = ConstantDiffusion(tensors.mean(axis=0))
    energy = load_energy_model(directory / "energy_model.pt", torch.device("cpu"))
    rates = []
    for mesh in FEM_MESHES:
        print(f"Computing constant-tensor FEM reference on {mesh} x {mesh} mesh.", flush=True)
        ref = estimate_periodic_fem_spectrum(energy, diffusion, beta=settings["quantum_beta"],
                                             diffusion_scale=1.0, mesh_size=mesh,
                                             n_modes=len(results["tensor_rates"]),
                                             eigen_tolerance=FEM_TOLERANCE)
        assert np.max(ref.diagnostics.eigenpair_residuals) < 1e-7
        assert ref.diagnostics.constant_mode_defect < 1e-10
        rates.append(ref.normalized_eigenvalues)
    saved = dict(rates=rates[-1], refinement=np.abs(rates[-1][1:] / rates[-2][1:] - 1),
                 tensor=diffusion.tensor, meshes=FEM_MESHES)
    np.savez_compressed(output, **saved)
    return saved


def prepare(*, tensor="constrained", refresh=False, retrain=False, from_raw=False):
    trajectory = DATA / "trajectory.npz"
    if from_raw:
        refresh = retrain = True
    if from_raw or not trajectory.exists():
        from AlanineDipeptide.preprocessing import preprocess
        preprocess(trajectory)
    report = DATA / "force_validation.json"
    if from_raw or not report.exists() or report.stat().st_mtime < trajectory.stat().st_mtime:
        from AlanineDipeptide.validate_forces import validate as validate_forces
        validate_forces(trajectory)
    stop_on_failures(report, "Force validation")
    constraints = DATA / "constraint_validation.json"
    if constraints.exists():
        stop_on_failures(constraints, "Constraint validation")

    model = DATA / "energy_model.pt"
    validation = DATA / "model_validation.json"
    if retrain or not model.exists():
        from AlanineDipeptide.train import train
        train(trajectory, model)
    if retrain or not validation.exists() or validation.stat().st_mtime < model.stat().st_mtime:
        from AlanineDipeptide.validate_model import validate as validate_model
        validate_model(model, validation)
    stop_on_failures(validation, "Model validation")

    directory = variant_directory(tensor)
    results_file = directory / "results.npz"
    if refresh or retrain or not results_file.exists() or results_file.stat().st_mtime < model.stat().st_mtime:
        compute_results(directory)
    with np.load(results_file, allow_pickle=False) as saved:
        results = dict(saved)
    from AlanineDipeptide.plot_spectrum_with_fem import prepare_reference

    stale = refresh or retrain
    fem = prepare_reference(directory, results, refresh=stale)
    constant = constant_fem(directory, results, refresh=stale or not (directory / "fem_constant.npz").exists()
                            or (directory / "fem_constant.npz").stat().st_mtime < model.stat().st_mtime)
    print(f"FEM rates ({tensor} tensor), fitted:  {np.round(fem['rates'], 4)}")
    print(f"FEM rates ({tensor} tensor), constant: {np.round(constant['rates'], 4)}")
    for label, reference in (("fitted", fem), ("constant", constant)):
        change = np.asarray(reference["refinement"])[:3]
        print(f"FEM mesh 48 -> 72 change of lambda_1-3 ({label} tensor): {np.round(100 * change, 2)}%")
        if np.max(change) > FEM_SLOW_MODE_TOLERANCE:
            raise SystemExit(f"FEM slow modes not mesh-converged for the {label} tensor.")
    return results_file


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tensor", choices=tuple(TENSORS), default="constrained")
    parser.add_argument("--refresh-data", action="store_true", help="recompute results.npz and the FEM references")
    parser.add_argument("--retrain", action="store_true", help="train the network again")
    parser.add_argument("--from-raw", action="store_true", help="repeat preprocessing, training and FEM from the MD files")
    args = parser.parse_args()
    prepare(tensor=args.tensor, refresh=args.refresh_data, retrain=args.retrain, from_raw=args.from_raw)


if __name__ == "__main__":
    main()
