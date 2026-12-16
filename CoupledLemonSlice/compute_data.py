"""Compute coupled LemonSlice free energies and relaxation spectra."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from CoupledLemonSlice.potential import CoupledLemonSliceMDPotential
from run_report import (
    add_refresh_arguments, apply_refresh, computing, data_saved, needs_update,
    refresh_requested, status, summary,
)

EPSILON = 4.0
BETAS = np.array([0.5, 1.0, 2.0])
TARGET_BETA = 2.0
SOURCE_BETA = 0.5
PHI_LIMIT = 2.75
PHI_GRID = np.linspace(-np.pi + 1e-3, np.pi - 1e-3, 900)
FEM_CONFIG = {
    "domain": (-2.5, 2.5, -2.5, 2.5), "mesh_width": 0.05, "n_modes": 8,
}
SAMPLING_CONFIG = {
    "sampling_mode": "single_trajectory", "n_walkers": 1,
    "langevin_dt": 6e-4, "langevin_steps": 600_000,
    "burn_in": 20_000, "thin": 20, "desired_sample_count": 20_000,
    "box_L": 2.8, "grad_clip": 250.0, "energy_clip": 45.0,
}
DIRECT_SEED = 20260611
REWEIGHTED_SEED = 20260612
REWEIGHTED_SAMPLE_COUNT = 10_000
FORCE_MATCHING_CONFIG = {
    "width": 256, "depth": 5, "n_fourier_frequencies": 4,
    "epochs": 180, "batch_size": 2048, "learning_rate": 1.5e-3,
    "weight_decay": 1e-6, "validation_fraction": 0.20,
    "gradient_clip": 10.0, "smoothness_penalty": 2e-5,
}
DMC_CONFIG = {
    "n_walkers": 10_000, "time_step": 5e-4, "max_time": 3.0,
    "eref_smoothing": 0.05, "pop_control_gamma": 0.05,
    "branch_exponent_clip": 20.0, "seed": 20260712,
    "n_basis_centers": 44, "basis_sigma": 0.24, "n_gedmd_modes": 6,
    "quantum_potential_mode": "tabulated", "quantum_grid_points": 32_769,
}
MODEL_LABELS = ("direct-low-temperature", "high-temperature-reweighted")

# Stages for --refresh. The FEM reference is not one of them: it needs the FEM
# environment and is rebuilt only by compute_data.py --fem-only --refresh-data.
REFRESH_STAGES = ("landscape", "samples", "models", "profiles", "spectrum")
REFRESH_DATA_STAGES = ("landscape", "profiles", "spectrum")  # --refresh-data
RETRAIN_STAGES = ("models", "profiles", "spectrum")  # --retrain


def metadata_array(**extra):
    """Record the parameters alongside numerical arrays."""
    return np.array(json.dumps({
        "epsilon": EPSILON, "betas": BETAS.tolist(),
        "target_beta": TARGET_BETA, "source_beta": SOURCE_BETA,
        "phi_limit": PHI_LIMIT, "fem": FEM_CONFIG, "sampling": SAMPLING_CONFIG,
        "force_matching": FORCE_MATCHING_CONFIG, "dmc": DMC_CONFIG,
        "direct_seed": DIRECT_SEED, "reweighted_seed": REWEIGHTED_SEED,
        "reweighted_sample_count": REWEIGHTED_SAMPLE_COUNT,
        **extra,
    }))


def add_coupled_refresh_arguments(parser, extra_stages=()):
    """Add --refresh, --refresh-data, and --retrain for coupled LemonSlice."""
    add_refresh_arguments(
        parser, REFRESH_STAGES + extra_stages,
        refresh_data=REFRESH_DATA_STAGES + extra_stages,
    )
    parser.add_argument(
        "--retrain", action="store_true",
        help=f"Same as --refresh {','.join(RETRAIN_STAGES + extra_stages)}.",
    )


def apply_coupled_refresh(parser, args, extra_stages=()):
    """Validate the requested stages and print the start lines."""
    if args.retrain:
        args.refresh = ",".join(
            part for part in (args.refresh, *RETRAIN_STAGES, *extra_stages) if part
        )
    return apply_refresh(parser, args, REFRESH_STAGES + extra_stages)


def require_torch(what):
    """Import PyTorch, or explain how to run when computing ``what`` needs it."""
    try:
        import torch
    except ImportError:
        raise SystemExit(
            f"Computing {what} needs PyTorch. Run with: "
            f"uv run --locked --extra coupled python {_command()}"
        ) from None
    torch.set_num_threads(4)
    return torch


def _command():
    """The current script and options, to repeat in an error message."""
    return " ".join([os.path.relpath(sys.argv[0]), *sys.argv[1:]])


def prepare_fem(data_dir, refresh=False):
    """Build the full two-dimensional FEM reference.

    ``refresh`` may be a string giving the reason for rebuilding.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "fem_reference.npz"
    if not needs_update(path, None, force=refresh):
        return
    try:
        import dolfinx  # noqa: F401
    except ImportError:
        raise SystemExit(
            f"Computing {path.name} needs DOLFINx from the FEM environment. Run with: "
            'micromamba run --prefix "$PWD/.fem-env" python '
            "CoupledLemonSlice/compute_data.py --fem-only"
            + (" --refresh-data" if refresh else "")
        ) from None
    from CoupledLemonSlice.fem import compute_fem_reference

    potential = CoupledLemonSliceMDPotential(beta=TARGET_BETA, epsilon=EPSILON)
    reference = compute_fem_reference(
        potential, beta=TARGET_BETA, epsilon=EPSILON, **FEM_CONFIG
    )
    A, G = reference.stiffness_matrix, reference.mass_matrix
    residuals = []
    matrix_scale = max(np.linalg.norm(A.data), np.linalg.norm(G.data), 1.0)
    for rate, vector in zip(reference.eigenvalues, reference.eigenvectors.T):
        scale = max(
            np.linalg.norm(A @ vector) + abs(rate) * np.linalg.norm(G @ vector),
            matrix_scale * np.linalg.norm(vector),
        )
        residuals.append(np.linalg.norm(A @ vector - rate * (G @ vector)) / scale)
    rates = reference.eigenvalues
    if abs(rates[0]) > 1e-7 or np.any(rates[1:] <= 0) or max(residuals) > 1e-5:
        raise ValueError(f"Unreliable FEM spectrum: {rates}; residuals: {residuals}")
    np.savez_compressed(
        path, rates=rates, residuals=residuals,
        metadata=metadata_array(potential_shift=reference.potential_shift),
    )
    data_saved(path)
    print(f"FEM rates: {rates}", flush=True)


def array_digest(values):
    """Hash the values, shape, and dtype of a training array."""
    if values is None:
        return None
    array = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.blake2b(digest_size=16)
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def train_or_load_model(data, config, label, directory, retrain=False):
    """Reuse a model only when its training data and configuration match."""
    import torch
    from CoupledLemonSlice.force_matching.coupled_lemon_slice import (
        build_coupled_lemon_slice_angle_model,
        train_coupled_lemon_slice_angle_model,
    )
    from CoupledLemonSlice.force_matching.scalar_force_matching import (
        split_scalar_force_matching_data,
    )

    metadata = {
        "cache_version": 1, "label": label, "config": asdict(config),
        "low_temperature_beta": TARGET_BETA,
        "high_temperature_beta": SOURCE_BETA if label == "high-temperature-reweighted" else None,
        "epsilon": EPSILON,
        "data": {
            "coordinates": array_digest(data.coordinates),
            "target_forces": array_digest(data.target_forces),
            "sample_weights": array_digest(data.sample_weights),
            "sample_count": int(np.asarray(data.coordinates).shape[0]),
        },
    }
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    key = hashlib.blake2b(encoded, digest_size=16).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{label}-{key}.pt"
    device = torch.device("cpu")
    if not needs_update(path, "models", force=retrain):
        payload = torch.load(path, map_location=device, weights_only=True)
        if payload["cache_key"] != key or payload["metadata"] != metadata:
            raise ValueError(f"Model metadata does not match its training inputs: {path}")
        split = split_scalar_force_matching_data(
            data, validation_fraction=config.validation_fraction, seed=config.random_seed
        )
        model = build_coupled_lemon_slice_angle_model(split.train_coordinates, config, device)
        model.load_state_dict(payload["state_dict"])
        return model, key
    torch.manual_seed(config.random_seed)
    result = train_coupled_lemon_slice_angle_model(data, config, device=device)
    torch.save({
        "cache_key": key, "metadata": metadata,
        "state_dict": {name: tensor.detach().cpu() for name, tensor in result.model.state_dict().items()},
        "history": result.history, "best_validation_mse": result.best_validation_mse,
    }, path)
    data_saved(path)
    return result.model, key


def saved_model_paths(data_dir, path):
    """Return the model checkpoints recorded in a saved file's metadata."""
    if not path.exists():
        return ()
    with np.load(path, allow_pickle=False) as saved:
        keys = json.loads(str(saved["metadata"])).get("model_keys", ())
    return tuple(
        data_dir / "models" / f"{label}-{key}.pt" for label, key in zip(MODEL_LABELS, keys)
    )


def prepare_data(data_dir, refresh=False, retrain=False):
    """Prepare landscape, learned profiles, and DMC-gEDMD numerical inputs.

    Each file is reused unless it is missing or its stage was requested with
    --refresh. ``refresh`` forces the landscape, profiles, and spectrum;
    ``retrain`` forces the models, profiles, and spectrum. Samples and models
    are loaded only when a file that needs them is computed.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    potential = CoupledLemonSliceMDPotential(beta=TARGET_BETA, epsilon=EPSILON)
    landscape_path = data_dir / "potential_free_energy.npz"
    fem_path = data_dir / "fem_reference.npz"
    profiles_path = data_dir / "free_energy_quantum_potential.npz"
    spectrum_path = data_dir / "spectrum.npz"
    if needs_update(landscape_path, "landscape", force=refresh):
        prepare_landscape(landscape_path, potential)

    def due(path, stage, force):
        return refresh_requested(stage) or force or not path.exists()

    force = refresh or retrain
    spectrum_due = due(spectrum_path, "spectrum", force)
    if fem_path.exists() or spectrum_due:
        prepare_fem(data_dir)
    inputs = None
    if (
        spectrum_due or due(profiles_path, "profiles", force)
        or refresh_requested("samples") or refresh_requested("models") or retrain
    ):
        inputs = prepare_learning_inputs(data_dir, potential, retrain)

    def model_paths(path):
        return inputs["model_paths"] if inputs else saved_model_paths(data_dir, path)

    if needs_update(
        profiles_path, "profiles", force=force,
        depends_on=(landscape_path, *model_paths(profiles_path)),
    ):
        prepare_profiles(profiles_path, landscape_path, inputs)
    if needs_update(
        spectrum_path, "spectrum", force=force,
        depends_on=(fem_path, *model_paths(spectrum_path)),
    ):
        prepare_spectrum(data_dir, spectrum_path, fem_path, inputs)


def prepare_landscape(path, potential):
    """Save the 2D potential and angular free energies and densities."""
    require_torch(path.name)
    from CoupledLemonSlice import angular

    phi = PHI_GRID
    free_energies = np.array([
        angular.angular_free_energy_numerical(phi, beta, epsilon=EPSILON) for beta in BETAS
    ])
    shifted = free_energies - free_energies.min(axis=1, keepdims=True)
    densities = np.array([
        angular.normalize_density_on_grid(np.exp(-beta * values), phi)
        for beta, values in zip(BETAS, shifted)
    ])
    x = np.linspace(-2.6, 2.6, 420)
    X, Y = np.meshgrid(x, x)
    np.savez_compressed(
        path, x=x, y=x, potential=potential.potential(X, Y),
        phi=phi, betas=BETAS, free_energies=free_energies,
        shifted_free_energies=shifted, densities=densities, metadata=metadata_array(),
    )
    data_saved(path)


def prepare_learning_inputs(data_dir, potential, retrain=False):
    """Load or compute the samples and both models, and fit angular diffusion."""
    require_torch("the profiles and spectrum (or their samples and models)")
    from CoupledLemonSlice import angular
    from CoupledLemonSlice.sampling import sample_stationary_coupled_lemon
    from CoupledLemonSlice.force_matching.coupled_lemon_slice import (
        CoupledLemonSliceForceMatchingConfig,
        prepare_coupled_lemon_slice_angular_data,
    )

    phi = PHI_GRID
    low_xy = sample_stationary_coupled_lemon(
        output_dir=data_dir / "stationary", beta=TARGET_BETA, epsilon=EPSILON,
        seed=DIRECT_SEED, **SAMPLING_CONFIG,
    )
    high_pool = sample_stationary_coupled_lemon(
        output_dir=data_dir / "stationary", beta=SOURCE_BETA, epsilon=EPSILON,
        seed=REWEIGHTED_SEED, **SAMPLING_CONFIG,
    )
    permutation = np.random.default_rng(REWEIGHTED_SEED).choice(
        len(high_pool), size=len(high_pool), replace=False
    )
    high_xy = high_pool[permutation[:REWEIGHTED_SAMPLE_COUNT]]

    def reweight(xy):
        log_weights = -(TARGET_BETA - SOURCE_BETA) * potential.potential(xy)
        weights = np.exp(log_weights - np.nanmax(log_weights))
        return weights / np.nanmean(weights)

    high_weights = reweight(high_xy)
    configs = [
        CoupledLemonSliceForceMatchingConfig(**FORCE_MATCHING_CONFIG, random_seed=seed)
        for seed in (DIRECT_SEED, REWEIGHTED_SEED)
    ]
    low_data = prepare_coupled_lemon_slice_angular_data(
        low_xy, potential, max_samples=SAMPLING_CONFIG["desired_sample_count"],
        singularity_margin=0.04, seed=DIRECT_SEED,
    )
    high_data = prepare_coupled_lemon_slice_angular_data(
        high_pool, potential, sample_weights=reweight(high_pool),
        max_samples=SAMPLING_CONFIG["desired_sample_count"],
        singularity_margin=0.04, seed=REWEIGHTED_SEED,
    )
    high_data = type(high_data)(
        coordinates=high_data.coordinates[:REWEIGHTED_SAMPLE_COUNT],
        target_forces=high_data.target_forces[:REWEIGHTED_SAMPLE_COUNT],
        sample_weights=high_data.sample_weights[:REWEIGHTED_SAMPLE_COUNT],
    )
    models, model_keys = [], []
    for data, config, label in zip((low_data, high_data), configs, MODEL_LABELS):
        model, key = train_or_load_model(data, config, label, data_dir / "models", retrain)
        models.append(model)
        model_keys.append(key)

    diffusions, coefficients = [], []
    for xy, weights in zip((low_xy, high_xy), (None, high_weights)):
        angles, targets, valid = angular.angular_diffusion_targets_from_xy(xy)
        a, coeffs, _ = angular.weighted_periodic_least_squares(
            angles, targets, phi, weights=None if weights is None else weights[valid],
            max_frequency=10,
        )
        diffusions.append(a)
        coefficients.append(coeffs)
    return {
        "models": models, "model_keys": model_keys,
        "model_paths": tuple(
            data_dir / "models" / f"{label}-{key}.pt"
            for label, key in zip(MODEL_LABELS, model_keys)
        ),
        "diffusions": diffusions, "coefficients": coefficients,
    }


def prepare_profiles(path, landscape_path, inputs):
    """Save learned and quadrature free energies and quantum potentials."""
    torch = require_torch(path.name)
    from CoupledLemonSlice import angular
    from CoupledLemonSlice.force_matching.coupled_lemon_slice import (
        evaluate_angular_force_matching_diagnostics,
    )

    phi = PHI_GRID
    mask = np.abs(phi) <= PHI_LIMIT
    with np.load(landscape_path, allow_pickle=False) as saved:
        target_index = np.flatnonzero(np.isclose(saved["betas"], TARGET_BETA))[0]
        reference_A = saved["free_energies"][target_index]
        reference_density = saved["densities"][target_index]
    reference_a = angular.angular_diffusion_factor_quadrature(phi, TARGET_BETA, epsilon=EPSILON)
    diagnostics, free_energies, quantum_potentials = [], [], []
    for model, a, coeffs in zip(inputs["models"], inputs["diffusions"], inputs["coefficients"]):
        diagnostic = evaluate_angular_force_matching_diagnostics(
            model, phi_grid=phi, A_ref=reference_A, rho_ref=reference_density,
            beta=TARGET_BETA, interior_limit=PHI_LIMIT,
        )
        diagnostics.append(diagnostic)
        _, dA, d2A = angular.neural_free_energy_and_derivatives(model, phi)
        quantum = angular.coarse_grained_quantum_potential_1d(
            dA, d2A, a, angular.fitted_diffusion_derivative(phi, coeffs), beta=TARGET_BETA
        )
        free_energies.append(diagnostic.A_pred_shift)
        quantum_potentials.append(angular.shifted_on_mask(quantum, mask))
    dA = np.gradient(reference_A, phi, edge_order=2)
    reference_quantum = angular.coarse_grained_quantum_potential_1d(
        dA, np.gradient(dA, phi, edge_order=2), reference_a,
        np.gradient(reference_a, phi, edge_order=2), beta=TARGET_BETA,
    )
    np.savez_compressed(
        path, phi=phi, mask=mask, beta=TARGET_BETA,
        reference_free_energy=reference_A - reference_A.min(),
        learned_free_energies=free_energies,
        reference_quantum_potential=angular.shifted_on_mask(reference_quantum, mask),
        learned_quantum_potentials=quantum_potentials,
        diffusion_coefficients=inputs["coefficients"], reference_diffusion=reference_a,
        free_energy_rmse=[d.free_energy_rmse for d in diagnostics],
        metadata=metadata_array(model_keys=inputs["model_keys"], torch_version=torch.__version__),
    )
    data_saved(path)


def prepare_spectrum(data_dir, path, fem_path, inputs):
    """Run DMC with both learned models and save the gEDMD spectra."""
    torch = require_torch(path.name)
    from CoupledLemonSlice import angular

    with np.load(fem_path, allow_pickle=False) as saved:
        fem_rates = saved["rates"]
    basis = angular.build_angular_gaussian_basis(
        PHI_LIMIT, DMC_CONFIG["n_basis_centers"], DMC_CONFIG["basis_sigma"]
    )
    spectra, ess, table_errors = [], [], []
    for index, (model, coeffs, label) in enumerate(
        zip(inputs["models"], inputs["coefficients"], MODEL_LABELS)
    ):
        coarse = angular.build_angular_coarse_model(
            model, coeffs, beta=TARGET_BETA,
            quantum_potential_mode=DMC_CONFIG["quantum_potential_mode"],
            quantum_grid_points=DMC_CONFIG["quantum_grid_points"],
        )
        config = {**DMC_CONFIG, "seed": DMC_CONFIG["seed"] + 10_000 * index}
        run_path = data_dir / f"dmc_{label}.npz"
        computing(
            run_path,
            f"{label} DMC for {path.name}: {config['n_walkers']} walkers, "
            f"{config['max_time']:g} time units",
        )
        run = angular.run_angular_dmc(coarse, beta=TARGET_BETA, angle_limit=PHI_LIMIT, config=config)
        weights = angular.normalized_dmc_to_boltzmann_weights(
            run["samples"], coarse["free_energy"], beta=TARGET_BETA
        )
        rates = angular.gedmd_rates_with_diffusion(
            run["samples"], weights, coarse["diffusion"], beta=TARGET_BETA,
            basis=basis, n_modes=DMC_CONFIG["n_gedmd_modes"],
        )
        if np.any(~np.isfinite(rates)) or abs(rates[0]) > 1e-7 or np.any(rates[1:] <= 0):
            raise ValueError(f"Unreliable {label} gEDMD spectrum: {rates}")
        spectra.append(rates)
        ess.append(angular.importance_effective_sample_size(weights))
        table_errors.append(coarse["quantum_potential_table_error"])
        np.savez_compressed(run_path, **run, weights=weights)
        data_saved(run_path)
        if index == 1:
            status(f"constant-diffusion gEDMD control for {path.name}")
            constant_rates = angular.gedmd_rates_with_diffusion(
                run["samples"], weights, lambda values: np.ones(np.asarray(values).size),
                beta=TARGET_BETA, basis=basis, n_modes=DMC_CONFIG["n_gedmd_modes"],
            )
        print(f"{label} rates: {rates}; reweighting ESS: {ess[-1]:.0f}", flush=True)
    np.savez_compressed(
        path, fem_rates=fem_rates, learned_rates=spectra,
        constant_diffusion_rates=constant_rates, beta=TARGET_BETA, tau=DMC_CONFIG["max_time"],
        ess=ess, quantum_table_errors=table_errors,
        metadata=metadata_array(model_keys=inputs["model_keys"], torch_version=torch.__version__),
    )
    data_saved(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_coupled_refresh_arguments(parser)
    parser.add_argument(
        "--fem-only", action="store_true",
        help="Compute only the 2D FEM reference (FEM environment); "
        "add --refresh-data to rebuild an existing one.",
    )
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent / "data"
    if args.fem_only:
        if args.refresh or args.retrain:
            parser.error("--fem-only accepts only --refresh-data")
        prepare_fem(directory, refresh="forced by --refresh-data" if args.refresh_data else False)
        summary("CoupledLemonSlice FEM reference")
        return
    apply_coupled_refresh(parser, args)
    prepare_data(directory)
    summary("CoupledLemonSlice data")


if __name__ == "__main__":
    main()
