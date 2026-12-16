"""Compute local metadynamics figure inputs; no KVN installation is used."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# Select the CPU before importing PyMolkin, which also imports JAX.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from AlanineDipeptideMetadynamics.config import (
    TEMPERATURE_K, QUANTUM_BETA, DMC_COMPARISON_WALKERS,
    DIFFUSION_FOURIER_CONFIG, GEDMD_CONFIG, FEM_CONFIG,
    build_alanine_gedmd_basis, alanine_spectrum_config_signature,
)
from AlanineDipeptideMetadynamics.loading import load_metadynamics_run
from AlanineDipeptideMetadynamics.energy import fit_periodic_free_energy
from AlanineDipeptideMetadynamics.projection import load_metadynamics_projection
from AlanineDipeptideMetadynamics.estimates import estimate_diffusion, estimate_free_energy
from AlanineDipeptideMetadynamics.diffusion_fit import fit_fourier_diffusion
from AlanineDipeptideMetadynamics.constant import ConstantDiffusion
from AlanineDipeptideMetadynamics.baseline import load_metadynamics_a0
from AlanineDipeptideMetadynamics.fields import build_periodic_dmc_fields_from_fourier_energy
from AlanineDipeptideMetadynamics.quantum import build_quantum_potentials
from AlanineDipeptideMetadynamics.dmc import PeriodicVariableDiffusionDMC
from periodic_gedmd import dmc_to_boltzmann_weights, estimate_periodic_gedmd_spectrum
from periodic_fem import estimate_periodic_fem_spectrum

# Numerical parameters; plotting parameters live in plot_figures.py.
ENERGY_CONFIG = dict(order=10, ridge=1e-6, gradient_weight=0.05)
PROJECTION_STRIDE = 10
PROJECTION_BATCH_SIZE = 8192
DIFFUSION_BINS = 50
DIFFUSION_MIN_COUNT = 2
OCCUPANCY_BINS = 100
FRAME_SPACING_PS = 0.2
DMC_STEPS = 4000
DMC_BASE_TIME_STEP = 5e-4
DMC_FIELD_GRID_SIZE = 192
DMC_FIELD_INTERPOLATION = "cubic"
DMC_SEED = 20260803
DIRECTORY = Path(__file__).resolve().parent


def prepare_data(*, refresh=False):
    """Reuse numerical snapshots, or rebuild the complete local pipeline."""
    output = DIRECTORY / 'data/results.npz'
    if output.exists() and not refresh:
        return output
    raw = DIRECTORY / 'data/raw'
    print('Loading local PLUMED surfaces and fitting the periodic free energy.', flush=True)
    run = load_metadynamics_run(raw, temperature_k=TEMPERATURE_K,
                                frame_spacing_ps=FRAME_SPACING_PS)
    energy = fit_periodic_free_energy(run.free_energy, temperature_k=TEMPERATURE_K,
                                     **ENERGY_CONFIG)
    print('Projecting the local XTC trajectory and fitting diffusion.', flush=True)
    projection = load_metadynamics_projection(raw, run.colvar, stride=PROJECTION_STRIDE,
                                              batch_size=PROJECTION_BATCH_SIZE)
    grid = estimate_diffusion(projection.phi, projection.psi, projection.diffusion_samples,
                              bins=DIFFUSION_BINS, min_count=DIFFUSION_MIN_COUNT)
    fitted = fit_fourier_diffusion(grid, **DIFFUSION_FOURIER_CONFIG)
    scale = 0.5 * float(np.trace(projection.mean_diffusion))
    points = run.free_energy.points
    target = run.free_energy.dimensionless(TEMPERATURE_K)
    prediction = energy.predict(points).reshape(target.shape)
    prediction -= prediction.min()
    quantum = build_quantum_potentials(fitted.model, points, energy.derivatives(points),
                                       beta=QUANTUM_BETA, diffusion_scale=scale)
    fields = build_periodic_dmc_fields_from_fourier_energy(
        energy, fitted.model, beta=QUANTUM_BETA, diffusion_scale=1.0,
        grid_size=DMC_FIELD_GRID_SIZE, interpolation=DMC_FIELD_INTERPOLATION)
    dt = DMC_BASE_TIME_STEP / scale
    print(f'DMC: {DMC_COMPARISON_WALKERS} walkers, {DMC_STEPS} steps.', flush=True)
    rng = np.random.default_rng(DMC_SEED)
    np.random.seed(DMC_SEED)
    dmc = PeriodicVariableDiffusionDMC(
        fields, n_walkers=DMC_COMPARISON_WALKERS, n_target=DMC_COMPARISON_WALKERS,
        time_step=dt, max_time=np.nextafter(DMC_STEPS * dt, np.inf),
        reference_energy=float(np.mean(fields.quantum_potential_grid)),
        pop_control_gamma=0.05, eref_smoothing=0.05, branch_exponent_clip=20.0,
        branching_mode='fixed', resampling='systematic', verbosity='WARNING')
    history = np.asarray(dmc.run(init_walkers=rng.uniform(-np.pi, np.pi,
                         (DMC_COMPARISON_WALKERS, 2)), verbose=False))
    assert dmc.n_steps == DMC_STEPS
    a0 = load_metadynamics_a0(projection=projection, stride=PROJECTION_STRIDE,
                              batch_size=PROJECTION_BATCH_SIZE, refresh=refresh)
    weights = dmc_to_boltzmann_weights(energy.predict(dmc.walkers), beta=QUANTUM_BETA)
    basis = build_alanine_gedmd_basis()
    biased = estimate_free_energy(run.colvar.phi, run.colvar.psi, bins=OCCUPANCY_BINS)
    snapshots = np.stack([s.dimensionless(TEMPERATURE_K) for s in run.free_energy_snapshots])
    saved = dict(phi=run.free_energy.phi, psi=run.free_energy.psi, fes=target,
                 energy_fit=prediction, energy_coefficients=energy.coefficients,
                 biased_occupancy=biased.free_energy, snapshots=snapshots,
                 snapshot_times_ns=run.snapshot_times_ps / 1000,
                 snapshot_rmse=np.sqrt(np.mean((snapshots-target)**2, axis=(1, 2))),
                 trajectory_time_ns=run.colvar.time_ps / 1000,
                 colvar_phi=run.colvar.phi, colvar_psi=run.colvar.psi,
                 final_bias=run.colvar.final_bias_kj_mol,
                 hills_time_ns=run.hills.time_ps / 1000, hills_height=run.hills.height_kj_mol,
                 diffusion_binned=grid.tensor, diffusion_fitted=fitted.tensor,
                 diffusion_coefficients=fitted.model.coefficients, diffusion_rmse=fitted.rmse,
                 diffusion_counts=grid.counts, angle_rmse=projection.angle_rmse,
                 diffusion_scale=scale, constant_diffusion_tensor=a0, quantum_identity=quantum.identity.reshape(target.shape),
                 quantum_diffusion=quantum.diffusion.reshape(target.shape),
                 walkers=dmc.walkers, weights=weights, reference_energy=history)
    for label, model in [('tensor', fitted.model), ('constant', ConstantDiffusion(a0))]:
        print(f'gEDMD and periodic SciPy FEM: {label}.', flush=True)
        spectrum = estimate_periodic_gedmd_spectrum(dmc.walkers, weights, model,
                    basis=basis, beta=QUANTUM_BETA, diffusion_scale=1.0, **GEDMD_CONFIG)
        saved[f'{label}_rates'] = spectrum.normalized_eigenvalues
        saved[f'{label}_timescales'] = spectrum.normalized_timescales
        saved[f'{label}_ess'] = spectrum.effective_sample_size
        saved[f'{label}_mass_rank'] = spectrum.mass_rank
        refs = []
        for mesh in FEM_CONFIG['mesh_sizes']:
            ref = estimate_periodic_fem_spectrum(energy, model, beta=QUANTUM_BETA,
                  diffusion_scale=1.0, mesh_size=mesh, n_modes=FEM_CONFIG['n_modes'],
                  eigen_tolerance=FEM_CONFIG['eigen_tolerance'])
            refs.append(ref.normalized_eigenvalues)
            saved[f'{label}_fem_residuals_{mesh}'] = ref.diagnostics.eigenpair_residuals
            saved[f'{label}_fem_constant_defect_{mesh}'] = ref.diagnostics.constant_mode_defect
        saved[f'{label}_fem_rates'] = refs[-1]
        saved[f'{label}_fem_timescales'] = ref.normalized_timescales
        saved[f'{label}_fem_refinement'] = np.abs(refs[-1][1:]/refs[-2][1:]-1)
    saved['config'] = json.dumps(dict(shared=json.loads(alanine_spectrum_config_signature()),
        energy=ENERGY_CONFIG, projection_stride=PROJECTION_STRIDE,
        projection_batch_size=PROJECTION_BATCH_SIZE, diffusion_bins=DIFFUSION_BINS,
        diffusion_min_count=DIFFUSION_MIN_COUNT, occupancy_bins=OCCUPANCY_BINS,
        frame_spacing_ps=FRAME_SPACING_PS, dmc_steps=DMC_STEPS,
        dmc_base_time_step=DMC_BASE_TIME_STEP, dmc_field_grid_size=DMC_FIELD_GRID_SIZE,
        dmc_field_interpolation=DMC_FIELD_INTERPOLATION,
        dmc_seed=DMC_SEED), sort_keys=True)
    np.savez_compressed(output, **saved)
    print(f'Saved {output}', flush=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-data', action='store_true')
    args = parser.parse_args()
    prepare_data(refresh=args.refresh_data)
