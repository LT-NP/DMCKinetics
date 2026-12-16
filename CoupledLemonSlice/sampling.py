"""Sample equilibrium Cartesian positions with overdamped Langevin dynamics."""

from pathlib import Path

import numpy as np

from run_report import data_saved, needs_update

from .potential import CoupledLemonSliceMDPotential
from .equilibration import (
    equilibrate_boltzmann_overdamped,
)


def make_initial_ring(rng, n_walkers, *, radius=1.0, radial_std=0.22):
    """Place the initial walkers around the low-energy annulus."""
    angles = rng.uniform(-np.pi, np.pi, size=int(n_walkers))
    radii = np.clip(
        rng.normal(radius, radial_std, size=int(n_walkers)),
        0.15,
        2.2,
    )
    return np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])


def _cache_path(
    output_dir,
    *,
    sampling_mode,
    epsilon,
    beta,
    desired_sample_count,
    n_walkers,
    dt,
    n_steps,
    burn_in,
    thin,
    box_size,
    gradient_clip,
    energy_clip,
    seed,
):
    """Build a cache filename that describes how the samples were produced."""
    filename = (
        f"stationary_v5_{sampling_mode}_random_subsample_"
        f"eps{epsilon:g}_beta{beta:g}_samples{desired_sample_count}_"
        f"walkers{n_walkers}_dt{dt:.1e}_steps{n_steps}_"
        f"burn{burn_in}_thin{thin}_box{box_size:g}_"
        f"gradclip{gradient_clip:g}_energyclip{energy_clip:g}_"
        f"seed{seed}.npz"
    )
    return Path(output_dir) / filename


def sample_stationary_coupled_lemon(
    *,
    output_dir,
    beta,
    epsilon,
    n_walkers=512,
    langevin_dt=6e-4,
    langevin_steps=6_000,
    burn_in=1_500,
    thin=10,
    desired_sample_count=20_000,
    box_L=2.8,
    grad_clip=250.0,
    energy_clip=45.0,
    seed=20260611,
    sampling_mode="walker_ensemble",
    cache=True,
):
    """Run Langevin dynamics and return a fixed number of usable positions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _cache_path(
        output_dir,
        sampling_mode=sampling_mode,
        epsilon=epsilon,
        beta=beta,
        desired_sample_count=desired_sample_count,
        n_walkers=n_walkers,
        dt=langevin_dt,
        n_steps=langevin_steps,
        burn_in=burn_in,
        thin=thin,
        box_size=box_L,
        gradient_clip=grad_clip,
        energy_clip=energy_clip,
        seed=seed,
    )
    if cache and not needs_update(cache_path, "samples"):
        with np.load(cache_path) as payload:
            return payload["xy"].copy()

    rng = np.random.default_rng(int(seed))
    potential = CoupledLemonSliceMDPotential(
        beta=float(beta),
        epsilon=float(epsilon),
    )
    initial_positions = make_initial_ring(rng, n_walkers)
    _, chain = equilibrate_boltzmann_overdamped(
        potential,
        initial_positions,
        dt=float(langevin_dt),
        n_steps=int(langevin_steps),
        beta=float(beta),
        box_L=float(box_L),
        grad_clip=float(grad_clip),
        seed=int(seed) + 1,
        thin=int(thin),
        burn_in=int(burn_in),
        return_chain=True,
    )

    positions = chain.reshape(-1, 2)
    radii = np.linalg.norm(positions, axis=1)
    angles = np.arctan2(positions[:, 1], positions[:, 0])
    energy = potential.potential(radii, angles, coordinates="polar")
    usable = (
        np.isfinite(energy)
        & (energy < float(energy_clip))
        & (radii > 0.12)
        & (np.abs(np.cos(0.5 * angles)) > 0.04)
    )
    usable_positions = positions[usable]
    if usable_positions.shape[0] < int(desired_sample_count):
        raise RuntimeError(
            f"Only collected {usable_positions.shape[0]} usable samples; "
            "increase walkers, steps, or energy_clip."
        )

    sample_indices = rng.choice(
        usable_positions.shape[0],
        size=int(desired_sample_count),
        replace=False,
    )
    sampled_positions = usable_positions[sample_indices]
    if cache:
        np.savez_compressed(cache_path, xy=sampled_positions)
        data_saved(cache_path)
    return sampled_positions
