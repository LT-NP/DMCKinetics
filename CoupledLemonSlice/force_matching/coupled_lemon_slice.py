"""Prepare angular forces and fit coupled LemonSlice free energies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .periodic_angle import build_periodic_one_angle_mlp
from .scalar_force_matching import (
    ScalarForceMatchingData,
    ScalarForceMatchingResult,
    ScalarForceMatchingTrainingConfig,
    evaluate_energy_and_force_numpy,
    train_scalar_force_matching_model,
)


@dataclass(frozen=True)
class CoupledLemonSliceForceMatchingConfig(ScalarForceMatchingTrainingConfig):
    """Configuration for the coupled LemonSlice angular force-matching model."""

    # Hidden-layer dimensions.
    width: int = 256
    depth: int = 5

    # The potential contains a cos(4 phi) term, so k=4 should be directly
    # representable by the periodic feature map.
    n_fourier_frequencies: int = 4


@dataclass(frozen=True)
class AngularForceMatchingDiagnostics:
    """Reusable arrays and scalar errors for force-matching plots."""

    A_ref: np.ndarray
    A_ref_shift: np.ndarray
    force_ref: np.ndarray
    A_pred: np.ndarray
    A_pred_aligned: np.ndarray
    A_pred_shift: np.ndarray
    force_pred: np.ndarray
    rho_ref: np.ndarray
    rho_pred: np.ndarray
    interior_mask: np.ndarray
    free_energy_rmse: float
    force_rmse: float
    density_l1: float


def shifted_min(values: np.ndarray) -> np.ndarray:
    """Shift values by their finite minimum for additive-constant comparisons."""

    values = np.asarray(values, dtype=float)
    return values - np.nanmin(values)


def normalize_density_on_grid(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Normalize nonnegative values as a one-dimensional density on ``grid``."""

    values = np.asarray(values, dtype=float)
    area = np.trapezoid(values, grid)
    if not np.isfinite(area) or area <= 0.0:
        raise ValueError("Could not normalize density on the supplied grid.")
    return values / area


def gradient_reference_from_free_energy(
    phi_values: np.ndarray,
    A_values: np.ndarray,
) -> np.ndarray:
    """Approximate ``dA/dphi`` on an angular grid by finite differences."""

    return np.gradient(
        np.asarray(A_values, dtype=float),
        np.asarray(phi_values, dtype=float),
        edge_order=2,
    )


def force_reference_from_free_energy(
    phi_values: np.ndarray,
    A_values: np.ndarray,
) -> np.ndarray:
    """Approximate the generalized force ``-dA/dphi`` on an angular grid."""

    return -gradient_reference_from_free_energy(phi_values, A_values)


def prepare_coupled_lemon_slice_angular_data(
    stationary_xy: np.ndarray,
    potential: object,
    *,
    sample_weights: np.ndarray | None = None,
    max_samples: int = 50_000,
    singularity_margin: float = 0.04,
    seed: int = 20260611,
) -> ScalarForceMatchingData:
    """Construct angular samples and generalized force labels."""

    stationary_xy = np.asarray(stationary_xy, dtype=np.float64)
    if stationary_xy.ndim != 2 or stationary_xy.shape[1] != 2:
        raise ValueError(
            "stationary_xy must have shape (n_samples, 2); "
            f"got {stationary_xy.shape}."
        )
    if sample_weights is not None:
        sample_weights = np.asarray(sample_weights, dtype=np.float64)
        if sample_weights.shape != (stationary_xy.shape[0],):
            raise ValueError(
                "sample_weights must have shape (n_samples,); "
                f"got {sample_weights.shape} for {stationary_xy.shape[0]} samples."
            )

    rng = np.random.default_rng(int(seed))
    sample_count = min(int(max_samples), int(stationary_xy.shape[0]))
    sample_indices = rng.choice(stationary_xy.shape[0], size=sample_count, replace=False)
    sampled_xy = stationary_xy[sample_indices]
    sampled_weights = (
        None if sample_weights is None else np.asarray(sample_weights[sample_indices])
    )

    radii = np.linalg.norm(sampled_xy, axis=1)
    angles = np.arctan2(sampled_xy[:, 1], sampled_xy[:, 0])
    target_forces = -potential.angular_derivative(radii, angles)

    # The sec(phi/2) term is singular at +/-pi.  The margin removes labels near
    # that singularity where finite precision can dominate the training signal.
    valid = (
        np.isfinite(angles)
        & np.isfinite(target_forces)
        & (np.abs(np.cos(0.5 * angles)) > float(singularity_margin))
    )
    return ScalarForceMatchingData(
        coordinates=angles[valid],
        target_forces=target_forces[valid],
        sample_weights=None if sampled_weights is None else sampled_weights[valid],
    )


def build_coupled_lemon_slice_angle_model(
    train_angles: np.ndarray,
    config: CoupledLemonSliceForceMatchingConfig,
    device: torch.device,
):
    """Build the periodic angular model used for coupled LemonSlice."""

    return build_periodic_one_angle_mlp(
        train_angles,
        width=int(config.width),
        depth=int(config.depth),
        n_fourier_frequencies=int(config.n_fourier_frequencies),
        device=device,
        torch_dtype=torch.float64,
    )


def train_coupled_lemon_slice_angle_model(
    data: ScalarForceMatchingData,
    config: CoupledLemonSliceForceMatchingConfig,
    *,
    device: torch.device | str | None = None,
) -> ScalarForceMatchingResult:
    """Train the coupled LemonSlice angular free-energy model."""

    return train_scalar_force_matching_model(
        data,
        config,
        build_model=build_coupled_lemon_slice_angle_model,
        device=device,
        torch_dtype=torch.float64,
    )


def evaluate_angular_force_matching_diagnostics(
    model,
    *,
    phi_grid: np.ndarray,
    A_ref: np.ndarray,
    rho_ref: np.ndarray,
    beta: float,
    interior_limit: float = 2.75,
) -> AngularForceMatchingDiagnostics:
    """Evaluate a trained angular model and assemble diagnostic arrays."""

    A_pred, force_pred = evaluate_energy_and_force_numpy(
        model,
        np.asarray(phi_grid, dtype=np.float64),
        torch_dtype=torch.float64,
    )
    force_ref = force_reference_from_free_energy(phi_grid, A_ref)
    interior_mask = np.abs(phi_grid) < float(interior_limit)

    # Force matching learns derivatives up to an additive constant in A.  Align
    # that constant before reporting free-energy profile errors.
    offset = np.nanmean(A_ref[interior_mask] - A_pred[interior_mask])
    A_pred_aligned = A_pred + offset
    A_pred_shift = shifted_min(A_pred_aligned)
    A_ref_shift = shifted_min(A_ref)
    rho_pred = normalize_density_on_grid(
        np.exp(-float(beta) * A_pred_shift),
        phi_grid,
    )

    free_rmse = float(
        np.sqrt(np.nanmean((A_pred_aligned[interior_mask] - A_ref[interior_mask]) ** 2))
    )
    force_rmse = float(
        np.sqrt(np.nanmean((force_pred[interior_mask] - force_ref[interior_mask]) ** 2))
    )
    density_l1 = float(np.trapezoid(np.abs(rho_pred - rho_ref), phi_grid))

    return AngularForceMatchingDiagnostics(
        A_ref=np.asarray(A_ref, dtype=float),
        A_ref_shift=A_ref_shift,
        force_ref=force_ref,
        A_pred=A_pred,
        A_pred_aligned=A_pred_aligned,
        A_pred_shift=A_pred_shift,
        force_pred=force_pred,
        rho_ref=np.asarray(rho_ref, dtype=float),
        rho_pred=rho_pred,
        interior_mask=interior_mask,
        free_energy_rmse=free_rmse,
        force_rmse=force_rmse,
        density_l1=density_l1,
    )


def bin_angular_force_labels(
    angles: np.ndarray,
    labels: np.ndarray,
    *,
    grid: np.ndarray,
    n_bins: int = 80,
    min_count: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average angular force labels in bins for scatter diagnostics."""

    bin_edges = np.linspace(float(np.min(grid)), float(np.max(grid)), int(n_bins))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_index = np.digitize(angles, bin_edges) - 1

    binned_force = np.full(bin_centers.shape, np.nan)
    binned_counts = np.zeros(bin_centers.shape, dtype=int)
    for bin_id in range(bin_centers.size):
        mask = bin_index == bin_id
        binned_counts[bin_id] = int(mask.sum())
        if binned_counts[bin_id] >= int(min_count):
            binned_force[bin_id] = float(np.mean(labels[mask]))

    return bin_centers, binned_force, binned_counts
