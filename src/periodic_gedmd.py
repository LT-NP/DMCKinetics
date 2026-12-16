"""Reversible gEDMD on periodic alanine-dipeptide DMC samples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
from scipy.linalg import eigh


def wrap_periodic_angles(points: np.ndarray) -> np.ndarray:
    """Wrap ``(phi, psi)`` points componentwise onto ``[-pi, pi)``."""
    z = np.asarray(points, dtype=np.float64)
    return (z + np.pi) % (2.0 * np.pi) - np.pi


def _half_lattice_modes(order: int) -> np.ndarray:
    """Unique integer frequency pairs up to ``order`` (one of each +/- pair)."""
    order = int(order)
    if order < 1:
        raise ValueError("order must be at least 1")
    modes = [
        (k_phi, k_psi)
        for k_phi in range(0, order + 1)
        for k_psi in range(-order, order + 1)
        if k_phi > 0 or (k_phi == 0 and k_psi > 0)
    ]
    return np.asarray(modes, dtype=np.float64)



class ReversibleGedmdBasis(Protocol):
    """Basis interface required by the reversible weak-form estimator."""

    d: int
    n: int

    def __call__(self, points: np.ndarray) -> Any: ...

    def gradient(self, points: np.ndarray) -> Any: ...


class ReversibleDiffusionModel(Protocol):
    """Diffusion interface used by the reversible weak-form estimator."""

    def predict(self, points: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class PeriodicGedmdSpectrum:
    """Relaxation spectra for normalized and scale-restored diffusion.

    ``normalized_eigenvalues`` correspond to the generator using
    ``a_tilde = a / diffusion_scale``. Restoring ``a`` multiplies every
    nonzero eigenvalue by ``diffusion_scale`` and divides every timescale by
    the same factor.
    """

    normalized_eigenvalues: np.ndarray
    normalized_timescales: np.ndarray
    scale_restored_eigenvalues: np.ndarray
    scale_restored_timescales: np.ndarray
    diffusion_scale: float
    effective_sample_size: float
    mass_rank: int
    n_basis: int
    stationary_residual: float


@dataclass(frozen=True)
class PeriodicFourierBasis:
    """Constant, cosine, and sine functions on the two-angle torus."""

    order: int = 4

    def __post_init__(self) -> None:
        order = int(self.order)
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "modes", _half_lattice_modes(order))

    @property
    def n_features(self) -> int:
        return 1 + 2 * len(self.modes)

    @property
    def n(self) -> int:
        """Number of functions, matching the ``py_molkin`` basis interface."""
        return self.n_features

    @property
    def d(self) -> int:
        """State dimension, matching the ``py_molkin`` basis interface."""
        return 2

    def __call__(self, points: np.ndarray) -> np.ndarray:
        return self.values(points)

    def gradient(self, points: np.ndarray) -> np.ndarray:
        return self.gradients(points)

    def values(self, points: np.ndarray) -> np.ndarray:
        z = wrap_periodic_angles(points)
        phase = z @ self.modes.T
        return np.concatenate(
            (
                np.ones((len(z), 1), dtype=float),
                np.cos(phase),
                np.sin(phase),
            ),
            axis=1,
        )

    def gradients(self, points: np.ndarray) -> np.ndarray:
        z = wrap_periodic_angles(points)
        phase = z @ self.modes.T
        zero = np.zeros((len(z), 1, 2), dtype=float)
        cosine = -np.sin(phase)[..., None] * self.modes[None, ...]
        sine = np.cos(phase)[..., None] * self.modes[None, ...]
        return np.concatenate((zero, cosine, sine), axis=1)


def evaluate_energy_values(
    model: torch.nn.Module,
    points: np.ndarray,
    *,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Evaluate a PyTorch free-energy model without derivative construction."""
    z = wrap_periodic_angles(points)
    parameter = next(model.parameters())
    parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(z), int(chunk_size)):
            batch = torch.as_tensor(
                z[start : start + int(chunk_size)],
                dtype=parameter.dtype,
                device=parameter.device,
            )
            parts.append(model(batch).reshape(-1).detach().cpu().numpy())
    return np.concatenate(parts).astype(float, copy=False)


def dmc_to_boltzmann_weights(
    free_energy: np.ndarray,
    *,
    beta: float = 1.0,
) -> np.ndarray:
    """Convert amplitude-distributed DMC walkers to Boltzmann averages.

    Standard DMC walkers sample ``exp(-beta F / 2)``. Multiplication by one
    additional half-Boltzmann factor gives expectations under
    ``exp(-beta F)``.
    """
    energy = np.asarray(free_energy, dtype=float).reshape(-1)
    if not np.isfinite(energy).all():
        raise ValueError("free_energy must be finite")
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    log_weight = -0.5 * float(beta) * (energy - np.min(energy))
    weight = np.exp(log_weight)
    mean_weight = float(np.mean(weight))
    if not np.isfinite(mean_weight) or mean_weight <= 0.0:
        raise ValueError("DMC-to-Boltzmann weights have invalid normalization")
    return weight / mean_weight


def importance_effective_sample_size(weights: np.ndarray) -> float:
    weight = np.asarray(weights, dtype=float).reshape(-1)
    if not np.isfinite(weight).all() or np.any(weight < 0.0):
        raise ValueError("weights must be finite and nonnegative")
    denominator = float(weight @ weight)
    if denominator <= 0.0:
        raise ValueError("weights must have positive squared norm")
    return float(np.sum(weight) ** 2 / denominator)


def _timescales(eigenvalues: np.ndarray, threshold: float) -> np.ndarray:
    values = np.asarray(eigenvalues, dtype=float)
    times = np.full(values.shape, np.inf, dtype=float)
    positive = np.isfinite(values) & (values > float(threshold))
    times[positive] = 1.0 / values[positive]
    return times


def estimate_periodic_gedmd_spectrum(
    samples: np.ndarray,
    weights: np.ndarray,
    diffusion_model: ReversibleDiffusionModel,
    *,
    basis: ReversibleGedmdBasis,
    beta: float,
    diffusion_scale: float,
    n_modes: int = 8,
    mass_tolerance: float = 1.0e-9,
    ridge: float = 1.0e-10,
    constant_index: int | None = None,
) -> PeriodicGedmdSpectrum:
    """Estimate relaxation eigenvalues from weighted periodic DMC walkers.

    The reversible weak form is

    ``A_pq = beta^-1 E_pi[grad chi_p.T a_tilde grad chi_q]`` and
    ``G_pq = E_pi[chi_p chi_q]``.

    ``basis`` may be any real-valued object following the ``py_molkin`` basis
    interface: calling it returns ``(n_samples, n_basis)`` values and its
    ``gradient`` method returns ``(n_samples, n_basis, 2)`` derivatives. A
    ``CombinedBasis`` containing periodic RFFs and a constant is therefore
    accepted directly.

    Set ``constant_index`` to protect a known nonzero constant function from
    mass truncation. Other features are centered in the weighted measure;
    the positive spectrum is solved on that subspace and the exact constant
    eigenpair is retained separately. The default preserves the legacy solve.
    """
    z = wrap_periodic_angles(samples)
    weight = np.asarray(weights, dtype=float).reshape(-1)
    if z.ndim != 2 or z.shape[1] != 2:
        raise ValueError("samples must have shape (number, 2)")
    if weight.shape != (len(z),):
        raise ValueError("weights must have one value per sample")
    if not np.isfinite(z).all() or not np.isfinite(weight).all():
        raise ValueError("samples and weights must be finite")
    if np.any(weight < 0.0) or np.sum(weight) <= 0.0:
        raise ValueError("weights must be nonnegative with positive sum")
    if beta <= 0.0 or diffusion_scale <= 0.0:
        raise ValueError("beta and diffusion_scale must be positive")
    if ridge < 0.0 or mass_tolerance <= 0.0:
        raise ValueError("ridge must be nonnegative and mass_tolerance positive")

    basis_dimension = getattr(basis, "d", None)
    if basis_dimension is not None and int(basis_dimension) != 2:
        raise ValueError(f"basis must have state dimension 2, got {basis_dimension}")

    probability = weight / np.sum(weight)
    values = np.asarray(basis(z))
    gradients = np.asarray(basis.gradient(z))
    if values.ndim != 2 or values.shape[0] != len(z):
        raise ValueError(
            "basis values must have shape (number of samples, number of basis functions)"
        )
    expected_gradient_shape = (len(z), values.shape[1], 2)
    if gradients.shape != expected_gradient_shape:
        raise ValueError(
            f"basis gradients must have shape {expected_gradient_shape}, "
            f"got {gradients.shape}"
        )
    if np.iscomplexobj(values) or np.iscomplexobj(gradients):
        raise ValueError("basis values and gradients must be real-valued")
    values = values.astype(float, copy=False)
    gradients = gradients.astype(float, copy=False)
    if not np.isfinite(values).all() or not np.isfinite(gradients).all():
        raise ValueError("basis values and gradients must be finite")
    n_basis = values.shape[1]
    if n_basis < 2:
        raise ValueError("basis must contain at least two functions")

    if constant_index is not None:
        if not isinstance(constant_index, (int, np.integer)) or not 0 <= constant_index < n_basis:
            raise ValueError("constant_index must identify a basis function")
        constant = values[:, constant_index]
        if (abs(constant[0]) < 1e-14
                or not np.allclose(constant, constant[0], rtol=0., atol=1e-12)
                or not np.allclose(gradients[:, constant_index], 0., rtol=0., atol=1e-12)):
            raise ValueError("constant_index must identify a nonzero constant with zero gradient")
        nonconstant = np.arange(n_basis) != constant_index
        values = values[:, nonconstant]
        values = values - probability @ values
        gradients = gradients[:, nonconstant]

    tensor = diffusion_model.predict(z) / float(diffusion_scale)
    smallest_eigenvalue = float(np.min(np.linalg.eigvalsh(tensor)))
    if not np.isfinite(smallest_eigenvalue) or smallest_eigenvalue <= 0.0:
        raise ValueError(
            "The normalized diffusion tensor must be positive definite at all samples; "
            f"smallest eigenvalue is {smallest_eigenvalue:.6g}."
        )

    mass = np.einsum(
        "np,nq,n->pq",
        values,
        values,
        probability,
        optimize=True,
    )
    stiffness = np.einsum(
        "npi,nij,nqj,n->pq",
        gradients,
        tensor,
        gradients,
        probability,
        optimize=True,
    ) / float(beta)
    mass = 0.5 * (mass + mass.T)
    stiffness = 0.5 * (stiffness + stiffness.T)

    mass_eigenvalues, mass_eigenvectors = eigh(mass)
    order = np.argsort(mass_eigenvalues)[::-1]
    mass_eigenvalues = mass_eigenvalues[order]
    mass_eigenvectors = mass_eigenvectors[:, order]
    if mass_eigenvalues.size == 0 or mass_eigenvalues[0] <= 0.0:
        raise np.linalg.LinAlgError("The gEDMD mass matrix has no positive spectrum")
    # In the protected solve, the normalized constant has mass one and is
    # orthogonal to the centered block. Include it in the cutoff reference.
    cutoff_reference = (max(1., mass_eigenvalues[0]) if constant_index is not None
                        else mass_eigenvalues[0])
    retained = mass_eigenvalues / cutoff_reference >= float(mass_tolerance)
    mass_eigenvalues = mass_eigenvalues[retained]
    mass_eigenvectors = mass_eigenvectors[:, retained]
    protected_modes = int(constant_index is not None)
    if len(mass_eigenvalues) + protected_modes < 2:
        raise np.linalg.LinAlgError("The gEDMD mass matrix retained fewer than two modes")

    whitening = mass_eigenvectors / np.sqrt(
        mass_eigenvalues[None, :] + float(ridge)
    )
    reduced = whitening.T @ stiffness @ whitening
    reduced = 0.5 * (reduced + reduced.T)
    all_eigenvalues = np.asarray(eigh(reduced, eigvals_only=True), dtype=float)
    all_eigenvalues.sort()
    numerical_threshold = max(1.0e-12, 10.0 * float(ridge))
    all_eigenvalues[np.abs(all_eigenvalues) <= numerical_threshold] = 0.0
    if np.min(all_eigenvalues) < -numerical_threshold:
        raise np.linalg.LinAlgError(
            "The reversible gEDMD matrix has a significantly negative eigenvalue: "
            f"{np.min(all_eigenvalues):.6g}."
        )
    all_eigenvalues = np.maximum(all_eigenvalues, 0.0)
    if constant_index is not None:
        all_eigenvalues = np.r_[0., all_eigenvalues]

    keep = min(max(1, int(n_modes)), len(all_eigenvalues))
    normalized = all_eigenvalues[:keep]
    restored = float(diffusion_scale) * normalized
    return PeriodicGedmdSpectrum(
        normalized_eigenvalues=normalized,
        normalized_timescales=_timescales(normalized, numerical_threshold),
        scale_restored_eigenvalues=restored,
        scale_restored_timescales=_timescales(restored, numerical_threshold),
        diffusion_scale=float(diffusion_scale),
        effective_sample_size=importance_effective_sample_size(weight),
        mass_rank=len(mass_eigenvalues) + protected_modes,
        n_basis=n_basis,
        stationary_residual=float(abs(normalized[0])),
    )
