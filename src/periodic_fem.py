"""Periodic finite-element reference spectra for alanine dipeptide."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import eigsh, norm as sparse_norm

from periodic_gedmd import evaluate_energy_values, wrap_periodic_angles


class DiffusionModel(Protocol):
    """Minimal diffusion-model interface needed by the FEM assembler."""

    def predict(self, points: np.ndarray) -> np.ndarray: ...


class ArrayEnergyModel(Protocol):
    """Array-valued energy interface used by the metadynamics Fourier fit."""

    def predict(self, points: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class PeriodicFemDiagnostics:
    """Numerical checks for a periodic FEM generalized eigenproblem."""

    stiffness_symmetry_defect: float
    mass_symmetry_defect: float
    constant_mode_defect: float
    minimum_mass_diagonal: float
    minimum_diffusion_eigenvalue: float
    eigenpair_residuals: np.ndarray


@dataclass(frozen=True)
class PeriodicFemSpectrum:
    """Relaxation spectrum from periodic piecewise-linear finite elements."""

    normalized_eigenvalues: np.ndarray
    normalized_timescales: np.ndarray
    scale_restored_eigenvalues: np.ndarray
    scale_restored_timescales: np.ndarray
    diffusion_scale: float
    mesh_size: int
    n_dofs: int
    diagnostics: PeriodicFemDiagnostics


# Seven-point Dunavant rule: exact for polynomials through degree five. The
# weights below sum to one and are multiplied by each triangle's area.
_TRIANGLE_BARYCENTRIC = np.asarray(
    [
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        (0.059715871789770, 0.470142064105115, 0.470142064105115),
        (0.470142064105115, 0.059715871789770, 0.470142064105115),
        (0.470142064105115, 0.470142064105115, 0.059715871789770),
        (0.797426985353087, 0.101286507323456, 0.101286507323456),
        (0.101286507323456, 0.797426985353087, 0.101286507323456),
        (0.101286507323456, 0.101286507323456, 0.797426985353087),
    ],
    dtype=float,
)
_TRIANGLE_WEIGHTS = np.asarray(
    [
        0.225000000000000,
        0.132394152788506,
        0.132394152788506,
        0.132394152788506,
        0.125939180544827,
        0.125939180544827,
        0.125939180544827,
    ],
    dtype=float,
)


def _periodic_triangular_mesh(mesh_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return periodic node indices and locally unwrapped triangle vertices."""
    n = int(mesh_size)
    if n < 4:
        raise ValueError("mesh_size must be at least 4")

    h = 2.0 * np.pi / n
    elements = np.empty((2 * n * n, 3), dtype=np.int64)
    vertices = np.empty((2 * n * n, 3, 2), dtype=float)
    triangle = 0
    for j in range(n):
        y0 = -np.pi + j * h
        for i in range(n):
            x0 = -np.pi + i * h
            node00 = j * n + i
            node10 = j * n + (i + 1) % n
            node01 = ((j + 1) % n) * n + i
            node11 = ((j + 1) % n) * n + (i + 1) % n
            local00 = (x0, y0)
            local10 = (x0 + h, y0)
            local01 = (x0, y0 + h)
            local11 = (x0 + h, y0 + h)

            elements[triangle] = (node00, node10, node11)
            vertices[triangle] = (local00, local10, local11)
            triangle += 1
            elements[triangle] = (node00, node11, node01)
            vertices[triangle] = (local00, local11, local01)
            triangle += 1
    return elements, vertices


def _shape_gradients(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edge_one = vertices[:, 1] - vertices[:, 0]
    edge_two = vertices[:, 2] - vertices[:, 0]
    area_twice = edge_one[:, 0] * edge_two[:, 1] - edge_one[:, 1] * edge_two[:, 0]
    if np.any(area_twice <= 0.0):
        raise ValueError("The FEM mesh contains a non-positive triangle")
    gradients = np.empty_like(vertices)
    gradients[:, 0, 0] = vertices[:, 1, 1] - vertices[:, 2, 1]
    gradients[:, 0, 1] = vertices[:, 2, 0] - vertices[:, 1, 0]
    gradients[:, 1, 0] = vertices[:, 2, 1] - vertices[:, 0, 1]
    gradients[:, 1, 1] = vertices[:, 0, 0] - vertices[:, 2, 0]
    gradients[:, 2, 0] = vertices[:, 0, 1] - vertices[:, 1, 1]
    gradients[:, 2, 1] = vertices[:, 1, 0] - vertices[:, 0, 0]
    gradients /= area_twice[:, None, None]
    return gradients, 0.5 * area_twice


def _assemble_periodic_matrices(
    energy_model: torch.nn.Module | ArrayEnergyModel,
    diffusion_model: DiffusionModel,
    *,
    beta: float,
    diffusion_scale: float,
    mesh_size: int,
    chunk_size: int,
) -> tuple[csr_matrix, csr_matrix, float]:
    elements, vertices = _periodic_triangular_mesh(mesh_size)
    gradients, areas = _shape_gradients(vertices)
    quadrature = np.einsum(
        "qa,tad->tqd",
        _TRIANGLE_BARYCENTRIC,
        vertices,
        optimize=True,
    )
    points = wrap_periodic_angles(quadrature.reshape(-1, 2))

    if isinstance(energy_model, torch.nn.Module):
        energy = evaluate_energy_values(energy_model, points, chunk_size=chunk_size)
    else:
        predictor = getattr(energy_model, "predict", None)
        if not callable(predictor):
            raise TypeError(
                "energy_model must be a PyTorch module or provide predict(points)"
            )
        energy = np.asarray(predictor(points), dtype=float).reshape(-1)
        if energy.shape != (len(points),) or not np.isfinite(energy).all():
            raise ValueError("energy_model.predict must return one finite value per point")
    density = np.exp(-float(beta) * (energy - float(np.min(energy))))
    if not np.isfinite(density).all() or float(np.max(density)) <= 0.0:
        raise ValueError("The FEM Boltzmann density is not finite and positive")

    tensor = np.asarray(diffusion_model.predict(points), dtype=float)
    expected_tensor_shape = (len(points), 2, 2)
    if tensor.shape != expected_tensor_shape:
        raise ValueError(
            f"diffusion_model.predict must return {expected_tensor_shape}, "
            f"got {tensor.shape}"
        )
    tensor /= float(diffusion_scale)
    tensor = 0.5 * (tensor + np.swapaxes(tensor, 1, 2))
    minimum_diffusion_eigenvalue = float(np.min(np.linalg.eigvalsh(tensor)))
    if (
        not np.isfinite(minimum_diffusion_eigenvalue)
        or minimum_diffusion_eigenvalue <= 0.0
    ):
        raise ValueError(
            "The normalized diffusion tensor must be positive definite at all "
            "quadrature points; smallest eigenvalue is "
            f"{minimum_diffusion_eigenvalue:.6g}."
        )

    n_triangles = len(elements)
    n_quadrature = len(_TRIANGLE_WEIGHTS)
    density = density.reshape(n_triangles, n_quadrature)
    tensor = tensor.reshape(n_triangles, n_quadrature, 2, 2)
    local_mass = np.einsum(
        "tq,qi,qj,q->tij",
        density,
        _TRIANGLE_BARYCENTRIC,
        _TRIANGLE_BARYCENTRIC,
        _TRIANGLE_WEIGHTS,
        optimize=True,
    )
    local_mass *= areas[:, None, None]
    local_stiffness = np.einsum(
        "tid,tqde,tje,tq,q->tij",
        gradients,
        tensor,
        gradients,
        density,
        _TRIANGLE_WEIGHTS,
        optimize=True,
    )
    local_stiffness *= areas[:, None, None] / float(beta)

    rows = np.repeat(elements, 3, axis=1).reshape(-1)
    columns = np.tile(elements, (1, 3)).reshape(-1)
    shape = (int(mesh_size) ** 2, int(mesh_size) ** 2)
    mass = coo_matrix((local_mass.reshape(-1), (rows, columns)), shape=shape).tocsr()
    stiffness = coo_matrix(
        (local_stiffness.reshape(-1), (rows, columns)), shape=shape
    ).tocsr()
    return mass, stiffness, minimum_diffusion_eigenvalue


def _timescales(eigenvalues: np.ndarray, threshold: float) -> np.ndarray:
    result = np.full(np.asarray(eigenvalues).shape, np.inf, dtype=float)
    positive = np.asarray(eigenvalues) > float(threshold)
    result[positive] = 1.0 / np.asarray(eigenvalues)[positive]
    return result


def _relative_symmetry_defect(matrix: csr_matrix) -> float:
    denominator = max(float(sparse_norm(matrix)), np.finfo(float).tiny)
    return float(sparse_norm(matrix - matrix.T) / denominator)


def estimate_periodic_fem_spectrum(
    energy_model: torch.nn.Module | ArrayEnergyModel,
    diffusion_model: DiffusionModel,
    *,
    beta: float,
    diffusion_scale: float,
    mesh_size: int = 64,
    n_modes: int = 8,
    chunk_size: int = 4096,
    eigen_tolerance: float = 1.0e-9,
    eigen_maxiter: int = 20_000,
) -> PeriodicFemSpectrum:
    """Compute a periodic P1 FEM reference for the reversible generator.

    The assembled generalized problem is ``K c = lambda M c``, with

    ``M_ij = integral N_i N_j exp(-beta F) dz`` and

    ``K_ij = beta^-1 integral grad(N_i).T a_tilde grad(N_j)
    exp(-beta F) dz``.

    Opposite-edge nodes share the same degree of freedom, so the domain is a
    torus rather than a square with reflecting boundaries.
    """
    if beta <= 0.0 or diffusion_scale <= 0.0:
        raise ValueError("beta and diffusion_scale must be positive")
    if n_modes < 2:
        raise ValueError("n_modes must be at least 2")
    n_dofs = int(mesh_size) ** 2
    if int(n_modes) >= n_dofs:
        raise ValueError("n_modes must be smaller than mesh_size**2")
    if eigen_tolerance <= 0.0 or eigen_maxiter <= 0:
        raise ValueError("eigensolver tolerances must be positive")

    mass, stiffness, minimum_diffusion_eigenvalue = _assemble_periodic_matrices(
        energy_model,
        diffusion_model,
        beta=float(beta),
        diffusion_scale=float(diffusion_scale),
        mesh_size=int(mesh_size),
        chunk_size=int(chunk_size),
    )
    mass_symmetry_defect = _relative_symmetry_defect(mass)
    stiffness_symmetry_defect = _relative_symmetry_defect(stiffness)
    mass = 0.5 * (mass + mass.T)
    stiffness = 0.5 * (stiffness + stiffness.T)

    # A small negative shift makes the singular stationary problem robust to
    # sparse factorization while still targeting the eigenvalues nearest zero.
    # Oversample before truncation so ARPACK retains complete or nearly
    # complete eigenspaces when several low modes are exactly degenerate, as
    # happens for isotropic diffusion on a flat torus.
    solve_modes = min(
        n_dofs - 1,
        max(int(n_modes) + 4, int(np.ceil(1.5 * int(n_modes)))),
    )
    eigenvalues, eigenvectors = eigsh(
        stiffness,
        k=solve_modes,
        M=mass,
        sigma=-1.0e-10,
        which="LM",
        tol=float(eigen_tolerance),
        maxiter=int(eigen_maxiter),
    )
    order = np.argsort(eigenvalues)
    order = order[: int(n_modes)]
    eigenvalues = np.asarray(eigenvalues[order], dtype=float)
    eigenvectors = np.asarray(eigenvectors[:, order], dtype=float)
    numerical_threshold = max(1.0e-11, 10.0 * float(eigen_tolerance))
    if float(np.min(eigenvalues)) < -numerical_threshold:
        raise np.linalg.LinAlgError(
            "The FEM problem has a significantly negative eigenvalue: "
            f"{float(np.min(eigenvalues)):.6g}."
        )
    eigenvalues[np.abs(eigenvalues) <= numerical_threshold] = 0.0
    eigenvalues = np.maximum(eigenvalues, 0.0)

    residuals = np.empty(len(eigenvalues), dtype=float)
    stiffness_norm = float(sparse_norm(stiffness))
    mass_norm = float(sparse_norm(mass))
    for index, (eigenvalue, eigenvector) in enumerate(
        zip(eigenvalues, eigenvectors.T)
    ):
        left = stiffness @ eigenvector
        right = eigenvalue * (mass @ eigenvector)
        residuals[index] = np.linalg.norm(left - right) / max(
            (stiffness_norm + abs(eigenvalue) * mass_norm)
            * np.linalg.norm(eigenvector),
            np.finfo(float).tiny,
        )

    ones = np.ones(n_dofs, dtype=float)
    constant_mode_defect = np.linalg.norm(stiffness @ ones) / max(
        stiffness_norm * np.linalg.norm(ones),
        np.finfo(float).tiny,
    )
    normalized = eigenvalues
    restored = float(diffusion_scale) * normalized
    return PeriodicFemSpectrum(
        normalized_eigenvalues=normalized,
        normalized_timescales=_timescales(normalized, numerical_threshold),
        scale_restored_eigenvalues=restored,
        scale_restored_timescales=_timescales(restored, numerical_threshold),
        diffusion_scale=float(diffusion_scale),
        mesh_size=int(mesh_size),
        n_dofs=n_dofs,
        diagnostics=PeriodicFemDiagnostics(
            stiffness_symmetry_defect=stiffness_symmetry_defect,
            mass_symmetry_defect=mass_symmetry_defect,
            constant_mode_defect=float(constant_mode_defect),
            minimum_mass_diagonal=float(np.min(mass.diagonal())),
            minimum_diffusion_eigenvalue=minimum_diffusion_eigenvalue,
            eigenpair_residuals=residuals,
        ),
    )
