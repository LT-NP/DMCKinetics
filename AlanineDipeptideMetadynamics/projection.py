"""Reconstruct the projected diffusion tensor from the metadynamics XTC."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os

# Small 22-atom projections run on CPU without requiring a CUDA device.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path

import mdtraj
import numpy as np

from .loading import MetadynamicsColvar


@dataclass(frozen=True)
class ProjectedDiffusionResult:
    """Framewise tensors and a small Jacobian sample for inspection."""

    tensors: np.ndarray
    jacobian_sample: np.ndarray


@dataclass(frozen=True)
class MetadynamicsProjection:
    """Angles and projected tensors aligned to strided metadynamics frames."""

    phi: np.ndarray
    psi: np.ndarray
    diffusion_samples: np.ndarray
    jacobian_sample: np.ndarray
    atom_indices: np.ndarray
    masses: np.ndarray
    angle_rmse: np.ndarray
    stride: int

    @property
    def mean_diffusion(self) -> np.ndarray:
        return self.diffusion_samples.mean(axis=0)


@lru_cache(maxsize=8)
def _batched_dihedral_jacobian(atom_index_key: tuple[tuple[int, ...], ...]):
    """Build one cached JAX Jacobian kernel per dihedral definition."""
    import jax
    import jax.numpy as jnp

    indices = jnp.asarray(atom_index_key, dtype=jnp.int32)

    def dihedrals_frame(x):
        p0 = x[indices[:, 0], :]
        p1 = x[indices[:, 1], :]
        p2 = x[indices[:, 2], :]
        p3 = x[indices[:, 3], :]

        b0 = -(p1 - p0)
        b1 = p2 - p1
        b2 = p3 - p2
        b1_unit = b1 / (jnp.linalg.norm(b1, axis=1, keepdims=True) + 1.0e-12)
        v = b0 - jnp.sum(b0 * b1_unit, axis=1, keepdims=True) * b1_unit
        w = b2 - jnp.sum(b2 * b1_unit, axis=1, keepdims=True) * b1_unit
        cosine = jnp.sum(v * w, axis=1)
        sine = jnp.sum(jnp.cross(b1_unit, v) * w, axis=1)
        return jnp.arctan2(sine, cosine)

    return jax.jit(jax.vmap(jax.jacrev(dihedrals_frame), in_axes=0, out_axes=0))


def compute_projected_diffusion_samples(
    xyz: np.ndarray,
    masses: np.ndarray,
    atom_indices: np.ndarray,
    *,
    batch_size: int = 8192,
    jacobian_sample_size: int = 8,
) -> ProjectedDiffusionResult:
    """Compute ``J M^{-1} J.T`` for every Cartesian configuration.

    ``xyz`` uses MDTraj's ``(frame, atom, Cartesian)`` layout.  ``masses`` has
    one mass per atom; the same mass is used for its three Cartesian entries.
    """
    import jax.numpy as jnp

    coordinates = np.asarray(xyz, dtype=np.float32)
    mass = np.asarray(masses, dtype=np.float64).reshape(-1)
    indices = np.asarray(atom_indices, dtype=np.int32)
    if coordinates.ndim != 3 or coordinates.shape[2] != 3:
        raise ValueError("xyz must have shape (frames, atoms, 3)")
    if mass.shape != (coordinates.shape[1],):
        raise ValueError("masses must have one entry per atom")
    if np.any(mass <= 0.0) or not np.isfinite(mass).all():
        raise ValueError("masses must be finite and positive")
    if indices.ndim != 2 or indices.shape[1] != 4:
        raise ValueError("atom_indices must have shape (number of dihedrals, 4)")

    key = tuple(tuple(int(value) for value in row) for row in indices)
    kernel = _batched_dihedral_jacobian(key)
    tensor_parts: list[np.ndarray] = []
    sample_parts: list[np.ndarray] = []
    sample_remaining = max(0, int(jacobian_sample_size))
    size = max(1, int(batch_size))

    for start in range(0, len(coordinates), size):
        jacobian = np.asarray(
            kernel(jnp.asarray(coordinates[start : start + size])),
            dtype=np.float64,
        )
        weighted = jacobian / mass[None, None, :, None]
        tensor = np.einsum("niac,njac->nij", jacobian, weighted)
        tensor = 0.5 * (tensor + np.swapaxes(tensor, 1, 2))
        tensor_parts.append(tensor)
        if sample_remaining:
            take = min(sample_remaining, len(jacobian))
            sample_parts.append(jacobian[:take])
            sample_remaining -= take

    tensors = np.concatenate(tensor_parts, axis=0)
    jacobian_sample = (
        np.concatenate(sample_parts, axis=0)
        if sample_parts
        else np.empty((0, len(indices), coordinates.shape[1], 3), dtype=float)
    )
    if not np.isfinite(tensors).all():
        raise ValueError("Projected diffusion contains non-finite values")
    if np.min(np.linalg.eigvalsh(tensors)) <= 0.0:
        raise ValueError("Projected diffusion is not positive definite")
    return ProjectedDiffusionResult(
        tensors=tensors,
        jacobian_sample=jacobian_sample,
    )


def _periodic_difference(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return (np.asarray(left) - np.asarray(right) + np.pi) % (2.0 * np.pi) - np.pi


def load_metadynamics_projection(
    directory: str | Path,
    colvar: MetadynamicsColvar,
    *,
    stride: int = 10,
    max_frames: int | None = None,
    batch_size: int = 8192,
) -> MetadynamicsProjection:
    """Load strided XTC frames and reconstruct their projected tensors."""
    folder = Path(directory)
    stride = int(stride)
    if stride < 1:
        raise ValueError("stride must be positive")
    trajectory = mdtraj.load(
        str(folder / "ala2_meta.xtc"),
        top=str(folder / "Input" / "ala2_newbox.gro"),
        stride=stride,
    )
    if max_frames is not None:
        trajectory = trajectory[: int(max_frames)]

    phi_indices, md_phi = mdtraj.compute_phi(trajectory)
    psi_indices, md_psi = mdtraj.compute_psi(trajectory)
    if len(phi_indices) != 1 or len(psi_indices) != 1:
        raise ValueError("Expected exactly one backbone phi and one backbone psi")
    atom_indices = np.vstack((phi_indices[0], psi_indices[0])).astype(np.int32)

    selected_phi = np.asarray(colvar.phi[::stride][: trajectory.n_frames])
    selected_psi = np.asarray(colvar.psi[::stride][: trajectory.n_frames])
    if len(selected_phi) != trajectory.n_frames:
        raise ValueError("COLVAR and XTC frame counts do not align at this stride")
    md_angles = np.column_stack((md_phi[:, 0], md_psi[:, 0]))
    plumed_angles = np.column_stack((selected_phi, selected_psi))
    difference = _periodic_difference(md_angles, plumed_angles)
    angle_rmse = np.sqrt(np.mean(difference**2, axis=0))

    masses = np.asarray(
        [atom.element.mass for atom in trajectory.topology.atoms],
        dtype=np.float64,
    )
    result = compute_projected_diffusion_samples(
        trajectory.xyz,
        masses,
        atom_indices,
        batch_size=batch_size,
    )
    return MetadynamicsProjection(
        phi=selected_phi,
        psi=selected_psi,
        diffusion_samples=result.tensors,
        jacobian_sample=result.jacobian_sample,
        atom_indices=atom_indices,
        masses=masses,
        angle_rmse=angle_rmse,
        stride=stride,
    )
