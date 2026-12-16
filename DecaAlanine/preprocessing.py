"""Coarse torsions and mass-metric tensors from the deposited MD output.

Each run directory holds ``Dihedrals.npy`` (16 backbone angles every 5 ps,
deposited order phi2, psi2, ..., phi9, psi9) and ``Dihedral_Jacobians.npy``,
which despite its name stores the symmetric mass-metric tensor
``Sigma = J M^-1 J^T`` with shape (16, 16, frames). Both are reordered to
all phi angles followed by all psi angles.
"""

import mdtraj as md
import numpy as np

from DecaAlanine.diffusion import fit_state_scale, mean_tensor
from DecaAlanine.score_matching.training import dataset_signature
from DecaAlanine.structures import read_frames

N_RUNS = 8
# Deposited order: phi2, psi2, ..., phi9, psi9.
COARSE_ORDER = np.r_[0:16:2, 1:16:2]


def evenly_spaced_rows(n_rows, target_rows):
    """All rows, or ``target_rows`` rows spanning the full interval."""
    if target_rows is None or target_rows >= n_rows:
        return np.arange(n_rows, dtype=np.int64)
    return np.rint(np.linspace(0, n_rows - 1, target_rows)).astype(np.int64)


def angle_runs(md_dir):
    return tuple(np.load(md_dir / f"run{run}" / "Dihedrals.npy", mmap_mode="r") for run in range(N_RUNS))


def tensor_runs(md_dir):
    return tuple(np.load(md_dir / f"run{run}" / "Dihedral_Jacobians.npy", mmap_mode="r")
                 for run in range(N_RUNS))


def torsion_definitions(md_dir):
    """Atom quadruplets and labels in the coarse order."""
    atom_quads = np.load(md_dir / "phi_psi_list.npy").astype(int)[COARSE_ORDER]
    topology = md.load(md_dir / "structure.gro").topology

    def residue_label(quad):
        residue = topology.atom(int(quad[1])).residue
        return f"{residue.name}{residue.resSeq}"

    labels = [f"phi_{residue_label(quad)}" for quad in atom_quads[:8]]
    labels += [f"psi_{residue_label(quad)}" for quad in atom_quads[8:]]
    return atom_quads, labels


def score_angles(md_dir, split, temperature_k):
    """All compact angles of each run split, and the training-set fingerprint."""
    runs = angle_runs(md_dir)
    selected = [np.asarray(run[np.arange(len(run))][:, COARSE_ORDER], dtype=np.float32) for run in runs]
    offsets = np.r_[0, np.cumsum([len(run) for run in runs])]
    frame_indices = np.concatenate([offsets[run] + np.arange(len(angles))
                                    for run, angles in enumerate(selected)])
    atom_quads, labels = torsion_definitions(md_dir)
    signature = dataset_signature(frame_indices, np.full(len(frame_indices), 1.0 / len(frame_indices)),
                                  atom_quads, temperature_k)
    angles = {name: np.concatenate([selected[run] for run in runs_in_split])
              for name, runs_in_split in split.items()}
    return angles, labels, signature


def check_torsions(md_dir, atom_quads, n_frames, stride):
    """Compare the deposited angles with torsions of evenly spaced XTC frames."""
    runs = angle_runs(md_dir)
    offsets = np.r_[0, np.cumsum([len(run) for run in runs])]
    rows = evenly_spaced_rows(offsets[-1], n_frames)
    run_ids = np.searchsorted(offsets[1:], rows, side="right")
    topology = md.load(md_dir / "structure.gro").topology
    largest = 0.0
    for run in range(N_RUNS):
        local = rows[run_ids == run] - offsets[run]
        positions = read_frames(md_dir / f"run{run}" / "noPBC.xtc", local * stride)
        computed = md.compute_dihedrals(md.Trajectory(positions, topology), atom_quads)
        error = (computed - runs[run][local][:, COARSE_ORDER] + np.pi) % (2 * np.pi) - np.pi
        largest = max(largest, float(np.max(np.abs(error))))
    if largest >= 2e-4:
        raise RuntimeError("Deposited angles do not match the XTC coordinates.")
    print(f"Largest angle mismatch on {len(rows):,} XTC frames: {largest:.2e} rad", flush=True)


def preprocess(md_dir, output_file, *, gedmd_rows, train_runs, state_ridge, stride, check_frames):
    """Mean tensor, the aligned gEDMD frames, and the scalar diffusion fit."""
    atom_quads, labels = torsion_definitions(md_dir)
    check_torsions(md_dir, atom_quads, check_frames, stride)
    angles, tensors = angle_runs(md_dir), tensor_runs(md_dir)
    print("Averaging the mass-metric tensors...", flush=True)
    a0 = mean_tensor(tensors, COARSE_ORDER)

    # A bounded, aligned angle/tensor subset, evenly spaced in every run.
    rows_per_run = max(2, int(np.ceil(gedmd_rows / N_RUNS)))
    local_rows = [evenly_spaced_rows(len(run), rows_per_run) for run in angles]
    z_gedmd = np.concatenate([np.asarray(run[rows][:, COARSE_ORDER], dtype=np.float32)
                              for run, rows in zip(angles, local_rows)])
    sigma_gedmd = np.concatenate([
        np.moveaxis(tensors[run][:, :, rows], -1, 0)[:, COARSE_ORDER][:, :, COARSE_ORDER]
        for run, rows in enumerate(local_rows)
    ])
    run_ids = np.concatenate([np.full(len(rows), run, dtype=np.int64) for run, rows in enumerate(local_rows)])
    local_rows = np.concatenate(local_rows)

    # Fit s(z) on the training runs only.
    coefficients, ridge_used, lower_bound = fit_state_scale(
        z_gedmd, sigma_gedmd, a0, np.isin(run_ids, train_runs), ridge=state_ridge,
    )
    print(f"State model: {len(coefficients)} coefficients; ridge = {ridge_used:g}; "
          f"lower bound on s(z): {lower_bound:.6g}", flush=True)
    np.savez_compressed(
        output_file, z_gedmd=z_gedmd, run_ids=run_ids, local_rows=local_rows,
        xtc_frames=local_rows * stride, a0=a0, state_coefficients=coefficients,
        atom_quads=atom_quads, torsion_labels=np.asarray(labels), coarse_order=COARSE_ORDER,
    )
    print(f"Saved {output_file}", flush=True)
