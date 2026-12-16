"""Coarse forces and diffusion tensors with the MD bond constraints respected.

The 500 ns MD (``data/md``) keeps every bond to hydrogen
fixed (GROMACS ``constraints = h-bonds``). The force file written by GROMACS
contains the force-field forces only, not the constraint forces that hold
those bonds fixed. The original preprocessing projects the forces with

    G = J^T (J J^T)^-1,   J = d(phi, psi)/dx,

whose columns have components along constrained bonds (N-H, CA-HA, ...), so
the missing constraint forces leak into its mean-force estimate.

Here the projection fields b_i are the minimum-norm solutions of

    J b_i = e_i  and  (grad sigma_k) . b_i = 0  for all 12 X-H bond lengths sigma_k,

i.e. they move phi or psi without stretching any constrained bond, so
constraint forces do no work along them. The per-frame estimate of
-grad(beta A) is then

    f_i = beta b_i . F + div b_i.

The diffusion tensor is the mass metric restricted to the constraint
manifold, J (M^-1 - M^-1 C^T (C M^-1 C^T)^-1 C M^-1) J^T (C = grad sigma),
which is what constrained dynamics actually uses. The unconstrained tensor
J M^-1 J^T and the original force estimate are saved alongside as controls.

Everything is computed in float64 with PyTorch (autograd for J, C and the
divergence). Output: data/trajectory.npz with the same keys as the original
(``dihedrals``, ``sig_traj``, ``forces_cg_ref``) plus the controls.
"""

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


DIRECTORY = Path(__file__).resolve().parent
# phi = C-N-CA-C and psi = N-CA-C-N (0-based atom indices in the 22-atom peptide).
DIHEDRAL_ATOMS = np.array([[4, 6, 8, 14], [6, 8, 14, 16]], dtype=int)
MD_DIR = DIRECTORY / "data" / "md"
OUTPUT = DIRECTORY / "data" / "trajectory.npz"
TEMPERATURE_K = 300.0
GAS_CONSTANT_KJ_MOL_K = 8.314462618e-3
CHUNK = 500


def hydrogen_bonds(topology):
    """All bonds with a hydrogen atom: the GROMACS h-bonds constraints."""
    pairs = [(a.index, b.index) for a, b in topology.bonds
             if a.element.symbol == "H" or b.element.symbol == "H"]
    return np.array(sorted(pairs), dtype=int)


def load_md(md_dir=MD_DIR):
    """Positions (nm), forces (kJ/mol/nm), times (ps), masses and X-H bonds."""
    import mdtraj

    traj = mdtraj.load(str(md_dir / "md_0_center.xtc"), top=str(md_dir / "ala2_newbox.gro"))
    table = np.loadtxt(md_dir / "forces_0.xvg", comments=("#", "@"))
    n = min(traj.n_frames, len(table))
    if traj.n_frames != len(table):
        raise ValueError(f"{traj.n_frames} position frames but {len(table)} force frames")
    # Pair frames by time. xtc times are float32; gmx traj printed the force times
    # with 6 significant digits (131072.4 ps appears as 131072), so compare the
    # frame index k (time = 0.2 k ps) after the same rounding.
    spacing = float(np.round(traj.time[1] - traj.time[0], 6))
    index = np.round(traj.time[:n] / spacing).astype(np.int64)
    if np.any(np.diff(index) != 1):
        raise ValueError("Position frames are not evenly spaced")
    printed = np.array([float(f"{k * spacing:.6g}") for k in index])
    mismatch = np.max(np.abs(printed - table[:n, 0]))
    if mismatch > 1e-6:
        raise ValueError(f"Position and force frame times differ by up to {mismatch} ps")
    print(f"Position and force frames pair one-to-one ({n:,} frames, {spacing} ps apart)", flush=True)
    masses = np.load(md_dir / "atom_masses.npy").astype(np.float64)
    if table.shape[1] - 1 != 3 * traj.n_atoms or len(masses) != traj.n_atoms:
        raise ValueError("Force columns or masses do not match the atom count")
    heavy = np.array(sorted((a.index, b.index) for a, b in traj.topology.bonds
                            if a.element.symbol != "H" and b.element.symbol != "H"), dtype=int)
    return (traj.xyz[:n].astype(np.float64), table[:n, 1:].reshape(n, traj.n_atoms, 3),
            index * spacing, masses, hydrogen_bonds(traj.topology), heavy)


def build(atoms, bonds, masses, device):
    """Per-frame functions of positions x with shape (atoms, 3)."""
    dihedral_atoms = torch.as_tensor(atoms, device=device)
    bond_atoms = torch.as_tensor(bonds, device=device)
    inverse_mass = (1.0 / torch.as_tensor(masses, device=device)).repeat_interleave(3)
    n_cv, n_c = len(atoms), len(bonds)

    def dihedrals(x):
        p0, p1, p2, p3 = (x[dihedral_atoms[:, k]] for k in range(4))
        b0, b1, b2 = -(p1 - p0), p2 - p1, p3 - p2
        b1u = b1 / torch.linalg.norm(b1, dim=1, keepdim=True)
        v = b0 - (b0 * b1u).sum(1, keepdim=True) * b1u
        w = b2 - (b2 * b1u).sum(1, keepdim=True) * b1u
        return torch.atan2((torch.cross(b1u, v, dim=1) * w).sum(1), (v * w).sum(1))

    def bond_lengths(x):
        return torch.linalg.norm(x[bond_atoms[:, 1]] - x[bond_atoms[:, 0]], dim=1)

    jac_cv = torch.func.jacrev(dihedrals)
    jac_c = torch.func.jacrev(bond_lengths)

    def fields_original(x):
        J = jac_cv(x).reshape(n_cv, -1)
        return torch.linalg.solve(J @ J.T, J)  # rows b_i = (J J^T)^-1 J

    def fields_constrained(x):
        J = jac_cv(x).reshape(n_cv, -1)
        A = torch.cat([J, jac_c(x).reshape(n_c, -1)], 0)
        coefficients = torch.linalg.solve(A @ A.T, torch.eye(n_cv + n_c, n_cv, dtype=x.dtype, device=x.device))
        return (A.T @ coefficients).T  # rows b_i with J b_i = e_i, C b_i = 0

    def tensors(x):
        J = jac_cv(x).reshape(n_cv, -1)
        C = jac_c(x).reshape(n_c, -1)
        a = (J * inverse_mass) @ J.T
        cross = (J * inverse_mass) @ C.T
        Z = (C * inverse_mass) @ C.T
        return a - cross @ torch.linalg.solve(Z, cross.T), a

    vmap = torch.func.vmap
    return dict(
        dihedrals=vmap(dihedrals), bond_lengths=vmap(bond_lengths),
        original=vmap(fields_original), constrained=vmap(fields_constrained),
        d_original=vmap(torch.func.jacfwd(fields_original)),
        d_constrained=vmap(torch.func.jacfwd(fields_constrained)),
        tensors=vmap(tensors),
    )


def preprocess(output=OUTPUT, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    started = time.time()
    xyz, forces, times, masses, bonds, heavy = load_md()
    n, n_atoms = len(xyz), xyz.shape[1]
    beta = 1.0 / (GAS_CONSTANT_KJ_MOL_K * TEMPERATURE_K)
    print(f"Loaded {n:,} frames ({times[-1]/1000:.0f} ns) in {time.time()-started:.0f} s; "
          f"{len(bonds)} X-H constraints", flush=True)
    kernels = build(DIHEDRAL_ATOMS, bonds, masses, device)
    out = {key: np.empty((n, 2)) for key in ("dihedrals", "forces_cg_ref", "forces_cg_original")}
    out.update(sig_traj=np.empty((n, 2, 2)), sig_traj_unconstrained=np.empty((n, 2, 2)),
               xh_bond_lengths=np.empty((n, len(bonds)), dtype=np.float32),
               heavy_bond_stein=np.empty((n, len(heavy)), dtype=np.float32))
    heavy_t = torch.as_tensor(heavy, device=device)
    for start in range(0, n, CHUNK):
        sl = slice(start, min(n, start + CHUNK))
        x = torch.as_tensor(xyz[sl], dtype=torch.float64, device=device)
        F = torch.as_tensor(forces[sl], dtype=torch.float64, device=device).reshape(len(x), -1)
        out["dihedrals"][sl] = kernels["dihedrals"](x).cpu().numpy()
        out["xh_bond_lengths"][sl] = kernels["bond_lengths"](x).cpu().numpy()
        # Stein identity for an unconstrained bond length r: E[beta F . grad r + lap r] = 0,
        # lap r = 4 / r. Checks units and position/force pairing.
        d = x[:, heavy_t[:, 1]] - x[:, heavy_t[:, 0]]
        r = torch.linalg.norm(d, dim=-1)
        Fx = F.reshape(len(x), n_atoms, 3)
        dF = Fx[:, heavy_t[:, 1]] - Fx[:, heavy_t[:, 0]]
        out["heavy_bond_stein"][sl] = (beta * (dF * d).sum(-1) / r + 4.0 / r).cpu().numpy()
        for name, key in (("constrained", "forces_cg_ref"), ("original", "forces_cg_original")):
            b = kernels[name](x)                                  # (m, 2, 3N)
            db = kernels[f"d_{name}"](x).reshape(len(x), 2, 3 * n_atoms, 3 * n_atoms)
            divergence = torch.diagonal(db, dim1=2, dim2=3).sum(-1)
            out[key][sl] = (beta * torch.einsum("mia,ma->mi", b, F) + divergence).cpu().numpy()
        constrained, unconstrained = kernels["tensors"](x)
        out["sig_traj"][sl] = constrained.cpu().numpy()
        out["sig_traj_unconstrained"][sl] = unconstrained.cpu().numpy()
        if start % 250_000 == 0:
            print(f"  {start:,}/{n:,} frames, {time.time()-started:.0f} s", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(temperature_k=TEMPERATURE_K, beta_mol_kj=beta, dihedral_atoms=DIHEDRAL_ATOMS.tolist(),
                    constrained_bonds=bonds.tolist(), frame_spacing_ps=float(times[1] - times[0]),
                    n_frames=int(n), dtype="float64")
    np.savez_compressed(
        output,
        dihedrals=out["dihedrals"].T, forces_cg_ref=out["forces_cg_ref"].T,
        forces_cg_original=out["forces_cg_original"].T,
        sig_traj=out["sig_traj"].reshape(n, 4).T, sig_traj_unconstrained=out["sig_traj_unconstrained"].reshape(n, 4).T,
        xh_bond_lengths=out["xh_bond_lengths"].T, heavy_bond_stein=out["heavy_bond_stein"].T,
        heavy_bonds=heavy, metadata=json.dumps(metadata))
    print(f"Saved {output} in {(time.time()-started)/60:.1f} min", flush=True)
    return output


if __name__ == "__main__":
    preprocess()
