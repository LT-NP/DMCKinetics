"""Test the constraint correction on coordinates other than phi and psi.

For any vector field v on the atom coordinates, Boltzmann sampling gives the
Stein identity E[beta F . v + div v] = 0 when F is the total force. With bonds
constrained, F from GROMACS lacks the constraint forces, so the identity
holds only for fields that do not stretch a constrained bond.

For each of the 9 heavy-atom bond lengths r this computes, on every
``STRIDE``-th frame:
- plain:     v = grad r (moves the atoms along the bond, ignoring constraints);
- projected: the minimum-norm v with grad r . v = 1 and grad sigma_k . v = 0
             for the 12 X-H constraints (the same construction as the forces).
Prediction if the constraint explanation is right: "plain" fails for bonds
whose atoms carry a constrained hydrogen and passes for the two C=O bonds;
"projected" passes for all nine. Writes data/constraint_validation.json.
"""

import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from AlanineDipeptide.preprocessing import GAS_CONSTANT_KJ_MOL_K, TEMPERATURE_K, load_md

DIRECTORY = Path(__file__).resolve().parent
STRIDE = 10
CHUNK = 500
BLOCKS = 10
PASS_SIGMA = 4.0


def check(stride=STRIDE, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    xyz, forces, _, _, bonds, heavy = load_md()
    xyz, forces = xyz[::stride], forces[::stride]
    n, n_atoms = len(xyz), xyz.shape[1]
    beta = 1.0 / (GAS_CONSTANT_KJ_MOL_K * TEMPERATURE_K)
    bond_atoms = torch.as_tensor(bonds, device=device)

    def lengths(x, pairs):
        return torch.linalg.norm(x[pairs[:, 1]] - x[pairs[:, 0]], dim=1)

    results = {"plain": np.empty((n, len(heavy))), "projected": np.empty((n, len(heavy)))}
    for j, pair in enumerate(heavy):
        pair_t = torch.as_tensor(pair[None], device=device)

        def plain(x):
            return torch.func.jacrev(lambda y: lengths(y, pair_t))(x).reshape(1, -1)

        def projected(x):
            A = torch.cat([plain(x), torch.func.jacrev(lambda y: lengths(y, bond_atoms))(x).reshape(len(bonds), -1)], 0)
            e = torch.zeros(len(A), 1, dtype=x.dtype, device=x.device)
            e[0] = 1.0
            return (A.T @ torch.linalg.solve(A @ A.T, e)).T

        for name, field in (("plain", plain), ("projected", projected)):
            values = torch.func.vmap(field)
            derivative = torch.func.vmap(torch.func.jacfwd(field))
            for start in range(0, n, CHUNK):
                x = torch.as_tensor(xyz[start:start + CHUNK], dtype=torch.float64, device=device)
                F = torch.as_tensor(forces[start:start + CHUNK], dtype=torch.float64, device=device).reshape(len(x), -1)
                v = values(x)[:, 0]
                div = torch.diagonal(derivative(x).reshape(len(x), 3 * n_atoms, 3 * n_atoms), dim1=1, dim2=2).sum(-1)
                results[name][start:start + CHUNK, j] = (beta * (v * F).sum(-1) + div).cpu().numpy()
        print(f"  bond {pair.tolist()} done", flush=True)

    hydrogen_carriers = set(bonds.ravel().tolist())
    report, failures = {"stride": stride, "frames": n, "bonds": heavy.tolist()}, []
    for name, values in results.items():
        blocks = np.array([b.mean(0) for b in np.array_split(values, BLOCKS)])
        mean, error = values.mean(0), blocks.std(0, ddof=1) / np.sqrt(BLOCKS)
        report[name] = dict(mean=mean.tolist(), error=error.tolist())
        for pair, m, e in zip(heavy, mean, error):
            touches = bool(set(pair.tolist()) & hydrogen_carriers)
            print(f"{name:9s} bond {str(pair.tolist()):9s} {'(atom with constrained H)' if touches else '(no constrained H)':26s}"
                  f" E = {m:8.2f} +- {e:5.2f}  ({abs(m)/e:4.1f} sigma)")
        if name == "projected" and np.any(np.abs(mean) > PASS_SIGMA * error):
            failures.append("projected Stein identity")
    report["failures"] = failures
    output = DIRECTORY / "data" / "constraint_validation.json"
    output.write_text(json.dumps(report, indent=1))
    print(f"[{'FAIL' if failures else 'PASS'}] constraint-projected Stein identity holds for all heavy-atom bonds; saved {output}")
    return report


if __name__ == "__main__":
    sys.exit(1 if check()["failures"] else 0)
