"""Model-free checks of the coarse forces in data/trajectory.npz.

Every check compares the forces with something they must satisfy and that does
not depend on how they were computed:

1. Control: the original estimator recomputed here equals the saved
   ``AlanineDipeptide/data/original`` forces, and the dihedrals agree. This is a
   comparison with the earlier KVN pipeline and is skipped when that folder is
   absent.
2. The MD really constrains every X-H bond (bond lengths do not fluctuate).
3. Zero-mean identity. f estimates d ln p / dz, and on a periodic angle
   E[d ln p / dz] = integral dp/dz = 0, so the trajectory average must vanish.
4. The bin-averaged force must equal the gradient of ln(histogram) in
   well-sampled bins (two independent estimates of the same quantity).
5. A periodic Fourier free energy fitted to the forces alone (least squares,
   orders 6 and 10) must reproduce the histogram populations and shape.

Writes data/force_validation.json and exits with status 1 if a gate fails.
"""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from periodic_gedmd import PeriodicFourierBasis

DIRECTORY = Path(__file__).resolve().parent
TRAJECTORY = DIRECTORY / "data" / "trajectory.npz"
ORIGINAL = DIRECTORY / "data" / "original" / "trajectory.npz"
BLOCKS = 10                  # 50 ns blocks for error bars (frames are correlated)
SAMPLED = 2000               # counts for a "well-sampled" 36x36 bin
GATES = dict(control_median=0.02, constraint_std_nm=1e-3, mean_sigma=3.0,
             force_rms=0.3, force_bias=0.1, fit_rms_kt=0.2, fit_population_points=3.0)


def regions(phi, psi):
    """phi > 0 (alpha_L / C7ax), alpha_R, and beta / C7eq / PII."""
    left = phi > 0
    alpha_r = ~left & (psi > -2.0) & (psi < 1.0)
    return {"phi>0": left, "alphaR": alpha_r, "beta": ~left & ~alpha_r}


def block_mean(values, blocks=BLOCKS):
    means = np.array([v.mean(0) for v in np.array_split(values, blocks)])
    return values.mean(0), means.std(0, ddof=1) / np.sqrt(blocks)


def histogram_gradient_check(z, f, bins=36):
    h = 2 * np.pi / bins
    k = (((z[:, 0] + np.pi) / h).astype(int) % bins) * bins + ((z[:, 1] + np.pi) / h).astype(int) % bins
    n = np.bincount(k, minlength=bins * bins).reshape(bins, bins).astype(float)
    mean_force = np.stack([np.bincount(k, f[:, i], minlength=bins * bins).reshape(bins, bins)
                           for i in range(2)]) / np.maximum(n, 1)
    density = gaussian_filter(n, 0.7, mode="wrap") + 1e-12
    log_p = np.log(density)
    grad = np.stack([(np.roll(log_p, -1, a) - np.roll(log_p, 1, a)) / (2 * h) for a in (0, 1)])
    smoothed = np.stack([gaussian_filter(mean_force[i] * n, 0.7, mode="wrap") / density for i in range(2)])
    good = n >= SAMPLED
    w = n[good] / n[good].sum()
    diff = [smoothed[i][good] - grad[i][good] for i in range(2)]
    return ([float(np.sqrt(np.average(d ** 2, weights=w))) for d in diff],
            [float(np.average(d, weights=w)) for d in diff])


def fourier_fit(z, f, order, weights, device):
    """Least-squares periodic Fourier beta*A with -grad(beta A) ~ f."""
    modes = torch.as_tensor(PeriodicFourierBasis(order).modes, dtype=torch.float64, device=device)
    p = 2 * len(modes)
    normal = torch.zeros(p, p, dtype=torch.float64, device=device)
    rhs = torch.zeros(p, dtype=torch.float64, device=device)
    for s in range(0, len(z), 50_000):
        zz = torch.as_tensor(z[s:s + 50_000], device=device)
        ff = torch.as_tensor(f[s:s + 50_000], device=device).reshape(-1)
        ww = torch.as_tensor(weights[s:s + 50_000], device=device).repeat_interleave(2)
        phase = zz @ modes.T
        grad = torch.cat([-torch.sin(phase)[..., None] * modes, torch.cos(phase)[..., None] * modes], 1)
        design = -grad.permute(0, 2, 1).reshape(-1, p)
        normal += (design * ww[:, None]).T @ design
        rhs += (design * ww[:, None]).T @ ff
    ridge = 1e-8 * torch.trace(normal) / p
    coefficients = torch.linalg.solve(normal + ridge * torch.eye(p, dtype=torch.float64, device=device), rhs)

    def predict(points):
        phase = torch.as_tensor(points, device=device) @ modes.T
        return (torch.cat([torch.cos(phase), torch.sin(phase)], 1) @ coefficients).cpu().numpy()
    return predict


def histogram_reference(z, bins=60):
    h = 2 * np.pi / bins
    centres = -np.pi + (np.arange(bins) + 0.5) * h
    P, Q = np.meshgrid(centres, centres, indexing="ij")
    n, _, _ = np.histogram2d(z[:, 0], z[:, 1], bins=bins, range=[[-np.pi, np.pi]] * 2)
    return P, Q, n


def compare_free_energy(beta_a, P, Q, n):
    """Populations on visited bins and Boltzmann-weighted RMS vs -ln(histogram)."""
    visited = n > 0
    with np.errstate(over="ignore"):  # unvisited bins may overflow; np.where zeroes them
        w = np.where(visited, np.exp(-(beta_a - beta_a[visited].min())), 0.0)
    w /= w.sum()
    populations = {name: float(w[m].sum()) for name, m in regions(P, Q).items()}
    good = n >= 100
    p = n / n.sum()
    diff = beta_a[good] + np.log(p[good])
    diff -= np.average(diff, weights=p[good])
    return populations, float(np.sqrt(np.average(diff ** 2, weights=p[good])))


def validate(trajectory=TRAJECTORY, device=None, verbose=False):
    """Run the force gates; print only failed gates unless ``verbose``."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = np.load(trajectory)
    z = data["dihedrals"].T
    report, failures = {}, []
    say = print if verbose else (lambda *args, **kwargs: None)

    def gate(name, ok, detail):
        report.setdefault("gates", {})[name] = dict(passed=bool(ok), detail=detail)
        if verbose or not ok:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
        if not ok:
            failures.append(name)

    if ORIGINAL.exists():
        original = np.load(ORIGINAL)
        control = np.abs(data["forces_cg_original"] - original["forces_cg_ref"])
        dihedral = np.abs(np.angle(np.exp(1j * (data["dihedrals"] - original["dihedrals"]))))
        gate("control reproduces the original forces", np.median(control) < GATES["control_median"]
             and dihedral.max() < 1e-4,
             f"median |diff| {np.median(control):.4f}, 99.9% {np.quantile(control, 0.999):.3f} "
             f"(original forces were float32), max dihedral diff {dihedral.max():.1e} rad")
    else:
        say(f"[info] {ORIGINAL} not available; skipping the control against the original forces", flush=True)

    # Stein identity E[beta F.grad r + 4/r] = 0 for a bond length r. It needs the total
    # force, so it can only hold for bonds whose atoms carry no constrained hydrogen
    # (the two C=O bonds); the others show the missing constraint forces directly.
    stein_mean, stein_error = block_mean(data["heavy_bond_stein"].T.astype(np.float64))
    carriers = set(np.ravel(json.loads(str(data["metadata"]))["constrained_bonds"]).tolist())
    free = np.array([not (set(pair) & carriers) for pair in data["heavy_bonds"].tolist()])
    sigma = np.abs(stein_mean) / stein_error
    report["heavy_bond_stein"] = dict(bonds=data["heavy_bonds"].tolist(), mean=stein_mean.tolist(),
                                      error=stein_error.tolist(), free_of_constraints=free.tolist())
    gate("positions and forces are paired and in consistent units", np.all(sigma[free] < 4.0),
         f"Stein identity on the {free.sum()} heavy bonds without constrained H: "
         f"{np.round(stein_mean[free], 2)} +- {np.round(stein_error[free], 2)} nm^-1 (terms are of order 30)")
    say(f"[info] same identity on the {(~free).sum()} bonds next to constrained H (expected to fail): "
        f"{np.round(stein_mean[~free], 1)} +- {np.round(stein_error[~free], 1)}")

    std = data["xh_bond_lengths"].astype(np.float64).std(axis=1)
    gate("all X-H bonds are constrained in the MD", std.max() < GATES["constraint_std_nm"],
         f"X-H bond-length std {std.min():.5f}-{std.max():.5f} nm (xtc precision 0.001 nm; "
         f"unconstrained heavy-atom bonds fluctuate by 0.0025-0.003 nm)")

    for key, label in (("forces_cg_original", "original"), ("forces_cg_ref", "constraint-aware")):
        mean, error = block_mean(data[key].T)
        report[f"mean_{label}"] = dict(mean=mean.tolist(), error=error.tolist())
        rms, bias = histogram_gradient_check(z, data[key].T)
        report[f"histogram_gradient_{label}"] = dict(rms=rms, bias=bias)
        if label == "original":
            say(f"[info] original estimator: E[f] = {np.round(mean, 3)} +- {np.round(error, 3)}; "
                f"force vs ln-histogram gradient RMS {np.round(rms, 2)}, bias {np.round(bias, 2)}")
            continue
        gate("zero-mean identity E[f] = 0", np.all(np.abs(mean) < GATES["mean_sigma"] * error),
             f"E[f] = {np.round(mean, 3)} +- {np.round(error, 3)} (block errors, {BLOCKS} x 50 ns)")
        gate("bin-mean force equals ln-histogram gradient", max(rms) < GATES["force_rms"]
             and max(map(abs, bias)) < GATES["force_bias"],
             f"RMS {np.round(rms, 3)}, bias {np.round(bias, 3)} per rad in bins with >= {SAMPLED} frames")

    P, Q, n = histogram_reference(z)
    md_regions = regions(z[:, 0], z[:, 1])
    md_pop, md_err = {}, {}
    for name, mask in md_regions.items():
        md_pop[name], md_err[name] = (float(v[0]) for v in block_mean(mask.astype(float)[:, None]))
    report["md_populations"] = dict(value=md_pop, error=md_err)
    say("[info] MD histogram populations: " + ", ".join(
        f"{k} {100*md_pop[k]:.2f} +- {100*md_err[k]:.2f}%" for k in md_pop))
    bins = 60
    h = 2 * np.pi / bins
    k = (((z[:, 0] + np.pi) / h).astype(int) % bins) * bins + ((z[:, 1] + np.pi) / h).astype(int) % bins
    count_weights = np.bincount(k, minlength=bins * bins)[k] ** -0.5
    grid = np.column_stack([P.ravel(), Q.ravel()])
    fits = {}
    for key, label in (("forces_cg_original", "original"), ("forces_cg_ref", "constraint-aware")):
        for order in (6, 10):
            for wname, weights in (("uniform", np.ones(len(z))), ("count^-1/2", count_weights)):
                predict = fourier_fit(z, data[key].T, order, weights, device)
                pops, rms = compare_free_energy(predict(grid).reshape(P.shape), P, Q, n)
                fits[f"{label}/order{order}/{wname}"] = dict(populations=pops, rms_kt=rms)
                say(f"[info] Fourier fit {label:16s} order {order:2d} {wname:10s}: " + " / ".join(
                    f"{100*pops[r]:5.2f}" for r in pops) + f" %   RMS vs histogram {rms:.2f} kT")
    report["fourier_fits"] = fits
    main = fits["constraint-aware/order10/uniform"]
    worst = max(abs(main["populations"][r] - md_pop[r]) for r in ("alphaR", "beta")) * 100
    gate("forces alone reproduce the histogram (Fourier order 10)",
         main["rms_kt"] < GATES["fit_rms_kt"] and worst < GATES["fit_population_points"],
         f"RMS {main['rms_kt']:.2f} kT; alphaR/beta within {worst:.1f} points; phi>0 "
         f"{100*main['populations']['phi>0']:.2f}% vs MD {100*md_pop['phi>0']:.2f} +- {100*md_err['phi>0']:.2f}% "
         "(phi>0 is reported, not gated: the barrier region is sparsely sampled)")
    report["failures"] = failures
    output = trajectory.parent / "force_validation.json"
    output.write_text(json.dumps(report, indent=1))
    say(f"Saved {output}; {len(failures)} failed gate(s)", flush=True)
    return report


if __name__ == "__main__":
    sys.exit(1 if validate(verbose="--verbose" in sys.argv[1:])["failures"] else 0)
