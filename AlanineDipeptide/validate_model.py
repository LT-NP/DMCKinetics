"""Check a free-energy model against the 500 ns MD it was trained on.

Gates (references that do not use the network):
- populations of phi>0, alpha_R and beta against the MD frame counts
  (50 ns block errors), with the model integrated over the whole torus;
- Boltzmann weight of the model on (phi, psi) bins the MD never visited:
  FEM and DMC use the whole torus, so the model must not put weight where it
  has no data;
- Boltzmann-weighted RMS of beta*A against -ln(histogram) in well-sampled bins.
Reported, not gated: the least-squares Fourier fit to the same forces, the
original network, the MetaD free energy (the only reference for barriers and
unvisited regions), and relaxation-time ratios from a Markov state model.
"""

import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from AlanineDipeptide.force_matching.model import load_energy_model
from AlanineDipeptide.quantum import energy_values
from AlanineDipeptide.validate_forces import block_mean, fourier_fit, histogram_reference, regions

DIRECTORY = Path(__file__).resolve().parent
DATA = DIRECTORY / "data"
ORIGINAL_MODEL = DIRECTORY / "data" / "original" / "energy_model.pt"
METAD = ROOT / "AlanineDipeptideMetadynamics" / "data" / "results.npz"
FRAME_PS = 0.2
GATES = dict(population_points=3.0, phi_positive_sigma=2.0, unvisited_mass=0.01, rms_kt=0.25,
             sparse_excess=0.5, empty_frames_factor=2.0, empty_bin_frames=50.0)


def metad_free_energy(points):
    """MetaD Fourier free energy at ``points``, or None if that folder is unavailable.

    Used only for the reported (not gated) barrier comparison.
    """
    try:
        from AlanineDipeptideMetadynamics.energy import PeriodicFourierEnergy
    except ImportError:
        return None
    if not METAD.exists():
        return None
    saved = np.load(METAD, allow_pickle=False)
    energy = PeriodicFourierEnergy(**json.loads(str(saved["config"]))["energy"])
    energy.coefficients = saved["energy_coefficients"]
    return np.asarray(energy.predict(points), dtype=float)


def describe(beta_a, P, Q, n):
    """Whole-torus populations, mass on unvisited bins, RMS in sampled bins, barriers."""
    w = np.exp(-(beta_a - beta_a.min()))
    w /= w.sum()
    populations = {name: float(w[m].sum()) for name, m in regions(P, Q).items()}
    good = n >= 100
    p = n / n.sum()
    diff = beta_a[good] + np.log(p[good])
    diff -= np.average(diff, weights=p[good])
    rms = float(np.sqrt(np.average(diff ** 2, weights=p[good])))
    shifted = beta_a - beta_a.min()
    phi = P[:, 0]
    barriers = dict(phi0=float(shifted[np.argmin(np.abs(phi))].min()),
                    phi_pi=float(min(shifted[0].min(), shifted[-1].min())))
    return dict(populations=populations, unvisited_mass=float(w[n == 0].sum()), rms_vs_histogram_kt=rms,
                barriers_kt=barriers, phi_positive_minimum_kt=float(shifted[P > 0].min()))


def sparse_reference(z, bins=60):
    """Bin counts of the whole trajectory and of its two halves (60x60 grid)."""
    h = 2 * np.pi / bins
    k = (((z[:, 0] + np.pi) / h).astype(int) % bins) * bins + ((z[:, 1] + np.pi) / h).astype(int) % bins
    half = len(z) // 2
    counts = [np.bincount(part, minlength=bins * bins).reshape(bins, bins).astype(float)
              for part in (k, k[:half], k[half:])]
    n, n1, n2 = counts
    sparse = (n >= 1) & (n < 100)
    both = sparse & (n1 >= 1) & (n2 >= 1)
    halves = np.log(n1[both] / n1.sum()) - np.log(n2[both] / n2.sum())
    weights = n[both] / n[both].sum()
    # Frames that one half puts in bins the other half never visited, scaled to the full run.
    new_frames = 0.5 * (n2[n1 == 0].sum() / n2.sum() + n1[n2 == 0].sum() / n1.sum()) * n.sum()
    return dict(n=n, sparse=sparse, unvisited=n == 0,
                halves_rms=float(np.sqrt(np.average(halves ** 2, weights=weights))),
                halves_new_frames=float(new_frames))


def sparse_check(beta_a, P, reference):
    """Model occupancy against the MD in sparsely sampled and unvisited bins.

    The model probability is normalized over the whole torus, so its offset is
    fixed by the well-sampled bins; nothing is re-centred on the sparse bins.
    """
    n = reference["n"]
    w = np.exp(-(beta_a - beta_a.min()))
    w /= w.sum()
    sparse = reference["sparse"]
    residual = np.log(w[sparse]) - np.log(n[sparse] / n.sum())
    weights = n[sparse] / n[sparse].sum()
    line = sparse & (np.abs(P) < 2 * np.pi / 60 * 1.5)
    line_residual = np.log(w[line]) - np.log(n[line] / n.sum())
    expected = w[reference["unvisited"]] * n.sum()
    return dict(sparse_mean=float(np.average(residual, weights=weights)),
                sparse_rms=float(np.sqrt(np.average(residual ** 2, weights=weights))),
                phi0_line_mean=float(np.average(line_residual, weights=n[line])) if line.any() else float("nan"),
                unvisited_expected_frames=float(expected.sum()),
                unvisited_largest_bin_frames=float(expected.max()))


def msm_ratios(z, lags_ps=(10, 20, 50), bins=60):
    """Implied-timescale ratios t2/t1, t3/t1 of a grid MSM (reversible counts)."""
    h = 2 * np.pi / bins
    s = (((z[:, 0] + np.pi) / h).astype(int) % bins) * bins + ((z[:, 1] + np.pi) / h).astype(int) % bins
    used, s = np.unique(s, return_inverse=True)
    out = []
    for lag_ps in lags_ps:
        lag = int(round(lag_ps / FRAME_PS))
        C = np.zeros((len(used), len(used)))
        np.add.at(C, (s[:-lag], s[lag:]), 1)
        C += C.T
        pi = C.sum(1)
        mu = np.sort(np.linalg.eigvalsh(C / np.sqrt(pi[:, None] * pi[None, :])))[::-1][1:4]
        t = -lag_ps / np.log(mu)
        out.append(dict(lag_ps=lag_ps, t_ps=t.tolist(), t2_t1=t[1] / t[0], t3_t1=t[2] / t[0]))
    return out


def validate(model_path=DATA / "energy_model.pt", output=DATA / "model_validation.json",
             fem_file=None, msm=True, verbose=False):
    """Run the model gates; print only failed gates unless ``verbose``."""
    data = np.load(DATA / "trajectory.npz")
    z = data["dihedrals"].T
    P, Q, n = histogram_reference(z)
    grid = np.column_stack([P.ravel(), Q.ravel()])
    report, failures = {}, []
    say = print if verbose else (lambda *args, **kwargs: None)

    def gate(name, ok, detail):
        report.setdefault("gates", {})[name] = dict(passed=bool(ok), detail=detail)
        if verbose or not ok:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
        if not ok:
            failures.append(name)

    md_pop, md_err = {}, {}
    for name, mask in regions(z[:, 0], z[:, 1]).items():
        md_pop[name], md_err[name] = (float(v[0]) for v in block_mean(mask.astype(float)[:, None]))
    report["md"] = dict(populations=md_pop, errors=md_err)
    say("[info] MD frame counts      : " + " / ".join(
        f"{100*md_pop[r]:5.2f}+-{100*md_err[r]:.2f}" for r in md_pop) + " %  (phi>0 / alphaR / beta)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    surfaces = {
        "network": energy_values(load_energy_model(model_path, torch.device("cpu")), grid, chunk_size=4096),
        "Fourier force fit": fourier_fit(z, data["forces_cg_ref"].T, 10, np.ones(len(z)), device)(grid),
        "MetaD surface": metad_free_energy(grid),
    }
    if ORIGINAL_MODEL.exists():
        surfaces["original network"] = energy_values(load_energy_model(ORIGINAL_MODEL, torch.device("cpu")), grid,
                                                     chunk_size=4096)
    else:
        say("[info] original network not available; skipping that comparison")
    if surfaces["MetaD surface"] is None:
        del surfaces["MetaD surface"]
        say("[info] MetaD surface not available; skipping that comparison")
    report["models"] = {}
    for label, values in surfaces.items():
        entry = describe(np.asarray(values, dtype=float).reshape(P.shape), P, Q, n)
        report["models"][label] = entry
        say(f"[info] {label:21s}: " + " / ".join(f"{100*entry['populations'][r]:5.2f}" for r in md_pop)
            + f" %, unvisited mass {100*entry['unvisited_mass']:.2f}%, RMS vs histogram "
            f"{entry['rms_vs_histogram_kt']:.2f} kT, phi>0 minimum {entry['phi_positive_minimum_kt']:.2f} kT, "
            f"barriers phi=0 {entry['barriers_kt']['phi0']:.1f} / phi=pi {entry['barriers_kt']['phi_pi']:.1f} kT")

    model = report["models"]["network"]
    worst = max(abs(model["populations"][r] - md_pop[r]) for r in ("alphaR", "beta")) * 100
    gate("alphaR and beta populations match the MD", worst < GATES["population_points"],
         f"largest difference {worst:.2f} percentage points")
    deviation = abs(model["populations"]["phi>0"] - md_pop["phi>0"]) / md_err["phi>0"]
    gate("phi>0 population matches the MD", deviation < GATES["phi_positive_sigma"],
         f"{100*model['populations']['phi>0']:.2f}% vs {100*md_pop['phi>0']:.2f} +- {100*md_err['phi>0']:.2f}% "
         f"({deviation:.1f} sigma)")
    gate("no weight where the MD has no data", model["unvisited_mass"] < GATES["unvisited_mass"],
         f"{100*model['unvisited_mass']:.3f}% of the Boltzmann weight on unvisited bins")
    gate("free energy matches -ln(histogram)", model["rms_vs_histogram_kt"] < GATES["rms_kt"],
         f"RMS {model['rms_vs_histogram_kt']:.3f} kT in bins with >= 100 frames")

    # Sparse and empty bins (barriers, edges): compare with how well the two halves
    # of the MD reproduce each other there, since frames are time-correlated.
    reference = sparse_reference(z)
    sparse = sparse_check(np.asarray(surfaces["network"], dtype=float).reshape(P.shape), P, reference)
    report["sparse"] = dict(model=sparse, md_halves=dict(rms=reference["halves_rms"],
                                                          new_frames=reference["halves_new_frames"]))
    # Each half has twice the variance of the full run, and their difference
    # twice that again, so the full run's own noise is about half the half-half RMS.
    floor = 0.5 * reference["halves_rms"]
    excess = float(np.sqrt(max(sparse["sparse_rms"] ** 2 - floor ** 2, 0.0)))
    sparse.update(noise_floor=floor, excess_over_noise=excess)
    gate("occupancy of sparsely sampled bins matches the MD", excess < GATES["sparse_excess"],
         f"RMS of ln(model/MD) over {int(reference['sparse'].sum())} bins with 1-99 frames {sparse['sparse_rms']:.2f} "
         f"(mean {sparse['sparse_mean']:+.2f}; along phi~0 {sparse['phi0_line_mean']:+.2f}); MD noise floor "
         f"{floor:.2f} (half of the {reference['halves_rms']:.2f} between halves), so the model error there "
         f"is about {excess:.2f} kT")
    allowed = GATES["empty_frames_factor"] * reference["halves_new_frames"]
    gate("no frames predicted where the MD saw none",
         sparse["unvisited_expected_frames"] < allowed
         and sparse["unvisited_largest_bin_frames"] < GATES["empty_bin_frames"],
         f"model expects {sparse['unvisited_expected_frames']:.0f} frames in the {int(reference['unvisited'].sum())} "
         f"empty bins (largest bin {sparse['unvisited_largest_bin_frames']:.0f}); one MD half puts "
         f"{reference['halves_new_frames']:.0f} frames in bins the other half never visited")

    if msm:
        report["msm"] = msm_ratios(z)
        for entry in report["msm"]:
            say(f"[info] MSM lag {entry['lag_ps']:3d} ps: t1 {entry['t_ps'][0]:.0f} ps, "
                f"t2/t1 {entry['t2_t1']:.4f}, t3/t1 {entry['t3_t1']:.4f}")
    if fem_file is not None and Path(fem_file).exists():
        rates = np.load(fem_file)["rates"]
        report["fem_ratios"] = dict(t2_t1=rates[1] / rates[2], t3_t1=rates[1] / rates[3])
        say(f"[info] FEM of this model: t2/t1 {report['fem_ratios']['t2_t1']:.4f}, "
            f"t3/t1 {report['fem_ratios']['t3_t1']:.4f}")
    report["failures"] = failures
    if output is not None:
        Path(output).write_text(json.dumps(report, indent=1, default=float))
        say(f"Saved {output}; {len(failures)} failed gate(s)", flush=True)
    return report


if __name__ == "__main__":
    sys.exit(1 if validate(verbose="--verbose" in sys.argv[1:])["failures"] else 0)
