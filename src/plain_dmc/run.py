"""Plain (unguided) branching DMC for a two-angle alanine model on the GPU.

Same Hamiltonian, move and branching as the production CPU DMC:

    x' = x + dt/beta div a(x) + sqrt(2 dt/beta) chol(a(x)) xi
    weight = exp(-dt (V_q(x) + V_q(x')) / 2), systematic resampling to N each step.

No trial wavefunction and no importance sampling. Several independent
populations start from a uniform draw on the torus. After a burn-in, walker
snapshots are pooled into reversible gEDMD (complete Fourier basis) with the
half-Boltzmann weights exp(-beta A / 2). Pooled sums are kept per replica and
per time window so drift can be checked.

The step runs as one fused Triton kernel (``kernels.py``) and the pooling uses
Fourier moments (``moments.py``); see their docstrings.
"""

import json
from pathlib import Path
import time

import numpy as np
import torch

from periodic_gedmd import PeriodicFourierBasis
from plain_dmc.fields import ENERGY, TENSOR, dmc_grids, target_grid
from plain_dmc.kernels import FusedPlainDMC
from plain_dmc.moments import MomentPooledGedmd
from plain_dmc.spline import FastSplineTable


def to_list(value):
    return np.asarray(value).tolist()


def json_settings(args):
    """The run settings as JSON-safe values (paths become strings)."""
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def add_run_arguments(parser, *, walkers, total_time, burn_in, windows, seed, output):
    parser.add_argument("--walkers", type=int, default=walkers, help="walkers per population")
    parser.add_argument("--replicas", type=int, default=4, help="independent populations")
    parser.add_argument("--total-time", type=float, default=total_time)
    parser.add_argument("--burn-in", type=float, default=burn_in)
    parser.add_argument("--dt-factor", type=float, default=1.0, help="multiple of the production timestep")
    parser.add_argument("--pool-interval", type=float, default=0.05)
    parser.add_argument("--windows", type=int, default=windows, help="pooling windows after burn-in")
    parser.add_argument("--report-interval", type=float, default=0.25)
    parser.add_argument("--snapshot-interval", type=float, default=0.5)
    parser.add_argument("--fourier-order", type=int, default=10)
    parser.add_argument("--sort-interval", type=int, default=100,
                        help="steps between spatial re-sorting of the walkers (cache locality only)")
    parser.add_argument("--seed", type=int, default=seed)
    parser.add_argument("--device")
    parser.add_argument("--output", type=Path, default=output)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing results.npz")


def check_output(args):
    if (args.output / "results.npz").exists() and not args.overwrite:
        raise SystemExit(f"{args.output / 'results.npz'} exists; pass --overwrite or a different --output.")


def run_plain_dmc(context, args, output, *, label):
    """Run plain branching DMC for one model and pool its snapshots into gEDMD.

    ``context`` is a model description (see ``fields.py``); ``args`` holds the
    run settings (replicas, walkers, total_time, burn_in, dt_factor,
    pool_interval, windows, report_interval, snapshot_interval, fourier_order,
    sort_interval, seed, device). Writes history.json, snapshots/ and
    results.npz into ``output``.
    """
    device = torch.device(args.device or "cuda")
    beta = float(context["beta"])
    grids = dmc_grids(context)
    table = FastSplineTable(grids, device=device)

    R, N = args.replicas, args.walkers
    dt = context["config"]["time_step_normalized"] / context["scale"] * args.dt_factor
    steps = int(round(args.total_time / dt))
    burn = int(round(args.burn_in / dt))
    pool_every = max(1, int(round(args.pool_interval / dt)))
    report_every = max(1, int(round(args.report_interval / dt)))
    snapshot_every = max(1, int(round(args.snapshot_interval / dt)))
    windows = np.linspace(burn, steps, args.windows + 1).round().astype(int)
    seed = args.seed

    output = Path(output)
    (output / "snapshots").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dmc = FusedPlainDMC(grids, beta=beta, dt=dt, R=R, N=N, seed=seed, device=device)
    dmc.initialize(rng.uniform(-np.pi, np.pi, (R * N, 2)))
    modes = PeriodicFourierBasis(args.fourier_order).modes
    a0 = context["models"]["constant"].tensor
    pools = [[MomentPooledGedmd(modes, a0, beta=beta, device=device) for _ in range(R)]
             for _ in range(args.windows)]
    log_growth_burn = torch.zeros(R, dtype=torch.float64, device=device)

    z, amplitude, equilibrium = target_grid(context)
    targets = dict(amplitude_phi_positive=float(amplitude[z[:, 0] > 0].sum()),
                   boltzmann_phi_positive=float(equilibrium[z[:, 0] > 0].sum()))
    fem = np.asarray(context["references"]["tensor"])
    history = dict(case=label, settings=json_settings(args) | dict(seed=seed, time_step=dt, steps=steps),
                   targets=targets, fem_tensor_rates=to_list(fem),
                   time=[], amplitude_phi_positive=[], boltzmann_phi_positive=[],
                   pooled_tensor_rates=[], growth_energy=[])
    if "constant" in context["references"]:
        history["fem_constant_rates"] = to_list(context["references"]["constant"])

    def fractions(x, F):
        positive = (x[:, 0] > 0).double().view(R, N)
        w = torch.exp(-0.5 * beta * F[:, ENERGY].double()).view(R, N)
        return positive.mean(1).cpu().numpy(), ((w * positive).sum(1) / w.sum(1)).cpu().numpy()

    def combined_rates():
        filled = [p for window in pools for p in window if p.snapshots]
        if not filled:
            return np.full(8, np.nan)
        return filled[0].merged(filled).rates("tensor")[0]

    print(f"{label}: {R} x {N} walkers, dt={dt:.4g}, {steps} steps to t={steps*dt:.3g}, "
          f"burn-in {burn*dt:.3g}, uniform start. Targets: amplitude phi>0 "
          f"{targets['amplitude_phi_positive']:.4f}, Boltzmann {targets['boltzmann_phi_positive']:.4f}", flush=True)
    started = last = time.monotonic()
    k = 0
    while k < steps:
        upcoming = [steps] + [e for e in (burn, 4000) if e > k]
        upcoming += [(k // m + 1) * m for m in (args.sort_interval, pool_every, snapshot_every, report_every)]
        target = min(upcoming)
        dmc.run(target - k, block=args.sort_interval)
        k = target
        if k == burn:
            log_growth_burn = dmc.log_growth.clone()
        if k % args.sort_interval == 0:
            dmc.sort()
        observe = (k > burn and k % pool_every == 0) or k == 4000 or k % snapshot_every == 0 \
            or k % report_every == 0 or k == steps
        if not observe:
            continue
        x = dmc.walkers()
        F = table(x)
        if k > burn and k % pool_every == 0:
            w = int(np.searchsorted(windows, k, side="left")) - 1
            w = min(max(w, 0), args.windows - 1)
            log_weight_b = (-0.5 * beta * F[:, ENERGY]).view(R, N)
            for r in range(R):
                sl = slice(r * N, (r + 1) * N)
                pools[w][r].add(x[sl], F[sl, TENSOR], log_weight_b[r])
        if k == 4000:
            amp, boltz = fractions(x, F)
            print(f"  step 4000 (t={k*dt:.4f}) check: raw phi>0 {np.round(amp, 4)}, "
                  f"reweighted {np.round(boltz, 4)}", flush=True)
        if k % snapshot_every == 0 or k == steps:
            np.savez_compressed(output / "snapshots" / f"t_{k*dt:08.3f}.npz",
                                walkers=x.view(R, N, 2).cpu().numpy(), time=k * dt, step=k)
        if k % report_every == 0 or k == steps:
            amp, boltz = fractions(x, F)
            rates = combined_rates()
            energy = ((-(dmc.log_growth - log_growth_burn) / ((k - burn) * dt)).cpu().numpy()
                      if k > burn else np.full(R, np.nan))
            history["time"].append(k * dt)
            history["amplitude_phi_positive"].append(to_list(amp))
            history["boltzmann_phi_positive"].append(to_list(boltz))
            history["pooled_tensor_rates"].append(to_list(rates))
            history["growth_energy"].append(to_list(energy))
            history["elapsed_seconds"] = time.monotonic() - started
            (output / "history.json").write_text(json.dumps(history))
            if time.monotonic() - last > 60 or k == steps:
                print(f"t={k*dt:.2f} Boltzmann phi>0 {np.round(boltz, 4)} lambda_1-3 {np.round(rates[1:4], 4)} "
                      f"E0 {np.round(energy, 2)} [{(time.monotonic()-started)/60:.1f} min]", flush=True)
                last = time.monotonic()

    results = dict(fem_tensor_rates=fem, windows_time=windows * dt)
    for label in ("tensor", "constant"):
        per = np.array([[pools[w][r].rates(label)[0] for r in range(R)] for w in range(args.windows)])
        window_pooled = np.array([pools[w][0].merged(pools[w]).rates(label)[0] for w in range(args.windows)])
        everything = [p for window in pools for p in window]
        results[f"{label}_rates_window_replica"] = per
        results[f"{label}_rates_window"] = window_pooled
        results[f"{label}_rates"] = everything[0].merged(everything).rates(label)[0]
    if "constant" in context["references"]:
        results["fem_constant_rates"] = np.asarray(context["references"]["constant"])
    results["final_walkers"] = x.view(R, N, 2).cpu().numpy()
    results["growth_energy"] = (-(dmc.log_growth - log_growth_burn) / ((steps - burn) * dt)).cpu().numpy()
    np.savez_compressed(output / "results.npz", **results)
    elapsed = time.monotonic() - started
    print(f"done in {elapsed/60:.1f} min. Pooled fitted-tensor rates vs FEM:", flush=True)
    for j in range(1, 4):
        print(f"  lambda_{j}: {results['tensor_rates'][j]:.4f}  FEM {fem[j]:.4f}  "
              f"{results['tensor_rates'][j]/fem[j]-1:+.1%}  windows {np.round(results['tensor_rates_window'][:, j], 4)}")
    print(f"  growth energy per replica {np.round(results['growth_energy'], 3)} (exact 0)", flush=True)

