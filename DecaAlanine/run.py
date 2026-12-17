"""One exact-trial DMC population of the deca-alanine model, with recordings.

    python DecaAlanine/run.py NAME [--seed S] [--euler] [--state] [--no-branching]

The four run names in the README use the fine-tuned network and paper
sampling settings. Other names use the original network by default.

Writes ``data/runs/NAME.npz`` with, every ``--record`` time units:

- ``helix_mean``, ``torsion_mean`` (population means of the helix count and
  of cos/sin of every torsion);
- ``tracked``: the angles of the first ``--tracked`` walkers (trajectories for
  time correlations);
- ``snapshots``: the angles of ``--snapshot-walkers`` walkers chosen at random
  once (for gEDMD), every ``--snapshot-every`` records.

Starts: ``train`` (MD frames of runs 0-4, as the original DMC), ``heldout``
(runs 5-7), ``helix`` (all residues at phi, psi = -57, -47 degrees),
``extended`` (-75, 145), ``uniform`` (uniform on the torus). The helix and
extended starts get 10 degrees of Gaussian noise.

By default every step evaluates the local energy and branches (reweights and
resamples the walkers), as in standard DMC; ``--no-branching`` skips it.
"""

import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from DecaAlanine import PAPER_RUNS
from DecaAlanine.sampler import ExactTrialSampler, helix_counts_torch, load_model, original_local_energy

RUN_DIR = Path(__file__).resolve().parent / "data" / "runs"
TRAIN_RUNS, HELDOUT_RUNS = (0, 1, 2, 3, 4), (5, 6, 7)


def md_angles(runs):
    from DecaAlanine.inputs import MD_DIR, RUN_SPLIT, TEMPERATURE_K
    from DecaAlanine.preprocessing import score_angles
    split = {"train": RUN_SPLIT["train"], "heldout": tuple(r for r in range(8) if r not in RUN_SPLIT["train"])}
    angles, _, _ = score_angles(MD_DIR, split, TEMPERATURE_K)
    return angles[runs]


def initial_walkers(start, n, rng):
    if start in ("train", "heldout"):
        frames = md_angles(start)
        return frames[rng.choice(len(frames), n, replace=True)]
    if start == "uniform":
        return rng.uniform(-np.pi, np.pi, (n, 16)).astype(np.float32)
    phi, psi = {"helix": (-57.0, -47.0), "extended": (-75.0, 145.0)}[start]
    centre = np.radians(np.r_[np.full(8, phi), np.full(8, psi)])
    walkers = centre + np.radians(10.0) * rng.standard_normal((n, 16))
    return (np.remainder(walkers + np.pi, 2 * np.pi) - np.pi).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("--start", default="train", choices=("train", "heldout", "helix", "extended", "uniform", "file"))
    parser.add_argument("--start-file", default=None, help="With --start file: .npy of walkers, or a run .npz (final_walkers).")
    parser.add_argument("--walkers", type=int)
    parser.add_argument("--time", type=float)
    parser.add_argument("--dt-factor", type=float, default=16.0, help="Multiple of the original time step.")
    parser.add_argument("--euler", action="store_true", help="Plain Euler move (no Metropolis test).")
    parser.add_argument("--state", action="store_true", help="State-dependent diffusion s(z) a0.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--record", type=float)
    parser.add_argument("--tracked", type=int)
    parser.add_argument("--snapshot-walkers", type=int, default=20_000)
    parser.add_argument("--snapshot-every", type=int)
    parser.add_argument("--branching", action=argparse.BooleanOptionalAction, default=True,
                        help="Evaluate the Hutchinson local energy and branch every step (default); "
                             "--no-branching skips it.")
    parser.add_argument("--weights", default=None, help="Network weights to use for this run.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    paper = args.name in PAPER_RUNS
    if args.walkers is None:
        args.walkers = 25_000 if paper else 100_000
    if args.time is None:
        args.time = 40.0 if paper else 10.0
    if args.record is None:
        args.record = 0.25 if paper else 0.05
    if args.tracked is None:
        args.tracked = 1000 if paper else 2000
    if args.snapshot_every is None:
        args.snapshot_every = 4 if paper else 5
    if paper and args.weights is None:
        args.weights = "DecaAlanine/data/ml/finetune_a/final.pt"

    output = RUN_DIR / f"{args.name}.npz"
    if output.exists() and not args.overwrite:
        raise SystemExit(f"{output} exists; pass --overwrite")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    model, dataset, base_dt = load_model(weights=args.weights)
    rng = np.random.default_rng(args.seed)
    if args.start == "file":
        source = np.load(args.start_file)
        pool = source["final_walkers"] if hasattr(source, "files") else source
        walkers = pool[rng.choice(len(pool), args.walkers, replace=len(pool) < args.walkers)].astype(np.float32)
    else:
        walkers = initial_walkers(args.start, args.walkers, rng)
    dt = args.dt_factor * base_dt
    coefficients = dataset["state_coefficients"] if args.state else None
    local_energy = (original_local_energy(model, dataset["a0"], state_coefficients=coefficients, seed=args.seed + 1)
                    if args.branching else None)
    sampler = ExactTrialSampler(model, dataset["a0"], time_step=dt, metropolis=not args.euler,
                                state_coefficients=coefficients, seed=args.seed + 1000,
                                local_energy=local_energy, branching=args.branching)
    sampler.start(walkers)
    record_steps = max(1, int(round(args.record / dt)))
    n_records = int(round(args.time / (record_steps * dt)))
    snapshot_rows = torch.as_tensor(np.sort(rng.choice(args.walkers, min(args.snapshot_walkers, args.walkers),
                                                       replace=False)), device=sampler.device)

    def observe(points):
        return (helix_counts_torch(points).float().mean().item(),
                torch.cat((torch.cos(points), torch.sin(points)), 1).mean(0).cpu().numpy())

    times, helix, torsion, tracked, snapshots, snapshot_times, acceptance = [], [], [], [], [], [], []
    h, t_mean = observe(sampler.walkers)
    times.append(0.0), helix.append(h), torsion.append(t_mean)
    tracked.append(sampler.walkers[:args.tracked].cpu().numpy())
    started = time.monotonic()
    for record in range(1, n_records + 1):
        for _ in range(record_steps):
            sampler.step()
        h, t_mean = observe(sampler.walkers)
        times.append(record * record_steps * dt), helix.append(h), torsion.append(t_mean)
        acceptance.append(sampler.acceptance)
        tracked.append(sampler.walkers[:args.tracked].cpu().numpy())
        if record % args.snapshot_every == 0:
            snapshots.append(sampler.walkers[snapshot_rows].cpu().numpy())
            snapshot_times.append(times[-1])
        if record % max(1, n_records // 20) == 0 or record == n_records:
            branching = (f", max |E_L| {sampler.local_energy_max:.3g}, min ESS {sampler.ess_min:.1f}"
                         if sampler.local_energy is not None else "")
            print(f"{args.name}: t = {times[-1]:.3f}, helix {h:.4f}, acceptance {sampler.acceptance:.4f}"
                  f"{branching}, {time.monotonic() - started:.0f} s", flush=True)
    partial = output.with_name(output.stem + ".partial.npz")  # renamed when complete
    np.savez_compressed(
        partial, times=np.array(times), helix_mean=np.array(helix), torsion_mean=np.array(torsion),
        tracked=np.array(tracked, dtype=np.float32), snapshots=np.array(snapshots, dtype=np.float32),
        snapshot_times=np.array(snapshot_times), acceptance=np.array(acceptance),
        final_walkers=sampler.walkers.cpu().numpy(), time_step=np.array(dt),
        settings=np.array(json.dumps(vars(args))),
    )
    partial.replace(output)
    print(f"Saved {output} ({time.monotonic() - started:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
