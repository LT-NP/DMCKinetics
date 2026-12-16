"""Run the shared repetition schedule and retain accepted estimates and failures."""

import json
import multiprocessing
import os

import numpy as np
from tqdm import tqdm

# The estimate of the running sweep. Forked workers inherit it, so it may be a closure.
_ESTIMATE = None


def _run_one(job):
    """Run one estimate in a worker with a single BLAS thread; return the result or the error."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        try:
            return _ESTIMATE(*job), None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"


def _run_all(jobs, estimate, workers):
    """Yield (result, error) for every job, in order.

    Each run seeds its own random state, so running them in separate processes
    gives the same numbers as running them one after another.
    """
    global _ESTIMATE
    workers = os.cpu_count() if workers is None else int(workers)
    if workers <= 1 or "fork" not in multiprocessing.get_all_start_methods():
        for job in jobs:
            try:
                yield estimate(*job), None
            except Exception as exc:
                yield None, f"{type(exc).__name__}: {exc}"
        return
    _ESTIMATE = estimate
    try:
        with multiprocessing.get_context("fork").Pool(min(workers, len(jobs))) as pool:
            yield from pool.imap(_run_one, jobs)
    finally:
        _ESTIMATE = None


def run_convergence(betas, config, estimate, workers=None):
    """Evaluate estimate(beta, tau, seed), rejecting invalid rates and low ESS.

    The runs are independent and are spread over ``workers`` processes (default:
    all CPU cores); ``workers=1`` runs them one after another in this process.
    """
    shape = (len(betas), len(config["tau_values"]), config["n_repetitions"])
    times = np.full(shape, np.nan)
    stored_modes = config.get("n_spectrum_modes_to_store", 8)
    rates = np.full((*shape, stored_modes), np.nan)
    ess = np.full(shape, np.nan)
    energies = np.full(shape, np.nan)
    seeds = np.empty(shape, dtype=np.int64)
    failures = np.full(shape, "", dtype="U1024")
    indices = list(np.ndindex(shape))
    jobs = []
    for b, t, r in indices:
        seed = config["seed"] + 10_000 * b + 100 * t + r
        seeds[b, t, r] = seed
        jobs.append((float(betas[b]), float(config["tau_values"][t]), seed))
    outcomes = _run_all(jobs, estimate, workers)
    for (b, t, r), (result, error) in tqdm(zip(indices, outcomes), total=len(jobs), desc="DMC relaxation sweep"):
        try:
            if error is not None:
                raise RuntimeError(error)
            ess[b, t, r] = result["ess_fraction"]
            if not np.isfinite(result["ess_fraction"]) or result["ess_fraction"] < config["min_ess_fraction"]:
                raise ValueError(f"ESS below {config['min_ess_fraction']:.0%}: {result['ess_fraction']}")
            spectrum = np.asarray(result["rates"], dtype=float)
            positive = spectrum[np.isfinite(spectrum) & (spectrum > 1e-10)]
            if positive.size == 0:
                raise ValueError("No finite positive relaxation rate.")
            times[b, t, r] = 1.0 / positive[0]
            n_modes = min(stored_modes, spectrum.size)
            rates[b, t, r, :n_modes] = spectrum[:n_modes]
            energies[b, t, r] = result["tail_reference_energy"]
        except Exception as exc:
            # Record the failure and leave its estimate as NaN.
            failures[b, t, r] = error if error is not None else f"{type(exc).__name__}: {exc}"
    accepted = np.isfinite(times)
    print(f"DMC runs: {accepted.sum()} accepted, {(~accepted).sum()} discarded")
    if np.any(~accepted):
        reasons, counts = np.unique(failures[~accepted], return_counts=True)
        for reason, count in zip(reasons, counts):
            print(f"  {count}: {reason}")
    return {
        "betas": np.asarray(betas), "tau_values": np.array(config["tau_values"]),
        "relaxation_time_samples": times, "rate_samples": rates,
        "ess_fractions": ess, "tail_reference_energies": energies,
        "seeds": seeds, "failure_reasons": failures,
        "config": np.array(json.dumps(config)),
    }
