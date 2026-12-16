"""Equilibrium statistics of deca-alanine configurations and their comparison with the MD.

A configuration is the 16 torsions (phi_2..phi_9, psi_2..psi_9). The statistics:

- ``region``: per residue, the fraction in alphaR (the helix-like box of
  ``DecaAlanine.structures.helix_counts``), beta, PPII, alphaL (phi > 0) and
  the rest (40 values);
- ``helix_count``: distribution of the number of helix-like residues (0-8);
- ``helix_pairs``: per neighbouring pair, the fraction where both are helix-like;
- ``rare``: weight in the residue-pooled 30-degree (phi, psi) bins holding at most
  ``RARE_LEVEL`` of the MD frames (the bins are fixed by the MD).

``md_targets.py`` computes them per MD run; the target is the mean over the
eight runs and its uncertainty the run-to-run standard error. ``score`` turns a
model sample into z-scores against those targets.
"""

import numpy as np

REGIONS = ("alphaR", "beta", "PPII", "alphaL", "other")
RARE_LEVEL = 1e-4


def residue_regions(z):
    phi, psi = np.degrees(z[:, :8]), np.degrees(z[:, 8:])
    alpha_r = (phi > -100) & (phi < -30) & (psi > -80) & (psi < -10)
    extended_psi = (psi > 90) | (psi < -150)
    beta = (phi <= -100) & extended_psi
    ppii = (phi > -100) & (phi < 0) & extended_psi
    alpha_l = phi > 0
    other = ~(alpha_r | beta | ppii | alpha_l)
    return dict(alphaR=alpha_r, beta=beta, PPII=ppii, alphaL=alpha_l, other=other)


def pooled_histogram(z):
    h, _, _ = np.histogram2d(np.degrees(z[:, :8]).ravel(), np.degrees(z[:, 8:]).ravel(),
                             bins=12, range=[[-180, 180], [-180, 180]])
    return h / h.sum()


def statistics(z, rare_mask=None):
    """Dictionary of named statistic arrays for one sample of configurations."""
    z = np.asarray(z, dtype=np.float64)
    regions = residue_regions(z)
    helix = regions["alphaR"]
    counts = np.bincount(helix.sum(1), minlength=9)[:9] / len(z)
    out = dict(
        region=np.stack([regions[name].mean(0) for name in REGIONS], 1),    # (8 residues, 5 regions)
        helix_count=counts,
        helix_mean=np.array([helix.sum(1).mean()]),
        helix_pairs=(helix[:, :-1] & helix[:, 1:]).mean(0),
    )
    if rare_mask is not None:
        out["rare"] = np.array([pooled_histogram(z)[rare_mask].sum()])
    return out


def score(sample_stats, targets):
    """z-scores of a sample against the MD targets, per group, with summaries."""
    result = {}
    for name, target in targets["mean"].items():
        value = np.asarray(sample_stats[name], dtype=float)
        error = np.maximum(np.asarray(targets["se"][name], dtype=float), targets["floor"][name])
        z = (value - np.asarray(target)) / error
        result[name] = dict(value=value.tolist(), z=z.tolist(), max_abs_z=float(np.max(np.abs(z))),
                            rms_z=float(np.sqrt(np.mean(np.square(z)))))
    result["max_abs_z"] = max(v["max_abs_z"] for v in result.values())
    result["passed"] = bool(all(v["max_abs_z"] <= 4.0 and v["rms_z"] <= 2.0
                                for k, v in result.items() if isinstance(v, dict)))
    return result
