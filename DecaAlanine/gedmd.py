"""Reversible gEDMD on the 16 torsions with structured real Fourier bases.

A basis is a set of integer frequency vectors ``k`` (one of each pair +-k);
its functions are ``1, cos(k.z), sin(k.z)``. For ``a(z) = s(z) a0``

    M_ij = E[f_i f_j],    D_ij = (k_i a0 k_j) E[s g_i g_j],

with ``g = -sin(k.z)`` for a cosine and ``g = cos(k.z)`` for a sine. The rates
solve ``D c = lambda M c``. The constant is kept as an exact eigenfunction:
the other functions are centred in the sampled measure, and directions of
the centred mass matrix below ``cutoff`` (relative) are dropped. This is the
constant-preserving solve used for alanine dipeptide.

The accumulator sums the matrices over any number of sample batches, so
snapshots and MD frames can be pooled without holding them in memory.
"""

from itertools import combinations, product

import numpy as np
import torch
from scipy.linalg import eigh

PHI, PSI = np.arange(8), np.arange(8, 16)


def _canonical(vectors):
    """Unique nonzero integer vectors, one of each +-k pair."""
    vectors = np.asarray(vectors, dtype=np.int64).reshape(-1, 16)
    vectors = vectors[np.any(vectors != 0, axis=1)]
    first = np.argmax(vectors != 0, axis=1)
    signs = np.sign(vectors[np.arange(len(vectors)), first])
    return np.unique(vectors * signs[:, None], axis=0)


def coordinate_frequencies(coordinates, order):
    """All integer frequencies supported on ``coordinates`` with max |k| <= order."""
    coordinates = list(coordinates)
    vectors = []
    for values in product(range(-order, order + 1), repeat=len(coordinates)):
        if all(v != 0 for v in values):        # lower supports are added separately
            vector = np.zeros(16, dtype=np.int64)
            vector[coordinates] = values
            vectors.append(vector)
    return vectors


def structured_frequencies(single=4, residue=3, neighbour=2, triple=0, pairs="neighbour"):
    """Sparse complete Fourier sets.

    single: every torsion alone up to this order;
    residue: (phi_i, psi_i) of each residue jointly up to this order;
    neighbour: couplings of torsions of residues i and i+1 up to this order
        (pairs="all" couples every pair of torsions instead);
    triple: (psi_i, phi_{i+1}, psi_{i+1})-type triples of consecutive torsions
        along the backbone up to this order.
    """
    vectors = []
    for c in range(16):
        vectors += coordinate_frequencies([c], single)
    if residue:
        for i in range(8):
            vectors += coordinate_frequencies([PHI[i], PSI[i]], residue)
    if neighbour:
        if pairs == "all":
            couples = [pair for pair in combinations(range(16), 2)
                       if not (pair[1] - pair[0] == 8)]       # same-residue pairs are above
        else:
            couples = []
            for i in range(7):
                couples += [(PHI[i], PHI[i + 1]), (PSI[i], PSI[i + 1]), (PHI[i], PSI[i + 1]),
                            (PSI[i], PHI[i + 1])]
        for pair in couples:
            vectors += coordinate_frequencies(pair, neighbour)
    if triple:
        backbone = [c for i in range(8) for c in (PHI[i], PSI[i])]
        for start in range(len(backbone) - 2):
            vectors += coordinate_frequencies(backbone[start:start + 3], triple)
    return _canonical(vectors)


def rff_frequencies(bandwidth=4.0, features=300, seed=31415):
    """The original random plane waves, as integer vectors."""
    from DecaAlanine.plane_waves import paper_frequency_bank
    return _canonical(np.rint(paper_frequency_bank(16, bandwidth, features, seed)))


class Accumulator:
    """Pooled M and D for one frequency set; ``add`` takes angle batches."""

    def __init__(self, frequencies, a0, *, state_coefficients=None, device="cuda", batch=20_000):
        self.k = torch.as_tensor(frequencies, dtype=torch.float32, device=device)
        self.n = len(frequencies)
        self.metric = torch.as_tensor(frequencies @ a0 @ frequencies.T, dtype=torch.float64, device=device)
        self.coefficients = None if state_coefficients is None else torch.as_tensor(
            state_coefficients, dtype=torch.float32, device=device)
        self.device, self.batch = device, batch
        size = 1 + 2 * self.n
        self.mass = torch.zeros((size, size), dtype=torch.float64, device=device)
        self.cc = torch.zeros((self.n, self.n), dtype=torch.float64, device=device)
        self.ss = torch.zeros_like(self.cc)
        self.cs = torch.zeros_like(self.cc)
        self.count = 0

    def add(self, angles):
        angles = torch.as_tensor(angles, dtype=torch.float32, device=self.device)
        for start in range(0, len(angles), self.batch):
            z = angles[start:start + self.batch]
            phase = z @ self.k.T
            c, s = torch.cos(phase), torch.sin(phase)
            values = torch.cat((torch.ones(len(z), 1, device=self.device), c, s), 1)
            self.mass += (values.T @ values).double()
            if self.coefficients is not None:
                d = len(self.k[0])
                scale = (self.coefficients[0] + torch.cos(z) @ self.coefficients[1:1 + d]
                         + torch.sin(z) @ self.coefficients[1 + d:])
                cw, sw = c * scale[:, None], s * scale[:, None]
            else:
                cw, sw = c, s
            # g = -sin for cosines and +cos for sines.
            self.ss += (s.T @ sw).double()
            self.cc += (c.T @ cw).double()
            self.cs += (s.T @ cw).double()        # E[s_i c_j]: (-sin_i) (cos_j) gets a minus below
            self.count += len(z)

    def matrices(self):
        n = self.n
        mass = (self.mass / self.count).cpu().numpy()
        metric = self.metric.cpu().numpy()
        dirichlet = np.zeros_like(mass)
        ss, cc, cs = (x.cpu().numpy() / self.count for x in (self.ss, self.cc, self.cs))
        dirichlet[1:1 + n, 1:1 + n] = metric * ss              # cos-cos: (-sin)(-sin)
        dirichlet[1 + n:, 1 + n:] = metric * cc                # sin-sin: (cos)(cos)
        dirichlet[1:1 + n, 1 + n:] = -metric * cs              # cos_i-sin_j: (-sin_i)(cos_j)
        dirichlet[1 + n:, 1:1 + n] = dirichlet[1:1 + n, 1 + n:].T
        return mass, dirichlet


def solve(mass, dirichlet, *, cutoff=1e-6, n_modes=8, return_vectors=False):
    """Rates of the reversible generator with the constant kept exactly."""
    mean = mass[0, 1:]
    centred = mass[1:, 1:] - np.outer(mean, mean)
    values, vectors = eigh(centred)
    keep = values > cutoff * values[-1]
    whitening = vectors[:, keep] / np.sqrt(values[keep])
    reduced = whitening.T @ dirichlet[1:, 1:] @ whitening
    rates, coefficients = eigh(0.5 * (reduced + reduced.T))
    rates = rates[:n_modes]
    if not return_vectors:
        return rates, int(keep.sum())
    # Eigenfunction coefficients on the centred non-constant functions.
    return rates, int(keep.sum()), whitening @ coefficients[:, :n_modes], mean


def rates_of(frequencies, a0, samples, *, state_coefficients=None, cutoff=1e-6, n_modes=8, device="cuda"):
    accumulator = Accumulator(frequencies, a0, state_coefficients=state_coefficients, device=device)
    for batch in samples:
        accumulator.add(batch)
    return solve(*accumulator.matrices(), cutoff=cutoff, n_modes=n_modes)


def cross_validated(train, test, *, cutoff=1e-6, n_modes=8):
    """Rates of the train eigenfunctions measured on independent test samples.

    The slowest ``n_modes`` eigenfunctions fitted on ``train`` (mass,
    dirichlet) span a subspace; Rayleigh-Ritz on the ``test`` matrices in that
    subspace gives rates that sampling noise in the fit can only raise. Unlike
    in-sample rates, they are not pulled down by functions that fit the
    noise of the training samples.
    """
    _, _, vectors, _ = solve(*train, cutoff=cutoff, n_modes=n_modes, return_vectors=True)
    mass, dirichlet = test
    mean = mass[0, 1:]
    centred = mass[1:, 1:] - np.outer(mean, mean)
    a = vectors.T @ dirichlet[1:, 1:] @ vectors
    b = vectors.T @ centred @ vectors
    return eigh(0.5 * (a + a.T), 0.5 * (b + b.T), eigvals_only=True)
