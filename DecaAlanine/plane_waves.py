"""Reversible gEDMD with complex plane waves (Nüske and Klus, 2023).

Plane waves have ``grad chi_p = i omega_p chi_p``, so for ``a(z) = s(z) a0``
the Dirichlet matrix is ``(omega_p . a0 omega_q) E[s chi_p^* chi_q]``.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from py_molkin.models.basis_sets.random_fourier_features import PeriodicGaussianSampler


@dataclass
class PlaneWaveBasis:
    omega: np.ndarray
    amplitudes: np.ndarray
    sampled_count: int
    constant_added: bool = False

    @classmethod
    def from_frequencies(cls, frequencies):
        omega = np.asarray(frequencies, dtype=float)
        if omega.ndim != 2 or not len(omega) or not np.isfinite(omega).all():
            raise ValueError("Supply a finite nonempty frequency matrix.")
        sampled_count = len(omega)
        # Guarantee the constant mode. Compress duplicate columns exactly,
        # including their multiplicities, preserving nonzero singular values.
        constant_added = not np.any(np.all(omega == 0, axis=1))
        if constant_added:
            omega = np.vstack((omega, np.zeros((1, omega.shape[1]))))
        unique, counts = np.unique(omega, axis=0, return_counts=True)
        return cls(unique, np.sqrt(counts / len(omega)), sampled_count, constant_added)

    def values(self, points):
        return np.exp(1j * np.asarray(points) @ self.omega.T) * self.amplitudes


@dataclass
class FourierGenerator:
    basis: PlaneWaveBasis
    eigenvalues: np.ndarray
    coefficients: np.ndarray
    rank: int

    def evaluate(self, points, n_modes):
        return self.basis.values(points) @ self.coefficients[:, :n_modes]

    def real_modes(self, points, n_modes):
        """Minimize each mode's imaginary norm with a single phase rotation."""
        values = self.evaluate(points, n_modes)
        phases = np.exp(-.5j * np.angle(np.sum(values**2, axis=0)))
        rotated = values * phases
        fractions = np.linalg.norm(rotated.imag, axis=0) / np.linalg.norm(rotated, axis=0)
        real = rotated.real
        if abs(self.eigenvalues[0]) > 1e-8 * max(1., abs(self.eigenvalues[-1])):
            raise ValueError("Expected a constant zero mode.")
        if np.max(np.abs(real[:, 0] - real[:, 0].mean())) > 1e-6:
            raise ValueError("The first mode is not constant on the evaluation data.")
        real[:, 0] = 1.
        return real, phases, fractions


def fit_fourier_generator(basis, gram, energy, *, svd_cutoff=1e-4):
    """Use a relative singular-value cutoff, squared for Gram eigenvalues."""
    if not 0 < svd_cutoff < 1:
        raise ValueError("svd_cutoff must lie strictly between zero and one.")
    values, vectors = eigh(gram, check_finite=True)
    keep = values > values[-1] * svd_cutoff**2
    if values[-1] <= 0 or not keep.any():
        raise ValueError("No positive Gram directions survived.")
    whitening = vectors[:, keep] / np.sqrt(values[keep])
    reduced = -whitening.conj().T @ energy @ whitening
    eigenvalues, eigenvectors = eigh((reduced + reduced.conj().T) / 2)
    order = np.argsort(eigenvalues)[::-1]
    return FourierGenerator(basis, eigenvalues[order], whitening @ eigenvectors[:, order], int(keep.sum()))


def paper_frequency_bank(dimension, length_scale, feature_count, seed):
    """Anchor at the paper's 300 draws, then append; preserve smaller prefixes."""
    sampler = PeriodicGaussianSampler(length_scale=length_scale, period=2*np.pi)
    omega = sampler.sample(
        300, dimension, rng=np.random.default_rng(seed),
    )
    if feature_count > 300:
        extra = sampler.sample(feature_count-300, dimension, rng=np.random.default_rng(seed+1_000_000))
        omega = np.vstack((omega, extra))
    return omega[:feature_count]


def paired_basis(dimension, length_scale, feature_count, seed):
    """Each frequency draw is paired with its negative, so the span is real."""
    frequencies = paper_frequency_bank(dimension, length_scale, feature_count, seed)
    return PlaneWaveBasis.from_frequencies(np.vstack((frequencies, -frequencies)))


def fit_sample_generator(basis, a0, points, scale, *, svd_cutoff):
    """Uniformly weighted Gram and Dirichlet matrices of one sample, then the fit."""
    metric = basis.omega @ a0 @ basis.omega.T
    values = basis.values(points)
    gram = values.conj().T @ values / len(points)
    energy = metric * (values.conj().T @ (scale[:, None] * values)) / len(points)
    return fit_fourier_generator(basis, gram, energy, svd_cutoff=svd_cutoff)
