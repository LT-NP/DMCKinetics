"""Quantum potential, periodic variable-diffusion DMC, and gEDMD spectra.

With free energy F and diffusion tensor a, the quantum potential is

    V_q = beta/4 grad F . a grad F - 1/2 div(a grad F),

and DMC samples the ground state of H = -beta^{-1} div(a grad) + V_q, whose
walkers follow exp(-beta F / 2). Reweighting them by exp(-beta F / 2) gives
Boltzmann samples for reversible gEDMD with covariance 2 a / beta.
"""

from dataclasses import dataclass

import numpy as np
import torch
from dmc import DiffusionMonteCarlo
from periodic_fields import PeriodicCubicInterpolator
from py_molkin.models import KoopmanGeneratorModel


def wrap_angles(points):
    """Wrap (phi, psi) componentwise onto [-pi, pi)."""
    return (np.asarray(points, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class EnergyDerivatives:
    energy: np.ndarray
    gradient: np.ndarray
    hessian: np.ndarray


def energy_derivatives(model, points, *, chunk_size):
    """Energy, gradient, and Hessian of the network by autograd."""
    parameter = next(model.parameters())
    energy, gradient, hessian = [], [], []
    for start in range(0, len(points), int(chunk_size)):
        batch = torch.as_tensor(points[start:start + int(chunk_size)], dtype=parameter.dtype,
                                device=parameter.device).requires_grad_(True)
        value = model(batch).squeeze(-1)
        grad = torch.autograd.grad(value.sum(), batch, create_graph=True)[0]
        rows = [torch.autograd.grad(grad[:, c].sum(), batch, retain_graph=c == 0)[0]
                for c in range(2)]
        energy.append(value.detach().cpu().numpy())
        gradient.append(grad.detach().cpu().numpy())
        hessian.append(torch.stack(rows, dim=1).detach().cpu().numpy())
    return EnergyDerivatives(np.concatenate(energy), np.concatenate(gradient),
                             np.concatenate(hessian))


def energy_values(model, points, *, chunk_size):
    """Network energy at wrapped points, without derivatives."""
    z = wrap_angles(points)
    parameter = next(model.parameters())
    parts = []
    with torch.no_grad():
        for start in range(0, len(z), int(chunk_size)):
            batch = torch.as_tensor(z[start:start + int(chunk_size)], dtype=parameter.dtype,
                                    device=parameter.device)
            parts.append(model(batch).reshape(-1).detach().cpu().numpy())
    return np.concatenate(parts).astype(float, copy=False)


def quantum_potential(diffusion_model, points, energy, *, beta, diffusion_scale):
    """V_q with the fitted tensor, evaluated for a / scale and rescaled.

    The tensor is divided by ``diffusion_scale`` and the result multiplied
    back, as in the original calculation, so the values match it exactly.
    """
    scale = float(diffusion_scale)
    tensor = diffusion_model.predict(points) / scale
    tensor_gradient = diffusion_model.gradient(points) / scale
    divergence = np.einsum("niji->nj", tensor_gradient)
    flux_divergence = (np.einsum("nj,nj->n", divergence, energy.gradient)
                       + np.einsum("nij,nji->n", tensor, energy.hessian))
    metric = np.einsum("ni,nij,nj->n", energy.gradient, tensor, energy.gradient)
    return scale * (0.25 * float(beta) * metric - 0.5 * flux_divergence)


def constant_quantum_potential(tensor, energy, *, beta):
    """V_q for a position-independent tensor."""
    return (0.25 * beta * np.einsum("ni,ij,nj->n", energy.gradient, tensor, energy.gradient)
            - 0.5 * np.einsum("ij,nji->n", tensor, energy.hessian))


class PeriodicInterpolator:
    """Bilinear interpolation on a periodic (psi, phi) grid over [-pi, pi)."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)
        self.size = self.values.shape[0]
        self.period = 2.0 * np.pi

    def __call__(self, points):
        coordinate = ((np.asarray(points, dtype=np.float64) + np.pi) % self.period) * (self.size / self.period)
        phi_floor, psi_floor = np.floor(coordinate[:, 0]), np.floor(coordinate[:, 1])
        phi0 = phi_floor.astype(np.int64) % self.size
        psi0 = psi_floor.astype(np.int64) % self.size
        phi1, psi1 = (phi0 + 1) % self.size, (psi0 + 1) % self.size
        trailing = (1,) * (self.values.ndim - 2)
        wp = (coordinate[:, 0] - phi_floor).reshape((-1, *trailing))
        ws = (coordinate[:, 1] - psi_floor).reshape((-1, *trailing))
        return ((1.0 - wp) * (1.0 - ws) * self.values[psi0, phi0]
                + wp * (1.0 - ws) * self.values[psi0, phi1]
                + (1.0 - wp) * ws * self.values[psi1, phi0]
                + wp * ws * self.values[psi1, phi1])


class DMCFields:
    """V_q, a, and div a tabulated on an n x n periodic grid."""

    def __init__(self, energy_model, diffusion_model, *, beta, grid_size, chunk_size,
                 interpolation="cubic"):
        if interpolation not in ("cubic", "bilinear"):
            raise ValueError("interpolation must be cubic or bilinear")
        axis = np.linspace(-np.pi, np.pi, grid_size, endpoint=False)
        phi, psi = np.meshgrid(axis, axis)
        points = np.column_stack((phi.ravel(), psi.ravel()))
        energy = energy_derivatives(energy_model, points, chunk_size=chunk_size)
        potential = quantum_potential(diffusion_model, points, energy, beta=beta, diffusion_scale=1.0)
        tensor = diffusion_model.predict(points) / 1.0
        divergence = np.einsum("niji->nj", diffusion_model.gradient(points) / 1.0)
        self.beta = float(beta)
        self.potential_grid = potential.reshape(grid_size, grid_size)
        self.smallest_eigenvalue = float(np.min(np.linalg.eigvalsh(tensor)))
        self.interpolation = interpolation
        interpolate = PeriodicCubicInterpolator if interpolation == "cubic" else PeriodicInterpolator
        self.potential = interpolate(self.potential_grid)
        self.tensor = interpolate(tensor.reshape(grid_size, grid_size, 2, 2))
        self.divergence = interpolate(divergence.reshape(grid_size, grid_size, 2))


class PeriodicDMC(DiffusionMonteCarlo):
    """DMC on the angle torus with the Euler-Maruyama step of div(a grad)."""

    def __init__(self, fields, **kwargs):
        super().__init__(potential_energy=fields.potential, dimension=2,
                         hbar=np.sqrt(2.0 / fields.beta), **kwargs)
        self.fields = fields
        self.beta = fields.beta

    def diffuse(self):
        tensor = self.fields.tensor(self.walkers)
        divergence = self.fields.divergence(self.walkers)
        square_root = np.linalg.cholesky(tensor)
        normal = np.random.normal(size=self.walkers.shape)
        noise = np.sqrt(2.0 * self.time_step / self.beta) * np.einsum("nij,nj->ni", square_root, normal)
        drift = (self.time_step / self.beta) * divergence
        self.walkers = wrap_angles(self.walkers + drift + noise)


def boltzmann_weights(free_energy, *, beta):
    """Weights exp(-beta F / 2) turning DMC walkers into Boltzmann samples."""
    energy = np.asarray(free_energy, dtype=float).reshape(-1)
    weight = np.exp(-0.5 * float(beta) * (energy - np.min(energy)))
    return weight / float(np.mean(weight))


def effective_sample_size(weights):
    weight = np.asarray(weights, dtype=float).reshape(-1)
    return float(np.sum(weight) ** 2 / float(weight @ weight))


def gedmd_spectrum(basis, walkers, weights, diffusion_model, *, beta, n_modes, tolerance, batch_size):
    """Leading relaxation rates and timescales from reversible gEDMD."""
    diffusion = 2.0 * diffusion_model.predict(walkers) / beta
    model = KoopmanGeneratorModel(basis, reversible=True).fit(
        walkers, diffusion=diffusion, weights=weights, tol=tolerance, batch_size=batch_size)
    eigenvalues, _ = model.eigendecomposition()
    rates = np.sort(-np.real(eigenvalues))[:n_modes]
    rates[np.abs(rates) < tolerance] = 0.0
    timescales = np.full(len(rates), np.inf)
    timescales[1:] = 1.0 / rates[1:]
    return rates, timescales, model.koopman_matrix.shape[0]
