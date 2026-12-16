"""Angular quadrature, diffusion regression, and variable-diffusion DMC."""

import copy

import numpy as np
import torch

from dmc import DiffusionMonteCarlo
from py_molkin.algorithms.gedmd import gedmd
from py_molkin.models import Gaussian, PolynomialBasis

from .potential import CoupledLemonSliceMDPotential


def angular_free_energy_numerical(
    phi_values,
    beta,
    *,
    r_min=1e-4,
    r_max=5.0,
    n_r=9000,
    epsilon=4.0,
):
    """Compute angular free energy by radial trapezoidal quadrature."""
    phi_values = np.asarray(phi_values, dtype=float)
    r_grid = np.linspace(float(r_min), float(r_max), int(n_r))
    md = CoupledLemonSliceMDPotential(beta=float(beta), epsilon=epsilon)
    V_r_phi = md.potential(
        r_grid[None, :],
        phi_values[:, None],
        coordinates="polar",
    )
    row_min = np.nanmin(V_r_phi, axis=1)
    stable_integrand = np.exp(-float(beta) * (V_r_phi - row_min[:, None])) * r_grid[None, :]
    radial_integral = np.trapezoid(stable_integrand, r_grid, axis=1)
    return row_min - (1.0 / float(beta)) * np.log(radial_integral)


def normalize_density_on_grid(values, grid):
    """Normalize nonnegative grid values into a one-dimensional density."""
    values = np.asarray(values, dtype=float)
    area = np.trapezoid(values, grid)
    if not np.isfinite(area) or area <= 0.0:
        raise ValueError("Could not normalize density on the supplied grid.")
    return values / area


def angular_diffusion_factor_quadrature(
    phi_values,
    beta,
    *,
    r_min=1e-4,
    r_max=5.0,
    n_r=9000,
    epsilon=4.0,
):
    """Compute a(phi)=E[1/r^2 | phi] by stable radial quadrature."""
    phi_values = np.asarray(phi_values, dtype=float)
    r_grid = np.linspace(float(r_min), float(r_max), int(n_r))
    md = CoupledLemonSliceMDPotential(beta=float(beta), epsilon=float(epsilon))
    V_r_phi = md.potential(
        r_grid[None, :],
        phi_values[:, None],
        coordinates="polar",
    )
    row_min = np.nanmin(V_r_phi, axis=1)
    stable_weight = np.exp(-float(beta) * (V_r_phi - row_min[:, None]))
    denominator = np.trapezoid(stable_weight * r_grid[None, :], r_grid, axis=1)
    numerator = np.trapezoid(stable_weight / r_grid[None, :], r_grid, axis=1)
    return numerator / denominator


def periodic_design_matrix(phi_values, max_frequency):
    """Fourier design matrix for smooth periodic one-dimensional regression."""
    phi_values = np.asarray(phi_values, dtype=float).reshape(-1)
    columns = [np.ones_like(phi_values)]
    for frequency in range(1, int(max_frequency) + 1):
        columns.append(np.cos(frequency * phi_values))
        columns.append(np.sin(frequency * phi_values))
    return np.column_stack(columns)


def weighted_periodic_least_squares(
    phi_samples,
    target_values,
    phi_predict,
    *,
    weights=None,
    max_frequency=10,
    ridge=1e-10,
):
    """Fit E[target | phi] with weighted Fourier least squares."""
    phi_samples = np.asarray(phi_samples, dtype=float).reshape(-1)
    target_values = np.asarray(target_values, dtype=float).reshape(-1)
    if weights is None:
        weights = np.ones_like(target_values)
    else:
        weights = np.asarray(weights, dtype=float).reshape(-1)

    valid = np.isfinite(phi_samples) & np.isfinite(target_values) & np.isfinite(weights) & (weights > 0.0)
    phi_samples = phi_samples[valid]
    target_values = target_values[valid]
    weights = weights[valid]
    weights = weights / np.nanmean(weights)

    design = periodic_design_matrix(phi_samples, max_frequency=max_frequency)
    weighted_design = design * weights[:, None]
    gram = design.T @ weighted_design
    penalty = float(ridge) * np.eye(gram.shape[0])
    penalty[0, 0] = 0.0
    rhs = design.T @ (weights * target_values)
    coefficients = np.linalg.solve(gram + penalty, rhs)
    prediction = periodic_design_matrix(phi_predict, max_frequency=max_frequency) @ coefficients
    return prediction, coefficients, int(valid.sum())


def angular_diffusion_targets_from_xy(xy):
    """Return angle samples and pointwise |grad xi|^2 = 1/r^2."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    radii = np.linalg.norm(xy, axis=1)
    phi = np.arctan2(xy[:, 1], xy[:, 0])
    values = 1.0 / np.maximum(radii, 1e-12) ** 2
    valid = np.isfinite(phi) & np.isfinite(values) & (radii > 0.12) & (np.abs(np.cos(0.5 * phi)) > 0.04)
    return phi[valid], values[valid], valid


def fitted_diffusion_derivative(phi_values, coefficients):
    """Differentiate a fitted Fourier diffusion model analytically."""
    phi_values = np.asarray(phi_values, dtype=float).reshape(-1)
    coefficients = np.asarray(coefficients, dtype=float).reshape(-1)
    derivative = np.zeros_like(phi_values)
    for frequency in range(1, (coefficients.size - 1) // 2 + 1):
        cosine_coefficient = coefficients[2 * frequency - 1]
        sine_coefficient = coefficients[2 * frequency]
        derivative += frequency * (
            -cosine_coefficient * np.sin(frequency * phi_values)
            + sine_coefficient * np.cos(frequency * phi_values)
        )
    return derivative


def _neural_derivatives_batch(model, phi_values):
    """Evaluate F_hat, F_hat', and F_hat'' with PyTorch autograd."""
    parameter = next(model.parameters())
    phi_tensor = torch.as_tensor(
        np.asarray(phi_values, dtype=float).reshape(-1),
        dtype=parameter.dtype,
        device=parameter.device,
    ).requires_grad_(True)
    model.eval()
    free_energy = model(phi_tensor).reshape(-1)
    (first_derivative,) = torch.autograd.grad(
        free_energy.sum(), phi_tensor, create_graph=True
    )
    (second_derivative,) = torch.autograd.grad(
        first_derivative.sum(), phi_tensor
    )
    return (
        free_energy.detach().cpu().numpy(),
        first_derivative.detach().cpu().numpy(),
        second_derivative.detach().cpu().numpy(),
    )


def neural_free_energy_and_derivatives(model, phi_values, batch_size=1024):
    """Evaluate neural free energies and derivatives in bounded-memory batches."""
    phi = np.asarray(phi_values, dtype=float).reshape(-1)
    batches = [
        _neural_derivatives_batch(model, phi[start:start + batch_size])
        for start in range(0, phi.size, batch_size)
    ]
    return tuple(np.concatenate([batch[index] for batch in batches]) for index in range(3))


def coarse_grained_quantum_potential_1d(
    free_energy_derivative,
    free_energy_second_derivative,
    diffusion,
    diffusion_derivative,
    *,
    beta,
):
    """Return beta*a*(F')^2/4 - a*F''/2 - a'*F'/2."""
    dF = np.asarray(free_energy_derivative, dtype=float)
    d2F = np.asarray(free_energy_second_derivative, dtype=float)
    a = np.asarray(diffusion, dtype=float)
    da = np.asarray(diffusion_derivative, dtype=float)
    return (
        0.25 * float(beta) * a * dF**2
        - 0.5 * a * d2F
        - 0.5 * da * dF
    )


def shifted_on_mask(values, mask):
    values = np.asarray(values, dtype=float)
    return values - np.nanmin(values[mask])


def evaluate_fourier_diffusion(phi_values, coefficients):
    """Evaluate the learned Fourier diffusion factor a_hat(phi)."""
    phi_values = np.asarray(phi_values, dtype=float).reshape(-1)
    coefficients = np.asarray(coefficients, dtype=float).reshape(-1)
    max_frequency = (coefficients.size - 1) // 2
    values = np.full_like(phi_values, coefficients[0])
    for frequency in range(1, max_frequency + 1):
        cosine_coefficient = coefficients[2 * frequency - 1]
        sine_coefficient = coefficients[2 * frequency]
        values += cosine_coefficient * np.cos(frequency * phi_values)
        values += sine_coefficient * np.sin(frequency * phi_values)
    return values


def evaluate_fourier_diffusion_derivative(phi_values, coefficients):
    """Evaluate a_hat'(phi) analytically from the Fourier coefficients."""
    phi_values = np.asarray(phi_values, dtype=float).reshape(-1)
    coefficients = np.asarray(coefficients, dtype=float).reshape(-1)
    max_frequency = (coefficients.size - 1) // 2
    derivative = np.zeros_like(phi_values)
    for frequency in range(1, max_frequency + 1):
        cosine_coefficient = coefficients[2 * frequency - 1]
        sine_coefficient = coefficients[2 * frequency]
        derivative += frequency * (
            -cosine_coefficient * np.sin(frequency * phi_values)
            + sine_coefficient * np.cos(frequency * phi_values)
        )
    return derivative


def build_angular_coarse_model(
    model,
    diffusion_coefficients,
    *,
    beta,
    quantum_potential_mode,
    quantum_grid_points,
):
    """Build A_hat from the neural network and a_hat from its Fourier fit."""
    diffusion_coefficients = np.asarray(diffusion_coefficients, dtype=float).reshape(-1)
    probe_grid = np.linspace(-np.pi, np.pi, 2001, endpoint=False)
    probe_diffusion = evaluate_fourier_diffusion(probe_grid, diffusion_coefficients)
    if not np.all(np.isfinite(probe_diffusion)) or np.min(probe_diffusion) <= 0.0:
        raise ValueError(
            "The learned angular diffusion factor must be positive over one full period."
        )

    def free_energy(phi_values):
        parameter = next(model.parameters())
        phi_tensor = torch.as_tensor(
            np.asarray(phi_values, dtype=float).reshape(-1),
            dtype=parameter.dtype,
            device=parameter.device,
        )
        with torch.no_grad():
            return model(phi_tensor).reshape(-1).detach().cpu().numpy()


    def diffusion(phi_values):
        return evaluate_fourier_diffusion(phi_values, diffusion_coefficients)


    def diffusion_derivative(phi_values):
        return evaluate_fourier_diffusion_derivative(phi_values, diffusion_coefficients)


    def exact_quantum_potential(phi_values, derivative_model=model):
        _, first_derivative, second_derivative = neural_free_energy_and_derivatives(
            derivative_model, phi_values
        )
        diffusion_values = diffusion(phi_values)
        diffusion_derivatives = diffusion_derivative(phi_values)
        return coarse_grained_quantum_potential_1d(
            first_derivative,
            second_derivative,
            diffusion_values,
            diffusion_derivatives,
            beta=beta,
        )


    if quantum_potential_mode == "direct":
        quantum_potential = exact_quantum_potential
        quantum_potential_table_error = 0.0
    elif quantum_potential_mode == "tabulated":
        # GPU accelerates this one-off autograd calculation when available.
        quantum_device = torch.device("cuda" if torch.cuda.is_available() else next(model.parameters()).device)
        quantum_model = copy.deepcopy(model).to(quantum_device).eval()
        quantum_grid = np.linspace(-np.pi, np.pi, int(quantum_grid_points))
        quantum_grid_values = exact_quantum_potential(quantum_grid, quantum_model)

        def quantum_potential(phi_values):
            wrapped_phi = (np.asarray(phi_values, dtype=float).reshape(-1) + np.pi) % (2.0 * np.pi) - np.pi
            return np.interp(wrapped_phi, quantum_grid, quantum_grid_values)

        check_grid = np.linspace(-np.pi, np.pi, 4097, endpoint=False) + np.pi / 4097
        table_check = quantum_potential(check_grid)
        exact_check = exact_quantum_potential(check_grid)
        quantum_potential_table_error = float(np.max(np.abs(table_check - exact_check)))
    else:
        raise ValueError("quantum_potential_mode must be 'tabulated' or 'direct'")


    return {
        "free_energy": free_energy,
        "diffusion": diffusion,
        "diffusion_derivative": diffusion_derivative,
        "quantum_potential": quantum_potential,
        "quantum_potential_table_error": quantum_potential_table_error,
    }


class VariableDiffusionAngularDMC(DiffusionMonteCarlo):
    """DMC for the kinetic operator -beta^{-1} d/dphi(a d/dphi)."""

    def __init__(self, *, diffusion, diffusion_derivative, beta, **kwargs):
        super().__init__(**kwargs)
        self.diffusion = diffusion
        self.diffusion_derivative = diffusion_derivative
        self.beta = float(beta)

    def diffuse(self):
        if self.walkers is None:
            raise ValueError("Walkers have not been initialized.")

        phi = np.asarray(self.walkers, dtype=float).reshape(-1)
        diffusion = np.asarray(self.diffusion(phi), dtype=float).reshape(-1)
        diffusion_derivative = np.asarray(
            self.diffusion_derivative(phi), dtype=float
        ).reshape(-1)
        if np.any(~np.isfinite(diffusion)) or np.any(diffusion <= 0.0):
            raise ValueError("The angular diffusion factor must remain finite and positive.")

        drift = (diffusion_derivative / self.beta) * self.time_step
        noise_scale = np.sqrt(2.0 * diffusion * self.time_step / self.beta)
        noise = noise_scale * np.random.normal(size=phi.shape)
        next_phi = phi + drift + noise
        self.walkers = ((next_phi + np.pi) % (2.0 * np.pi) - np.pi)[:, None]


def run_angular_dmc(coarse_model, *, beta, angle_limit, config):
    """Sample the ground-state amplitude of the variable-diffusion Hamiltonian."""
    rng = np.random.default_rng(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    init_walkers = rng.uniform(
        -float(angle_limit), float(angle_limit), size=(int(config["n_walkers"]), 1)
    )
    dmc = VariableDiffusionAngularDMC(
        diffusion=coarse_model["diffusion"],
        diffusion_derivative=coarse_model["diffusion_derivative"],
        beta=beta,
        potential_energy=coarse_model["quantum_potential"],
        n_walkers=int(config["n_walkers"]),
        n_target=int(config["n_walkers"]),
        time_step=float(config["time_step"]),
        max_time=float(config["max_time"]),
        dimension=1,
        hbar=np.sqrt(2.0 / float(beta)),
        pop_control_gamma=float(config["pop_control_gamma"]),
        eref_smoothing=float(config["eref_smoothing"]),
        branch_exponent_clip=float(config["branch_exponent_clip"]),
        branching_mode="fixed",
        resampling="systematic",
        verbosity="WARNING",
    )
    energies = dmc.run(init_walkers=init_walkers, verbose=False)
    return {
        "samples": np.asarray(dmc.walkers, dtype=float).reshape(-1),
        "reference_energy_history": np.asarray(energies, dtype=float),
        "n_steps": int(dmc.n_steps),
    }


def normalized_dmc_to_boltzmann_weights(samples, free_energy, *, beta):
    """Add the second half-Boltzmann factor to DMC walkers."""
    A = free_energy(samples)
    log_weights = -0.5 * float(beta) * (A - np.nanmin(A))
    weights = np.exp(log_weights)
    return weights / np.mean(weights)


def importance_effective_sample_size(weights):
    weights = np.asarray(weights, dtype=float).reshape(-1)
    return float(np.sum(weights) ** 2 / np.sum(weights * weights))


def build_angular_gaussian_basis(angle_limit, n_centers, sigma):
    centers = np.linspace(-float(angle_limit), float(angle_limit), int(n_centers))[:, None]
    return PolynomialBasis(d=1, degree=0) + Gaussian(centers=centers, sigma=float(sigma))


def gedmd_rates_with_diffusion(samples, weights, diffusion, *, beta, basis, n_modes, tol=1e-8):
    """Assemble reversible gEDMD with the learned angular diffusion factor."""
    samples = np.asarray(samples, dtype=float).reshape(-1)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    diffusion_factor = diffusion(samples)
    # py_molkin expects the local SDE covariance, not the generator coefficient.
    # The generator coefficient beta^{-1} a_hat becomes 2 a_hat / beta here.
    local_diffusion = (2.0 * diffusion_factor / float(beta))[:, None, None]
    generator_matrix, _ = gedmd(
        basis,
        samples[:, None],
        diffusion=local_diffusion,
        weights=weights,
        tol=float(tol),
        batch_size=4096,
        reversible=True,
    )
    generator_matrix = 0.5 * (generator_matrix + generator_matrix.T.conj())
    rates = np.sort(-np.real_if_close(np.linalg.eigvalsh(generator_matrix), tol=1000.0))
    rates[np.abs(rates) < float(tol)] = 0.0
    return rates[: int(n_modes)]
