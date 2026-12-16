"""Torch-native diffusion Monte Carlo.

This module mirrors the standard, fixed-population part of
``DiffusionMonteCarlo`` while keeping walkers and all per-step calculations on
one Torch device.  Potential functions receive and return Torch tensors.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable

import torch


TensorPotential = Callable[[torch.Tensor], torch.Tensor]
TensorField = Callable[[torch.Tensor], torch.Tensor]


def quantum_potential_from_energy(
    model: Callable[[torch.Tensor], torch.Tensor],
    points: torch.Tensor,
    diffusion: torch.Tensor | TensorField,
    batch_size: int | None = None,
    *,
    diffusion_divergence: TensorField | None = None,
    derivative_batch_size: int = 4,
    trace_estimator: str = "exact",
    n_trace_probes: int = 4,
    trace_probes: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Evaluate the ground-state-transform potential for ``-div(a grad)``.

    The returned tensor stays on the same device as ``points``.  ``batch_size``
    only chunks the autograd work; no chunk is moved to the CPU.  For a
    state-dependent diffusion field, ``diffusion_divergence`` must return
    ``div(a)`` at each point.

    The model must evaluate walkers independently. Exact Hessian rows are
    contracted in groups of ``derivative_batch_size`` (use 1 for serial
    autograd), without constructing a Hessian over the walker population.

    Opt into ``trace_estimator="hutchinson"`` to estimate ``tr(a Hess(U))``
    with Rademacher probes and Hessian-vector products. ``trace_probes`` may
    supply shape ``(n_trace_probes, N, D)`` to share randomness between potential
    and trial kinetic terms. Otherwise probes are drawn using ``generator``
    on the points' device. The exact calculation remains the default.
    """
    diffusion_field = diffusion if callable(diffusion) else None
    if diffusion_field is None:
        diffusion = torch.as_tensor(
            diffusion, dtype=points.dtype, device=points.device
        )
    elif diffusion_divergence is None:
        raise ValueError(
            "diffusion_divergence is required for state-dependent diffusion."
        )
    batch_size = max(1, len(points)) if batch_size is None else int(batch_size)
    derivative_batch_size = int(derivative_batch_size)
    if batch_size < 1 or derivative_batch_size < 1:
        raise ValueError("batch sizes must be positive.")
    if trace_estimator not in {"exact", "hutchinson"}:
        raise ValueError("trace_estimator must be 'exact' or 'hutchinson'.")
    n_trace_probes = int(n_trace_probes)
    if n_trace_probes < 1:
        raise ValueError("n_trace_probes must be positive.")
    if trace_probes is not None:
        if trace_estimator != "hutchinson":
            raise ValueError("trace_probes requires the Hutchinson estimator.")
        trace_probes = torch.as_tensor(
            trace_probes, dtype=points.dtype, device=points.device
        ).detach()
        if trace_probes.shape != (n_trace_probes, *points.shape):
            raise ValueError("trace_probes must have shape (n_trace_probes, N, D).")
    if len(points) == 0:
        return points.new_empty((0,))
    pieces = []

    for start in range(0, len(points), batch_size):
        angles = points[start : start + batch_size].detach().requires_grad_(True)
        energy = model(angles).reshape(-1)
        gradient = torch.autograd.grad(
            energy.sum(), angles, create_graph=True
        )[0]

        batch_diffusion = (
            diffusion_field(angles) if diffusion_field is not None else diffusion
        )
        batch_diffusion = torch.as_tensor(
            batch_diffusion, dtype=angles.dtype, device=angles.device
        )
        if batch_diffusion.ndim == 2:
            batch_diffusion = batch_diffusion.expand(
                len(angles), -1, -1
            )
        expected_shape = (len(angles), angles.shape[1], angles.shape[1])
        if batch_diffusion.shape != expected_shape:
            raise ValueError(
                f"diffusion must have shape {expected_shape}, "
                f"got {tuple(batch_diffusion.shape)}."
            )

        weighted_laplacian = torch.zeros_like(energy)
        dimension = angles.shape[1]
        coordinate_sums = gradient.sum(dim=0)
        if trace_estimator == "hutchinson":
            directions = (
                trace_probes[:, start : start + len(angles)]
                if trace_probes is not None
                else torch.empty(
                    (n_trace_probes, *angles.shape),
                    dtype=angles.dtype, device=angles.device,
                ).bernoulli_(0.5, generator=generator).mul_(2).sub_(1)
            )
            direction_count = n_trace_probes
        else:
            directions = torch.eye(dimension, dtype=angles.dtype, device=angles.device)
            direction_count = dimension
        for coordinate in range(0, direction_count, derivative_batch_size):
            stop = min(coordinate + derivative_batch_size, direction_count)
            if trace_estimator == "hutchinson":
                probes = directions[coordinate:stop]
                rows = torch.autograd.grad(
                    gradient, angles, grad_outputs=probes,
                    is_grads_batched=True, retain_graph=stop < direction_count,
                )[0]
                # Differentiate only U, not a(x): div(a) is added separately.
                weighted_laplacian += torch.einsum(
                    "pni,nij,pnj->n", rows, batch_diffusion, probes
                ) / n_trace_probes
            elif derivative_batch_size == 1:
                rows = torch.autograd.grad(
                    coordinate_sums[coordinate], angles,
                    retain_graph=stop < dimension,
                )[0].unsqueeze(0)
            else:
                rows = torch.autograd.grad(
                    coordinate_sums, angles,
                    grad_outputs=directions[coordinate:stop],
                    is_grads_batched=True, retain_graph=stop < dimension,
                )[0]
            if trace_estimator == "exact":
                weighted_laplacian += torch.einsum(
                    "cni,nci->n", rows, batch_diffusion[:, coordinate:stop]
                )

        diffused_gradient = torch.einsum(
            "ni,nij->nj", gradient, batch_diffusion
        )
        gradient_term = (gradient * diffused_gradient).sum(dim=1)
        if diffusion_divergence is not None:
            divergence = diffusion_divergence(angles)
            weighted_laplacian += (divergence * gradient).sum(dim=1)
        pieces.append(
            (0.25 * gradient_term - 0.5 * weighted_laplacian).detach()
        )

    return torch.cat(pieces)


def local_energy_from_log_trial(
    log_trial: TensorPotential,
    potential_energy: TensorPotential,
    points: torch.Tensor,
    diffusion: torch.Tensor | TensorField,
    batch_size: int | None = None,
    *,
    diffusion_divergence: TensorField | None = None,
    derivative_batch_size: int = 4,
    trace_estimator: str = "exact",
    n_trace_probes: int = 4,
    trace_probes: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Evaluate V - div(a grad(log psi)) - grad(log psi)^T a grad(log psi).

    Differentiating ``-2 log(psi)`` with the potential evaluator gives the
    negative kinetic contribution, without exponentiating the trial amplitude.
    No exact-ground-state cancellation is assumed. If V is also estimated,
    its callable should use the same probes to avoid artificial branching
    noise for an exact trial state. Unbiased trace estimates alone do not make
    exponentiated stochastic branching weights unbiased.
    """
    negative_kinetic = quantum_potential_from_energy(
        lambda angles: -2.0 * log_trial(angles),
        points, diffusion, batch_size,
        diffusion_divergence=diffusion_divergence,
        derivative_batch_size=derivative_batch_size,
        trace_estimator=trace_estimator,
        n_trace_probes=n_trace_probes,
        trace_probes=trace_probes,
        generator=generator,
    )
    return (potential_energy(points).reshape(-1) - negative_kinetic).detach()


class TorchDiffusionMonteCarlo:
    """Standard or importance-sampled DMC executed with Torch tensors.

    ``diffusion_tensor`` is either the matrix ``a`` or a callable field in the
    diffusion step ``sqrt(2 dt) chol(a) xi``.  A state-dependent field also
    requires its divergence; an analytic Cholesky field may be supplied to
    avoid a batched factorization on every step.  If diffusion is omitted, the
    original
    ``DiffusionMonteCarlo`` convention is used: ``a = hbar^2 I / 2``.

    ``periodic_bounds=(lower, upper)`` wraps every coordinate after diffusion.
    The bounds may be scalars or vectors.

    For importance sampling, ``trial_log_gradient`` must return
    ``grad(log(psi_T))`` and ``local_energy`` must return
    ``(H psi_T) / psi_T``.  The drift added to each step is then
    ``dt [div(a) + 2 a grad(log(psi_T))]`` and branching uses the local energy.

    Importance-sampled runs accept or reject each drift-diffusion move with
    the Metropolis-Hastings ratio for ``psi_T^2`` (Reynolds et al., J. Chem.
    Phys. 77, 5593 (1982); Toulouse, Assaraf and Umrigar, arXiv:1508.02989,
    Sec. 2.2, Eqs. 44-45).  The move then keeps ``psi_T^2`` at any time step;
    branching uses ``tau_eff = dt * (mean acceptance probability so far)``.
    This needs ``trial_log_value`` returning ``log(psi_T)``.  Pass
    ``metropolis=False`` for the plain Euler move.
    """

    def __init__(
        self,
        potential_energy: TensorPotential,
        n_walkers: int = 5000,
        time_step: float = 0.01,
        max_time: float = 10.0,
        dimension: int = 1,
        reference_energy: float = 0.0,
        hbar: float = 1.0,
        *,
        diffusion_tensor=None,
        diffusion_divergence: TensorField | None = None,
        diffusion_cholesky: TensorField | None = None,
        periodic_bounds=None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        seed: int | None = None,
        n_target: int | None = None,
        pop_control_gamma: float = 0.05,
        eref_smoothing: float = 0.0,
        branch_exponent_clip: float = 20.0,
        resampling: str = "systematic",
        trial_log_gradient: TensorField | None = None,
        local_energy: TensorPotential | None = None,
        trial_log_value: TensorPotential | None = None,
        metropolis: bool | None = None,
    ) -> None:
        self.potential_energy = potential_energy
        self.n_walkers = int(n_walkers)
        self.time_step = float(time_step)
        self.max_time = float(max_time)
        self.n_steps = int(self.max_time / self.time_step)
        self.D = int(dimension)
        self.hbar = float(hbar)

        self.device = torch.device(device)
        self.dtype = dtype or torch.get_default_dtype()
        self.seed = seed
        self.generator = torch.Generator(device=self.device)
        if seed is not None:
            self.generator.manual_seed(seed)

        if diffusion_tensor is None:
            diffusion_tensor = 0.5 * self.hbar**2 * torch.eye(self.D)
        self.diffusion_field = (
            diffusion_tensor if callable(diffusion_tensor) else None
        )
        self.diffusion_divergence = diffusion_divergence
        self.diffusion_cholesky = diffusion_cholesky
        if self.diffusion_field is None:
            if diffusion_divergence is not None or diffusion_cholesky is not None:
                raise ValueError(
                    "diffusion_divergence and diffusion_cholesky require a "
                    "state-dependent diffusion field."
                )
            self.diffusion_tensor = torch.as_tensor(
                diffusion_tensor, dtype=self.dtype, device=self.device
            )
            self.cholesky = torch.linalg.cholesky(self.diffusion_tensor)
        else:
            if diffusion_divergence is None:
                raise ValueError(
                    "diffusion_divergence is required for state-dependent diffusion."
                )
            self.diffusion_tensor = None
            self.cholesky = None

        self.periodic_bounds = None
        if periodic_bounds is not None:
            lower, upper = periodic_bounds
            self.periodic_bounds = (
                torch.as_tensor(lower, dtype=self.dtype, device=self.device),
                torch.as_tensor(upper, dtype=self.dtype, device=self.device),
            )

        self._requested_n_target = n_target
        self.n_target = int(n_target) if n_target is not None else self.n_walkers
        self.pop_control_gamma = float(pop_control_gamma)
        self.eref_smoothing = float(eref_smoothing)
        self.branch_exponent_clip = float(branch_exponent_clip)

        self.resampling = str(resampling).lower().strip()
        if self.resampling not in {"systematic", "multinomial"}:
            raise ValueError("resampling must be 'systematic' or 'multinomial'.")

        if (trial_log_gradient is None) != (local_energy is None):
            raise ValueError(
                "trial_log_gradient and local_energy must be provided together."
            )
        self.trial_log_gradient = trial_log_gradient
        self.local_energy = local_energy
        self.trial_log_value = trial_log_value
        if metropolis is None:
            metropolis = trial_log_gradient is not None
        self.metropolis = bool(metropolis)
        if self.metropolis and trial_log_gradient is None:
            raise ValueError(
                "metropolis requires importance sampling "
                "(trial_log_gradient and local_energy)."
            )
        if self.metropolis and trial_log_value is None:
            raise ValueError(
                "The Metropolis-adjusted move needs trial_log_value = "
                "log(psi_T); pass metropolis=False for the Euler move."
            )
        self.effective_time_step = self.time_step
        self.acceptance_history = torch.empty(
            0, dtype=self.dtype, device=self.device
        )
        self._acceptance_sum = None
        self._acceptance_count = 0
        self._move_cache = None
        self._move_cache_walkers = None

        self._initial_reference_energy = float(reference_energy)
        self.reference_energy = torch.tensor(
            reference_energy, dtype=self.dtype, device=self.device
        )
        self.walkers: torch.Tensor | None = None
        self._branch_energy_prev: torch.Tensor | None = None

        self.n_of_walkers = torch.empty(0, dtype=torch.long, device=self.device)
        self.energies = torch.empty(0, dtype=self.dtype, device=self.device)
        self.eloc_means = torch.empty(0, dtype=self.dtype, device=self.device)
        self.branch_ess_history = torch.empty(
            0, dtype=self.dtype, device=self.device
        )
        self.growth_energies = torch.empty(
            0, dtype=self.dtype, device=self.device
        )
        self.walker_snapshots: dict[int, torch.Tensor] = {}
        self.logger = logging.getLogger(__name__)

    def _evaluate_branching_energy(self) -> torch.Tensor:
        energy_function = self.local_energy or self.potential_energy
        values = energy_function(self.walkers)
        return values.reshape(-1).detach()

    def _move_terms(
        self, points: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return the drift ``dt [div(a) + 2 a grad(log psi_T)]`` and chol(a).

        Either is ``None`` when absent or constant (``self.cholesky``).
        """
        state_diffusion = None
        state_cholesky = None
        drift = None
        if self.diffusion_field is not None:
            state_diffusion = torch.as_tensor(
                self.diffusion_field(points.detach()),
                dtype=self.dtype,
                device=self.device,
            )
            expected_matrix_shape = (len(points), self.D, self.D)
            if state_diffusion.shape != expected_matrix_shape:
                raise ValueError(
                    "diffusion field must return tensors with shape "
                    f"{expected_matrix_shape}."
                )
            state_cholesky = (
                torch.linalg.cholesky(state_diffusion)
                if self.diffusion_cholesky is None
                else torch.as_tensor(
                    self.diffusion_cholesky(points.detach()),
                    dtype=self.dtype,
                    device=self.device,
                )
            )
            if state_cholesky.shape != expected_matrix_shape:
                raise ValueError(
                    "diffusion_cholesky must return tensors with shape "
                    f"{expected_matrix_shape}."
                )
            drift = self.time_step * torch.as_tensor(
                self.diffusion_divergence(points.detach()),
                dtype=self.dtype,
                device=self.device,
            )
            if drift.shape != points.shape:
                raise ValueError(
                    "diffusion_divergence must return one vector per walker."
                )

        if self.trial_log_gradient is not None:
            with torch.enable_grad():
                log_gradient = self.trial_log_gradient(
                    points.detach()
                ).detach()
            if log_gradient.shape != points.shape:
                raise ValueError(
                    "trial_log_gradient must return one gradient per walker."
                )
            trial_drift = 2.0 * self.time_step * (
                log_gradient @ self.diffusion_tensor
                if state_diffusion is None
                else torch.einsum("ni,nij->nj", log_gradient, state_diffusion)
            )
            drift = trial_drift if drift is None else drift + trial_drift
        return drift, state_cholesky

    def _wrap(self, points: torch.Tensor) -> torch.Tensor:
        if self.periodic_bounds is None:
            return points
        lower, upper = self.periodic_bounds
        return torch.remainder(points - lower, upper - lower) + lower

    def diffuse(self) -> None:
        if self.metropolis:
            self._metropolis_diffuse()
            return
        drift, state_cholesky = self._move_terms(self.walkers)
        noise = torch.randn(
            self.walkers.shape,
            dtype=self.dtype,
            device=self.device,
            generator=self.generator,
        )
        displacement = (
            noise @ self.cholesky.T
            if state_cholesky is None
            else torch.einsum("nj,nij->ni", noise, state_cholesky)
        )
        self.walkers += math.sqrt(2.0 * self.time_step) * displacement
        if drift is not None:
            self.walkers += drift
        self.walkers = self._wrap(self.walkers)

    def _metropolis_terms(self, points: torch.Tensor):
        """Drift, chol(a) and log(psi_T) at ``points`` for the Metropolis move."""
        drift, cholesky = self._move_terms(points)
        if cholesky is None:
            cholesky = self.cholesky.expand(len(points), self.D, self.D)
        log_value = torch.as_tensor(
            self.trial_log_value(points.detach()),
            dtype=self.dtype,
            device=self.device,
        ).reshape(-1).detach()
        if log_value.shape != (len(points),):
            raise ValueError("trial_log_value must return one value per walker.")
        return drift, cholesky, log_value

    def _metropolis_diffuse(self) -> None:
        """Propose the drift-diffusion move, then accept it for psi_T^2."""
        current = self.walkers
        if self._move_cache_walkers is not current:
            self._move_cache = self._metropolis_terms(current)
        drift, cholesky, log_value = self._move_cache
        scale = math.sqrt(2.0 * self.time_step)
        noise = torch.randn(
            current.shape,
            dtype=self.dtype,
            device=self.device,
            generator=self.generator,
        )
        proposal = self._wrap(
            current + scale * torch.einsum("nj,nij->ni", noise, cholesky) + drift
        )
        terms = self._metropolis_terms(proposal)
        proposal_drift, proposal_cholesky, proposal_log_value = terms

        backward = current - proposal - proposal_drift
        if self.periodic_bounds is not None:
            lower, upper = self.periodic_bounds
            period = upper - lower
            backward = backward - period * torch.round(backward / period)
        backward = torch.linalg.solve_triangular(
            proposal_cholesky, backward.unsqueeze(-1) / scale, upper=False
        ).squeeze(-1)

        def log_determinant(factor):
            return torch.log(torch.diagonal(factor, dim1=-2, dim2=-1)).sum(-1)

        log_ratio = (
            2.0 * (proposal_log_value - log_value)
            - 0.5 * backward.square().sum(dim=1)
            + 0.5 * noise.square().sum(dim=1)
            - log_determinant(proposal_cholesky)
            + log_determinant(cholesky)
        )
        probability = torch.exp(log_ratio.clamp(max=0.0))
        probability = torch.nan_to_num(probability, nan=0.0)
        uniform = torch.rand(
            len(current), dtype=self.dtype, device=self.device,
            generator=self.generator,
        )
        accept = uniform < probability
        self.walkers = torch.where(accept[:, None], proposal, current)
        self._move_cache = tuple(
            torch.where(accept.view(-1, *([1] * (new.ndim - 1))), new, old)
            for new, old in zip(terms, self._move_cache)
        )
        self._move_cache_walkers = self.walkers

        mean_probability = probability.mean()
        self._last_acceptance = mean_probability
        self._acceptance_sum = (
            mean_probability if self._acceptance_sum is None
            else self._acceptance_sum + mean_probability
        )
        self._acceptance_count += 1
        self.effective_time_step = (
            self.time_step * self._acceptance_sum / self._acceptance_count
        )

    def _update_reference_energy(self, mean_energy: torch.Tensor) -> None:
        population_shift = (
            self.pop_control_gamma
            / self.time_step
            * math.log(self.n_target / len(self.walkers))
        )
        reference_raw = mean_energy + population_shift
        smoothing = self.eref_smoothing
        if 0.0 < smoothing < 1.0:
            self.reference_energy = (
                (1.0 - smoothing) * self.reference_energy
                + smoothing * reference_raw
            )
        else:
            self.reference_energy = reference_raw

    def _resample(self, probability: torch.Tensor) -> torch.Tensor:
        if self.resampling == "multinomial":
            return torch.multinomial(
                probability,
                self.n_target,
                replacement=True,
                generator=self.generator,
            )

        offset = torch.rand(
            (), dtype=self.dtype, device=self.device, generator=self.generator
        )
        positions = (
            torch.arange(
                self.n_target, dtype=self.dtype, device=self.device
            )
            + offset
        ) / self.n_target
        cumulative = torch.cumsum(probability, dim=0)
        cumulative[-1] = 1.0
        return torch.searchsorted(cumulative, positions)

    def branch(
        self, current_energy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        previous_energy = self._branch_energy_prev
        time_step = self.effective_time_step
        exponent = -0.5 * time_step * (
            current_energy + previous_energy - 2.0 * self.reference_energy
        )
        exponent = exponent.clamp(
            -self.branch_exponent_clip, self.branch_exponent_clip
        )
        probability = torch.softmax(exponent, dim=0)
        ess = 1.0 / torch.sum(probability.square())
        log_mean_weight = torch.logsumexp(exponent, dim=0) - math.log(
            len(exponent)
        )
        growth_energy = (
            self.reference_energy - log_mean_weight / time_step
        )

        indices = self._resample(probability)
        cached = self._move_cache_walkers is self.walkers
        self.walkers = self.walkers[indices]
        self._branch_energy_prev = current_energy[indices]
        if cached:
            self._move_cache = tuple(term[indices] for term in self._move_cache)
            self._move_cache_walkers = self.walkers
        return ess, growth_energy

    def run(
        self,
        init_walkers,
        verbose: bool = False,
        snapshot_steps=(),
        snapshot_callback=None,
    ) -> torch.Tensor:
        """Run DMC; optionally call snapshot_callback(step, self) at saved steps."""
        walkers = torch.as_tensor(
            init_walkers, dtype=self.dtype, device=self.device
        )
        if walkers.ndim == 1:
            walkers = walkers.reshape(-1, 1)
        if walkers.shape[1] != self.D:
            raise ValueError(
                f"Expected walkers with shape (N, {self.D}), got {walkers.shape}."
            )

        self.walkers = walkers.clone()
        self.n_walkers = len(self.walkers)
        self._move_cache = None
        self._move_cache_walkers = None
        self._acceptance_sum = None
        self._acceptance_count = 0
        self.effective_time_step = self.time_step
        if self._requested_n_target is None:
            self.n_target = self.n_walkers

        initial_energy = self._evaluate_branching_energy()
        self._branch_energy_prev = initial_energy
        if self._initial_reference_energy == 0.0:
            self.reference_energy = initial_energy.mean()
        else:
            self.reference_energy = torch.tensor(
                self._initial_reference_energy,
                dtype=self.dtype,
                device=self.device,
            )

        self.n_of_walkers = torch.empty(
            self.n_steps, dtype=torch.long, device=self.device
        )
        self.energies = torch.empty(
            self.n_steps, dtype=self.dtype, device=self.device
        )
        self.eloc_means = torch.empty_like(self.energies)
        self.branch_ess_history = torch.empty_like(self.energies)
        self.growth_energies = torch.empty_like(self.energies)
        self.acceptance_history = (
            torch.empty_like(self.energies) if self.metropolis
            else torch.empty(0, dtype=self.dtype, device=self.device)
        )
        requested_snapshots = set(snapshot_steps)
        self.walker_snapshots = {}
        if 0 in requested_snapshots:
            self.walker_snapshots[0] = self.walkers.clone()
            if snapshot_callback is not None:
                snapshot_callback(0, self)

        for step in range(self.n_steps):
            with torch.no_grad():
                self.diffuse()
            if self.metropolis:
                self.acceptance_history[step] = self._last_acceptance

            current_energy = self._evaluate_branching_energy()
            self._update_reference_energy(current_energy.mean())
            ess, growth_energy = self.branch(current_energy)

            self.n_of_walkers[step] = len(self.walkers)
            self.energies[step] = self.reference_energy
            self.eloc_means[step] = self._branch_energy_prev.mean()
            self.branch_ess_history[step] = ess
            self.growth_energies[step] = growth_energy

            completed_steps = step + 1
            if completed_steps in requested_snapshots:
                self.walker_snapshots[completed_steps] = self.walkers.clone()
                if snapshot_callback is not None:
                    snapshot_callback(completed_steps, self)

            if verbose:
                self.logger.info(
                    "Step %d: E_ref=%.8f, <E>=%.8f, N=%d",
                    step,
                    self.reference_energy.item(),
                    self.eloc_means[step].item(),
                    len(self.walkers),
                )

        return self.energies
