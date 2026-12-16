import logging
from typing import Callable, List, Optional, Tuple

import numpy as np

try:
    import jax
    import jax.numpy as jnp
except Exception:
    jax = None
    jnp = None

try:
    from autograd import elementwise_grad as _autograd_elementwise_grad
except ImportError:
    _autograd_elementwise_grad = None


def set_logging_level(level: str | int) -> int:
    """
    Set the root logging level from a string (e.g. "INFO") or numeric value.
    Returns the resolved numeric logging level.
    """
    if isinstance(level, str):
        numeric_level = getattr(logging, level.upper(), None)
        if not isinstance(numeric_level, int):
            raise ValueError(f"Invalid logging level: {level}")
        logging.getLogger().setLevel(numeric_level)
        return numeric_level

    if isinstance(level, int):
        logging.getLogger().setLevel(level)
        return level

    raise TypeError("Logging level must be a string or an integer.")


def _as_walkers(x: np.ndarray, d: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        if d != 1:
            raise ValueError(f"Got 1D init array, but dimension={d}.")
        return x.reshape(-1, 1)
    if x.ndim == 2:
        if x.shape[1] != d:
            raise ValueError(f"Expected walkers with shape (N, {d}), got {x.shape}.")
        return x
    raise ValueError(f"Expected init_walkers with ndim in {{1,2}}, got {x.ndim}.")


def _wavefunction_gradient(
    wavefunction: Callable[[np.ndarray], np.ndarray],
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Return a function that computes grad(psi) for a batch of positions.

    Contract:
        - Input: positions with shape (N, D)
        - Output: grad_psi with shape (N, D)

    If autodiff fails, it falls back to finite differences.
    """
    backend = getattr(wavefunction, "backend", None)

    def fd_grad_batch(x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        n, d = x.shape
        _ = np.asarray(wavefunction(x), dtype=float).reshape(-1)  # psi0 (unused)
        grad = np.zeros((n, d), dtype=float)
        for j in range(d):
            xp = x.copy()
            xm = x.copy()
            xp[:, j] += eps
            xm[:, j] -= eps
            psi_p = np.asarray(wavefunction(xp), dtype=float).reshape(-1)
            psi_m = np.asarray(wavefunction(xm), dtype=float).reshape(-1)
            grad[:, j] = (psi_p - psi_m) / (2.0 * eps)
        return grad

    if backend == "jax" and jax is not None:

        def psi_single(x_single: "jnp.ndarray") -> "jnp.ndarray":
            y = wavefunction(x_single)
            y = jnp.asarray(y)
            if y.ndim == 0:
                return y
            if y.ndim == 1 and y.shape[0] == 1:
                return y[0]
            yb = wavefunction(x_single.reshape(1, -1))
            yb = jnp.asarray(yb)
            if yb.ndim == 1 and yb.shape[0] == 1:
                return yb[0]
            raise ValueError(
                "wavefunction is not compatible with JAX single-point grad."
            )

        try:
            grad_single = jax.grad(psi_single)

            def safe_jax_grad_batch(x: np.ndarray) -> np.ndarray:
                try:
                    x_j = jnp.asarray(x)
                    if x_j.ndim == 1:
                        x_j = x_j.reshape(-1, 1)
                    g = jax.vmap(grad_single)(x_j)
                    return np.asarray(g, dtype=float)
                except Exception:
                    logging.debug("JAX grad failed; using finite differences.")
                    return fd_grad_batch(x)

            return safe_jax_grad_batch
        except Exception:
            logging.debug("Unable to construct JAX grad; using finite differences.")
            return fd_grad_batch

    if backend == "autograd" and _autograd_elementwise_grad is not None:
        autograd_grad_fn = _autograd_elementwise_grad(wavefunction)

        def safe_autograd_grad_batch(x: np.ndarray) -> np.ndarray:
            try:
                g = autograd_grad_fn(x)
                g = np.asarray(g, dtype=float)
                if g.ndim == 1:
                    return g.reshape(-1, 1)
                return g
            except Exception:
                logging.debug("Autograd grad failed; using finite differences.")
                return fd_grad_batch(x)

        return safe_autograd_grad_batch

    return fd_grad_batch


class DiffusionMonteCarlo:
    """
    Diffusion Monte Carlo with optional importance sampling via a trial wavefunction.

    Core conventions:
        - walkers are stored as shape (N, D)
        - if a trial wavefunction is present, branching uses the local energy E_L
        - otherwise, branching uses the potential energy V

    Branching/resampling:
        - branching_mode="fixed" (default): keep population exactly n_target via resampling
        - branching_mode="integer": replicate or remove walkers; population can grow rapidly

    Resampling methods for branching_mode="fixed":
        - resampling="systematic" (default): low-variance stratified resampling
        - resampling="multinomial": simplest but higher variance

    Importance-sampled moves (metropolis=None or True with a trial wavefunction):
        each drift-diffusion move is accepted or rejected with the
        Metropolis-Hastings ratio for psi_T^2, so the move keeps psi_T^2 at any
        time step; moves that change the sign of psi_T are rejected. Branching
        then uses tau_eff = dt * (mean acceptance probability so far). See
        Reynolds et al., J. Chem. Phys. 77, 5593 (1982), and Toulouse, Assaraf
        and Umrigar, arXiv:1508.02989, Sec. 2.2, Eqs. 44-45. metropolis=False
        keeps the plain Euler move.
    """

    def __init__(
        self,
        potential_energy: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        trial_wavefunction: Optional[object] = None,
        n_walkers: int = 5000,
        time_step: float = 0.01,
        max_time: float = 10.0,
        dimension: int = 1,
        reference_energy: float = 0.0,
        verbosity: str = "INFO",
        hbar: float = 1.0,
        *,
        n_target: Optional[int] = None,
        pop_control_gamma: float = 0.05,
        eref_smoothing: float = 0.0,
        branch_exponent_clip: float = 20.0,
        branching_mode: str = "fixed",
        resampling: str = "systematic",
        metropolis: Optional[bool] = None,
    ):
        self.verbosity = set_logging_level(verbosity)
        self.logger = logging.getLogger(__name__)

        self.potential_energy = potential_energy
        self.trial_wavefunction = trial_wavefunction

        self.time_step = float(time_step)
        self.max_time = float(max_time)
        self.n_steps = int(self.max_time / self.time_step)
        self.D = int(dimension)
        self.hbar = float(hbar)

        self.n_walkers = int(n_walkers)
        self.N0 = int(n_walkers)
        self.N1 = int(n_walkers)

        self.n_target = int(n_target) if n_target is not None else int(n_walkers)
        self.pop_control_gamma = float(pop_control_gamma)
        self.eref_smoothing = float(eref_smoothing)
        self.branch_exponent_clip = float(branch_exponent_clip)

        self.branching_mode = str(branching_mode).lower().strip()
        self.resampling = str(resampling).lower().strip()

        if self.branching_mode not in {"fixed", "integer"}:
            raise ValueError("branching_mode must be 'fixed' or 'integer'.")
        if self.resampling not in {"systematic", "multinomial"}:
            raise ValueError("resampling must be 'systematic' or 'multinomial'.")

        self.reference_energy = float(reference_energy)

        self.walkers: Optional[np.ndarray] = None
        self._branch_energy_prev: Optional[np.ndarray] = None
        self.branch_ess_history = []

        self._trial_has_grad_log = callable(
            getattr(trial_wavefunction, "grad_log", None)
        )
        self._use_fd_trial = False

        self.local_energy: Optional[Callable[[np.ndarray], np.ndarray]] = None
        self._psi_grad_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None

        if self.trial_wavefunction is not None:
            self.logger.info("Using trial wavefunction for importance-sampled DMC.")
            trial_local_energy = getattr(self.trial_wavefunction, "local_energy", None)
            if callable(trial_local_energy):
                self.local_energy = trial_local_energy
            else:
                self.logger.info(
                    "Using finite-difference local energy (no analytic local_energy provided)."
                )
                self._use_fd_trial = True
                self.local_energy = self._finite_difference_local_energy

            if not self._trial_has_grad_log and not self._use_fd_trial:
                self._psi_grad_fn = _wavefunction_gradient(self.trial_wavefunction)
        else:
            self.logger.info("No trial wavefunction provided. Using standard DMC.")

        if metropolis is None:
            metropolis = self.trial_wavefunction is not None
        self.metropolis = bool(metropolis)
        if self.metropolis and self.trial_wavefunction is None:
            raise ValueError("metropolis requires a trial wavefunction.")
        if self.metropolis and not callable(self.trial_wavefunction):
            raise ValueError(
                "The Metropolis-adjusted move evaluates psi_T; pass a callable "
                "trial wavefunction or metropolis=False for the Euler move."
            )
        self.effective_time_step = self.time_step
        self.acceptance_history: List[float] = []
        self._acceptance_sum = 0.0
        self._trial_cache = None

        self.n_of_walkers: List[int] = []
        self.energies: List[float] = []
        self.eloc_means: List[float] = []

    def _positions_for_evaluation(self) -> np.ndarray:
        if self.walkers is None:
            raise ValueError("Walkers have not been initialized.")
        return self.walkers

    def _finite_difference_grad_lap(
        self, positions: np.ndarray, epsilon: float = 1e-4
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute grad(psi), laplacian(psi), and psi using finite differences.
        This is used as a fallback if the trial wavefunction does not provide gradients and autodiff is not available.
        """
        if self.trial_wavefunction is None:
            raise ValueError(
                "Finite difference derivatives require a trial wavefunction."
            )

        x = np.asarray(positions, dtype=float)
        if x.ndim == 1:
            x = x.reshape(-1, 1)

        psi0 = np.asarray(self.trial_wavefunction(x), dtype=float).reshape(-1)
        if np.any(psi0 == 0.0):
            raise ZeroDivisionError("Trial wavefunction evaluates to zero.")

        n, d = x.shape
        grad = np.zeros((n, d), dtype=float)
        lap = np.zeros(n, dtype=float)

        for j in range(d):
            xp = x.copy()
            xm = x.copy()
            xp[:, j] += epsilon
            xm[:, j] -= epsilon

            psi_p = np.asarray(self.trial_wavefunction(xp), dtype=float).reshape(-1)
            psi_m = np.asarray(self.trial_wavefunction(xm), dtype=float).reshape(-1)

            grad[:, j] = (psi_p - psi_m) / (2.0 * epsilon)
            lap += (psi_p - 2.0 * psi0 + psi_m) / (epsilon**2)

        return grad, lap, psi0

    def _finite_difference_local_energy(
        self, positions: np.ndarray, epsilon: float = 1e-4
    ) -> np.ndarray:
        grad, lap, psi0 = self._finite_difference_grad_lap(positions, epsilon=epsilon)
        kinetic = -(self.hbar**2 / 2.0) * (lap / psi0)

        if self.potential_energy is None:
            potential = 0.0
        else:
            potential = np.asarray(
                self.potential_energy(positions), dtype=float
            ).reshape(-1)

        return kinetic + potential

    def _evaluate_branching_energy(self, positions: np.ndarray) -> np.ndarray:
        """
        Returns the energy used in the branching factor:
            - local energy E_L if a trial wavefunction is present
            - potential energy V otherwise
        """
        if self.trial_wavefunction is not None:
            assert self.local_energy is not None
            return np.asarray(self.local_energy(positions), dtype=float).reshape(-1)

        if self.potential_energy is None:
            raise ValueError("No potential energy function provided.")
        return np.asarray(self.potential_energy(positions), dtype=float).reshape(-1)

    def _update_reference_energy(self, mean_energy: float, n_curr: int) -> float:
        dt = self.time_step
        gamma = self.pop_control_gamma
        n_curr = max(1, int(n_curr))
        n_target = max(1, int(self.n_target))

        eref_raw = float(mean_energy) + (gamma / dt) * np.log(n_target / n_curr)

        s = self.eref_smoothing
        if s <= 0.0 or s >= 1.0:
            return eref_raw
        return (1.0 - s) * float(self.reference_energy) + s * eref_raw

    def diffuse(self) -> None:
        if self.walkers is None:
            raise ValueError(
                "Walkers have not been initialized. Cannot call diffuse()."
            )

        dt = self.time_step
        sigma = np.sqrt(dt) * self.hbar
        normal = sigma * np.random.normal(0.0, 1.0, size=self.walkers.shape)

        if self.trial_wavefunction is None:
            self.walkers = self.walkers + normal
            return

        if self.metropolis:
            self._metropolis_diffuse(normal)
            return

        positions = self._positions_for_evaluation()

        if self._trial_has_grad_log:
            grad_log = np.asarray(
                self.trial_wavefunction.grad_log(positions), dtype=float
            )
            drift = (self.hbar**2) * dt * grad_log
            self.walkers = self.walkers + normal + drift
            return

        if self._use_fd_trial:
            grad_psi, _lap, psi = self._finite_difference_grad_lap(positions)
        else:
            assert self._psi_grad_fn is not None
            grad_psi = np.asarray(self._psi_grad_fn(positions), dtype=float)
            psi = np.asarray(self.trial_wavefunction(positions), dtype=float).reshape(
                -1
            )

        if np.any(psi == 0.0):
            raise ZeroDivisionError("Trial wavefunction evaluates to zero.")

        drift = (self.hbar**2) * dt * (grad_psi / psi[:, None])
        self.walkers = self.walkers + normal + drift

    def _trial_terms(self, positions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return grad(log psi_T) and psi_T at ``positions``."""
        if self._trial_has_grad_log:
            grad_log = np.asarray(
                self.trial_wavefunction.grad_log(positions), dtype=float
            )
            psi = np.asarray(self.trial_wavefunction(positions), dtype=float)
            return grad_log, psi.reshape(-1)
        if self._use_fd_trial:
            grad_psi, _lap, psi = self._finite_difference_grad_lap(positions)
        else:
            assert self._psi_grad_fn is not None
            grad_psi = np.asarray(self._psi_grad_fn(positions), dtype=float)
            psi = np.asarray(self.trial_wavefunction(positions), dtype=float).reshape(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return grad_psi / psi[:, None], psi

    def _metropolis_diffuse(self, normal: np.ndarray) -> None:
        """Propose the drift-diffusion move, then accept it for psi_T^2."""
        current = self.walkers
        if self._trial_cache is None or self._trial_cache[0] is not current:
            self._trial_cache = (current, *self._trial_terms(current))
        _, grad_log, psi = self._trial_cache
        dt = self.time_step
        variance = (self.hbar**2) * dt
        proposal = current + normal + variance * grad_log
        proposal_grad_log, proposal_psi = self._trial_terms(proposal)
        backward = current - proposal - variance * proposal_grad_log
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            log_ratio = (
                2.0 * (np.log(np.abs(proposal_psi)) - np.log(np.abs(psi)))
                - np.sum(backward**2, axis=1) / (2.0 * variance)
                + np.sum(normal**2, axis=1) / (2.0 * variance)
            )
            probability = np.exp(np.minimum(log_ratio, 0.0))
        same_sign = np.sign(proposal_psi) == np.sign(psi)
        probability = np.where(same_sign & np.isfinite(probability), probability, 0.0)
        accept = np.random.random(len(current)) < probability
        self.walkers = np.where(accept[:, None], proposal, current)
        self._trial_cache = (
            self.walkers,
            np.where(accept[:, None], proposal_grad_log, grad_log),
            np.where(accept, proposal_psi, psi),
        )
        mean_probability = float(np.mean(probability))
        self.acceptance_history.append(mean_probability)
        self._acceptance_sum += mean_probability
        self.effective_time_step = (
            dt * self._acceptance_sum / len(self.acceptance_history)
        )

    def _reindex_trial_cache(self, previous: np.ndarray, idx: np.ndarray) -> None:
        if self._trial_cache is not None and self._trial_cache[0] is previous:
            _, grad_log, psi = self._trial_cache
            self._trial_cache = (self.walkers, grad_log[idx], psi[idx])

    @staticmethod
    def _normalize_weights(w: np.ndarray) -> np.ndarray:
        w = np.asarray(w, dtype=float).reshape(-1)
        w_sum = float(np.sum(w))
        if not np.isfinite(w_sum) or w_sum <= 0.0:
            # Fallback: uniform distribution
            return np.full_like(w, 1.0 / max(1, w.size), dtype=float)
        return w / w_sum

    @staticmethod
    def _systematic_resample(p: np.ndarray, n: int) -> np.ndarray:
        """
        Systematic resampling (a.k.a. stratified with one random offset).
        Returns indices of length n.
        """
        p = np.asarray(p, dtype=float).reshape(-1)
        cdf = np.cumsum(p)
        cdf[-1] = 1.0  # guard against rounding errors
        u0 = np.random.random() / n
        u = u0 + (np.arange(n, dtype=float) / n)
        return np.searchsorted(cdf, u, side="left")

    @staticmethod
    def _multinomial_resample(p: np.ndarray, n: int) -> np.ndarray:
        p = np.asarray(p, dtype=float).reshape(-1)
        return np.random.choice(p.size, size=n, replace=True, p=p)

    def branch(self, current_energy: Optional[np.ndarray] = None) -> None:
        """
        Branching step.

        - branching_mode="fixed": compute weights and resample exactly n_target walkers.
        - branching_mode="integer": replicate or remove walkers with a variable population.
        """
        if self.walkers is None:
            raise ValueError("Walkers have not been initialized. Cannot call branch().")

        positions = self._positions_for_evaluation()
        eloc_new = (
            np.asarray(current_energy, dtype=float).reshape(-1)
            if current_energy is not None
            else self._evaluate_branching_energy(positions)
        )

        if self._branch_energy_prev is None:
            self._branch_energy_prev = eloc_new.copy()

        eloc_old = self._branch_energy_prev
        dt = self.effective_time_step
        eref = float(self.reference_energy)

        # Average the energies before and after diffusion to compute log weights.
        expo = -0.5 * dt * (eloc_new + eloc_old - 2.0 * eref)
        expo = np.clip(expo, -self.branch_exponent_clip, self.branch_exponent_clip)

        w = np.exp(expo)
        w_sum = float(np.sum(w))
        if np.isfinite(w_sum) and w_sum > 0.0:
            ess = (w_sum * w_sum) / float(np.sum(w * w))
        else:
            ess = float("nan")
        self.branch_ess_history.append(float(ess))

        if self.branching_mode == "fixed":
            # Stable fixed-population resampling
            # Weights are proportional to exp(expo)
            p = self._normalize_weights(w)

            n_target = max(1, int(self.n_target))
            if self.resampling == "systematic":
                idx = self._systematic_resample(p, n_target)
            else:
                idx = self._multinomial_resample(p, n_target)

            previous = self.walkers
            self.walkers = self.walkers[idx]
            self._reindex_trial_cache(previous, idx)
            self._branch_energy_prev = eloc_new[idx]
            self.N1 = int(self.walkers.shape[0])
            return

        # Draw an integer number of copies for each walker.
        u = np.random.random(size=w.shape)
        n_copies = np.floor(w + u).astype(int)

        idx = np.repeat(np.arange(self.walkers.shape[0]), n_copies)
        if idx.size == 0:
            raise RuntimeError(
                "All walkers were eliminated during branching. "
                "Reduce time_step, increase n_walkers, or tune pop_control_gamma/eref_smoothing."
            )

        previous = self.walkers
        self.walkers = self.walkers[idx]
        self._reindex_trial_cache(previous, idx)
        self._branch_energy_prev = eloc_new[idx]
        self.N1 = int(self.walkers.shape[0])

    def run(
        self, init_walkers: np.ndarray, verbose: bool = False, **kwargs
    ) -> List[float]:
        """
        Run the DMC simulation and return the reference energy history.

        Useful histories are also available as:
            - self.n_of_walkers
            - self.eloc_means
        """
        for key, value in kwargs.items():
            if key == "verbosity":
                self.verbosity = set_logging_level(value)
                self.logger.info("Updated logging verbosity to %s.", value)
                continue
            if hasattr(self, key):
                setattr(self, key, value)
                self.logger.info("Updated attribute '%s' to: %s", key, value)
                continue
            raise AttributeError(
                f"'DiffusionMonteCarlo' object has no attribute '{key}'"
            )

        self.walkers = _as_walkers(init_walkers, d=self.D)
        self.N0 = int(self.walkers.shape[0])
        self.N1 = int(self.walkers.shape[0])
        self.n_walkers = int(self.walkers.shape[0])

        if self.n_target is None or int(self.n_target) <= 0:
            self.n_target = self.N0
        if self.max_time is not None:
            self.n_steps = int(float(self.max_time) / float(self.time_step))

        self.n_of_walkers = []
        self.energies = []
        self.eloc_means = []
        self.branch_ess_history = []
        self.acceptance_history = []
        self._acceptance_sum = 0.0
        self._trial_cache = None
        self.effective_time_step = self.time_step

        positions0 = self._positions_for_evaluation()
        eloc0 = self._evaluate_branching_energy(positions0)
        self._branch_energy_prev = eloc0.copy()
        if self.reference_energy == 0.0:
            self.reference_energy = float(np.mean(eloc0))

        self.logger.info(
            "Starting %dD DMC: N=%d, steps=%d, dt=%.6g, N_target=%d, gamma=%.3g, smooth=%.3g, branching=%s/%s",
            self.D,
            self.N0,
            self.n_steps,
            self.time_step,
            int(self.n_target),
            self.pop_control_gamma,
            self.eref_smoothing,
            self.branching_mode,
            self.resampling,
        )

        log_interval = max(1, self.n_steps // (20 if verbose else 10))

        for step in range(self.n_steps):
            self.diffuse()

            positions = self._positions_for_evaluation()
            eloc_new = self._evaluate_branching_energy(positions)

            n_curr = int(self.walkers.shape[0])
            mean_eloc_pre = float(np.mean(eloc_new))
            self.reference_energy = self._update_reference_energy(mean_eloc_pre, n_curr)

            self.branch(current_energy=eloc_new)

            self.n_of_walkers.append(int(self.walkers.shape[0]))
            self.energies.append(float(self.reference_energy))
            self.eloc_means.append(float(np.mean(self._branch_energy_prev)))

            if step % log_interval == 0 or step == self.n_steps - 1:
                self.logger.info(
                    "Step %d: E_ref=%.8f, <E>=%.8f, N=%d",
                    step,
                    float(self.reference_energy),
                    float(self.eloc_means[-1]),
                    int(self.walkers.shape[0]),
                )
            if verbose:
                self.logger.debug(
                    "Step %d detail: N=%d, E_ref=%.10f",
                    step,
                    int(self.walkers.shape[0]),
                    float(self.reference_energy),
                )

        return self.energies
