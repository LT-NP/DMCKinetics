"""Exact-trial DMC of the deca-alanine model, without the redundant local energy.

The original pipeline runs importance-sampled DMC with the trial ``psi_T = exp(-U/2)``,
which is the exact ground state of ``H = -div(a grad) + V_q[U]``. Its local
energy ``(H psi_T)/psi_T`` is therefore identically zero: the original code
computes it with Hutchinson probes shared with ``V_q`` and gets exactly 0.0 in
float32 (checked in ``checks.py``). All branching weights are then equal, and
systematic resampling with equal weights returns every walker unchanged. The
walkers are independent drift-diffusion chains with

    z' = z + dt [div a(z) - a(z) grad U(z)] + sqrt(2 dt) chol(a(z)) xi,

which is the move ``../src/torch_dmc.py`` makes. This module makes the same
move (and, optionally, the same Metropolis-Hastings test for ``psi_T^2``).
By default it branches every step, as standard DMC does: it evaluates the
local energy (``local_energy=``, or by default ``original_local_energy(...)``,
the original Hutchinson estimate), reweights the walkers by
``exp(-dt_eff (E_L + E_L') / 2)`` and resamples them systematically, as in
``torch_dmc``. ``branching=False`` uses the analytic local energy, zero, and
skips branching, which saves about 30 times the cost of the move. Resampling
draws from its own generator, so when E_L is zero the two modes give identical
walkers. ``metropolis=False`` is
the plain Euler move used by the earlier long runs.

``a(z)`` is ``a0`` (constant) or ``s(z) a0`` with the scalar ``s`` of
``DecaAlanine.diffusion``.
"""

import math

import numpy as np
import torch

TWO_PI = 2.0 * math.pi


def wrap(points):
    return torch.remainder(points + math.pi, TWO_PI) - math.pi


class ExactTrialSampler:
    """Many independent walkers moved in parallel on the GPU."""

    def __init__(self, energy_model, a0, *, time_step, state_coefficients=None,
                 metropolis=True, seed=0, device="cuda", dtype=torch.float32, local_energy=None,
                 branching=True):
        self.model = energy_model
        self.device, self.dtype = torch.device(device), dtype
        self.a0 = torch.as_tensor(a0, dtype=dtype, device=self.device)
        self.chol = torch.linalg.cholesky(self.a0)
        self.dimension = len(a0)
        self.dt = float(time_step)
        self.metropolis = bool(metropolis)
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self.state = None
        if state_coefficients is not None:
            c = torch.as_tensor(state_coefficients, dtype=dtype, device=self.device)
            self.s0, self.s_cos, self.s_sin = c[0], c[1:1 + self.dimension], c[1 + self.dimension:]
        else:
            self.s0 = None
        self.accepted = 0.0
        self.proposed = 0
        # branching: evaluate the local energy (default: the original Hutchinson
        # estimate) and branch every step. Otherwise: analytic zero, no branching.
        if branching and local_energy is None:
            local_energy = original_local_energy(energy_model, a0, state_coefficients=state_coefficients,
                                                 seed=int(seed) + 1, device=device)
        self.local_energy = local_energy if branching else None
        self.branch_generator = torch.Generator(device=self.device).manual_seed(int(seed) + 7919)
        self.local_energy_max = 0.0       # largest |E_L| seen
        self.ess_min = float("inf")       # smallest branching effective sample size

    # Fields -----------------------------------------------------------------
    def _terms(self, points):
        """U, the drift and the noise scale sqrt(s) at ``points``."""
        with torch.enable_grad():
            x = points.detach().requires_grad_(True)
            energy = self.model(x)
            gradient, = torch.autograd.grad(energy.sum(), x)
        drift = -self.dt * gradient @ self.a0          # a0 symmetric
        if self.s0 is None:
            return energy.detach(), drift, None
        s = self.s0 + torch.cos(points) @ self.s_cos + torch.sin(points) @ self.s_sin
        grad_s = -torch.sin(points) * self.s_cos + torch.cos(points) * self.s_sin
        drift = s[:, None] * drift + self.dt * grad_s @ self.a0
        return energy.detach(), drift, s

    # Moves ------------------------------------------------------------------
    def start(self, walkers):
        self.walkers = torch.as_tensor(walkers, dtype=self.dtype, device=self.device).clone()
        self.state = self._terms(self.walkers)
        if self.local_energy is not None:
            self.previous_local_energy = self._evaluate_local_energy()

    def _evaluate_local_energy(self):
        with torch.enable_grad():          # the Hutchinson estimate differentiates U
            values = torch.as_tensor(self.local_energy(self.walkers), dtype=self.dtype,
                                     device=self.device).reshape(-1).detach()
        self.local_energy_max = max(self.local_energy_max, float(values.abs().max()))
        return values

    def _branch(self):
        """Reweight by the local energy and resample systematically (torch_dmc convention)."""
        current = self._evaluate_local_energy()
        time_step = self.dt * (self.acceptance if self.metropolis and self.proposed else 1.0)
        exponent = (-0.5 * time_step * (current + self.previous_local_energy)).clamp(-20.0, 20.0)
        # float64: in float32 the cumulative sum of n equal weights drifts by about
        # n * 1e-7, and equal-weight resampling then replaces ~0.05% of 10,000
        # walkers per step (it does so in torch_dmc) instead of none.
        probability = torch.softmax(exponent.double(), dim=0)
        self.ess_min = min(self.ess_min, float(1.0 / probability.square().sum()))
        n = len(probability)
        offset = torch.rand((), dtype=torch.float64, device=self.device, generator=self.branch_generator)
        positions = (torch.arange(n, dtype=torch.float64, device=self.device) + offset) / n
        cumulative = torch.cumsum(probability, dim=0)
        cumulative[-1] = 1.0
        indices = torch.searchsorted(cumulative, positions).clamp(max=n - 1)
        self.walkers = self.walkers[indices]
        self.state = tuple(None if term is None else term[indices] for term in self.state)
        self.previous_local_energy = current[indices]

    @torch.no_grad()
    def step(self):
        energy, drift, s = self.state
        noise = torch.randn(self.walkers.shape, dtype=self.dtype, device=self.device,
                            generator=self.generator)
        scale = math.sqrt(2.0 * self.dt)
        kick = noise @ self.chol.T
        if s is not None:
            kick = kick * torch.sqrt(s)[:, None]
        proposal = wrap(self.walkers + scale * kick + drift)
        new_state = self._terms(proposal)
        if not self.metropolis:
            self.walkers, self.state = proposal, new_state
            if self.local_energy is not None:
                self._branch()
            return
        new_energy, new_drift, new_s = new_state
        backward = self.walkers - proposal - new_drift
        backward = backward - TWO_PI * torch.round(backward / TWO_PI)
        backward = torch.linalg.solve_triangular(self.chol, backward.T / scale, upper=False).T
        if new_s is not None:
            backward = backward / torch.sqrt(new_s)[:, None]
        log_ratio = (energy - new_energy
                     - 0.5 * backward.square().sum(1) + 0.5 * noise.square().sum(1))
        if s is not None:
            log_ratio += 0.5 * self.dimension * (torch.log(s) - torch.log(new_s))
        probability = torch.exp(log_ratio.clamp(max=0.0)).nan_to_num(0.0)
        accept = torch.rand(len(probability), dtype=self.dtype, device=self.device,
                            generator=self.generator) < probability
        self.walkers = torch.where(accept[:, None], proposal, self.walkers)
        self.state = tuple(None if old is None else
                           torch.where(accept.view(-1, *([1] * (old.ndim - 1))), new, old)
                           for new, old in zip(new_state, self.state))
        self.accepted += float(probability.mean())
        self.proposed += 1
        if self.local_energy is not None:
            self._branch()

    @property
    def acceptance(self):
        return self.accepted / max(self.proposed, 1)


def original_local_energy(energy_model, a0, *, state_coefficients=None, trace_probes=4,
                          batch_size=10_000, seed=1, device="cuda"):
    """The Hutchinson local energy of ``DecaAlanine.quantum.LearnedHamiltonian``."""
    from DecaAlanine.diffusion import StateDiffusion
    from DecaAlanine.quantum import LearnedHamiltonian

    device = torch.device(device)
    if state_coefficients is None:
        diffusion, divergence = torch.as_tensor(a0, dtype=torch.float32, device=device), None
    else:
        field = StateDiffusion(a0, state_coefficients, dtype=torch.float32, device=device)
        diffusion, divergence = field.tensor, field.divergence
    hamiltonian = LearnedHamiltonian(
        energy_model, diffusion, divergence, trace_generator=torch.Generator(device=device).manual_seed(seed),
        trace_probes=trace_probes, batch_size=batch_size)
    return hamiltonian.local_energy


def helix_counts_torch(points):
    """``DecaAlanine.structures.helix_counts`` on the GPU (interior residues)."""
    phi, psi = torch.rad2deg(points[:, :8]), torch.rad2deg(points[:, 8:])
    return ((phi > -100) & (phi < -30) & (psi > -80) & (psi < -10)).sum(1)


def load_model(device="cuda", weights=None):
    """Network, a0 and s(z) of the paper model (``DecaAlanine/data/original``).

    ``weights``: optional file replacing the network: a state dict of the
    paper architecture, or a checkpoint ``{"model_config", "state_dict"}``."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for path in (root, root / "src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from DecaAlanine.inputs import DMC_CONFIG, ORIGINAL_DIR, load_npz
    from DecaAlanine.score_matching.model import load_energy_model

    dataset = load_npz(ORIGINAL_DIR / "dataset.npz")
    model, _ = load_energy_model(ORIGINAL_DIR / "energy_model.pt", torch.device(device))
    if weights is not None:
        saved = torch.load(weights, map_location=device, weights_only=False)
        if saved.get("kind") == "corrected":   # network + per-residue correction (maxent_correction.py)
            from DecaAlanine.gedmd_features import residue_frequencies
            from DecaAlanine.maxent_correction import CorrectedEnergy, ResidueCorrection
            base_weights = Path(saved["base_weights"])
            if not base_weights.exists() and "DecaAlanineAnalysis" in base_weights.parts:
                old_folder = base_weights.parts.index("DecaAlanineAnalysis")
                base_weights = (root / "DecaAlanine").joinpath(*base_weights.parts[old_folder + 1:])
            base, dataset, base_dt = load_model(device, base_weights)
            correction = ResidueCorrection(residue_frequencies(saved["order"])).to(device)
            correction.coefficients.copy_(saved["coefficients"].to(device))
            model = CorrectedEnergy(base, correction).eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            return model, dataset, base_dt
        if "model_config" in saved:          # a full checkpoint (any architecture)
            from DecaAlanine.score_matching.model import PeriodicEnergy
            model = PeriodicEnergy(**saved["model_config"]).to(device)
            saved = saved["state_dict"]
        model.load_state_dict(saved)
        model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    base_dt = DMC_CONFIG["time_step_normalized"] / float(np.trace(dataset["a0"]) / len(dataset["a0"]))
    return model, dataset, base_dt
