"""Compute FEM references, DMC samples, and gEDMD relaxation estimates."""

import json
import sys
from pathlib import Path

import numpy as np
import scipy as sp
from scipy.linalg import eigvalsh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from dmc import DiffusionMonteCarlo
from DoubleWell.potential import DoubleWellMDPotential
from py_molkin.algorithms.gedmd import _gedmd_matrices
from py_molkin.models import PolynomialBasis, RandomFourierFeatures
from py_molkin.util.whitening import whitening_transform_svd
from run_report import data_saved, needs_update

K = 2.5
FEM_DOMAIN = (-2.5, 2.5)
FEM_N_ELEMENTS = 360
FEM_BETAS = np.linspace(0.8, 4.0, 17)
SPECTRUM_BETA = 2.0
SPECTRUM_MODES = 6
SPECTRUM_CONFIG = {
    "n_walkers": 10_000, "time_step": 1e-3, "max_time": 4.0,
    "init_domain": (-2.2, 2.2), "seed": 20260605,
    "n_features": 120, "sigma": 1.2, "basis_seed": 20260606, "tol": 1e-9,
}
CONVERGENCE_INIT_DOMAINS = {
    "localized": (-1.01, -0.99),
    "uniform": (-2.2, 2.2),
}
DMC_CONFIG = {
    "n_beta_values": 5,
    "tau_values": [0.05, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
    "n_repetitions": 20,
    "n_walkers": 1_000,
    "time_step": 1e-3,
    "basis_n_features": 120,
    "basis_sigma": 1.2,
    "gedmd_tol": 1e-9,
    "min_ess_fraction": 0.05,
    "seed": 20260612,
}


def double_well_classical_formula(x_values, *, K):
    """Analytic classical double-well potential K * (x^2 - 1)^2."""
    x_values = np.asarray(x_values, dtype=float)
    return float(K) * (x_values**2 - 1.0) ** 2


def dmc_reweighting_weights(samples, *, K, beta):
    """Compute DMC-to-Boltzmann importance weights proportional to ``exp(-beta V(x) / 2)``."""
    samples = np.asarray(samples, dtype=float).reshape(-1)
    potential_values = double_well_classical_formula(samples, K=K)
    return np.exp(-0.5 * float(beta) * potential_values)


def effective_sample_size(weights):
    """Compute the standard importance-sampling effective sample size ``(sum w)^2 / sum(w^2)``."""
    weights = np.asarray(weights, dtype=float).reshape(-1)
    finite = np.isfinite(weights) & (weights >= 0.0)
    weights = weights[finite]
    if weights.size == 0:
        return np.nan
    denom = float(np.sum(weights * weights))
    if denom <= 0.0 or not np.isfinite(denom):
        return np.nan
    return float(np.sum(weights) ** 2 / denom)


def run_double_well_dmc_sampler(
    *,
    K,
    beta,
    n_walkers=10_000,
    time_step=1e-3,
    max_time=4.0,
    init_domain=(-2.2, 2.2),
    seed=20260605,
):
    """Run DMC for the quantum double well and return the sampler and energies."""
    rng = np.random.default_rng(int(seed))
    np.random.seed(int(seed))

    quantum_potential = DoubleWellMDPotential(K=float(K), beta=float(beta))
    init_walkers = rng.uniform(
        float(init_domain[0]), float(init_domain[1]), size=(int(n_walkers), 1)
    )

    dmc = DiffusionMonteCarlo(
        potential_energy=quantum_potential,
        n_walkers=int(n_walkers),
        n_target=int(n_walkers),
        time_step=float(time_step),
        max_time=float(max_time),
        dimension=1,
        hbar=np.sqrt(2.0 / float(beta)),
        pop_control_gamma=0.05,
        eref_smoothing=0.05,
        branching_mode="fixed",
        resampling="systematic",
        verbosity="WARNING",
    )
    energies = dmc.run(init_walkers=init_walkers, verbose=False)
    return {
        "dmc": dmc,
        "energies": np.asarray(energies, dtype=float),
    }


def build_constant_rff_basis(*, n_features, sigma, dimension=1, seed=20260606):
    """Build a constant plus random Fourier features."""
    rng = np.random.default_rng(int(seed))
    omega = float(sigma) * rng.normal(size=(int(n_features), int(dimension)))
    rff = RandomFourierFeatures(omega=omega, real=True, seed=int(seed) + 1)
    constant = PolynomialBasis(d=rff.d, degree=0)
    return constant + rff


def make_interval_fem_space(*, domain, n_elements):
    """Create a 1D DolfinX P1 function space on a uniform Gmsh interval mesh."""
    import gmsh
    from mpi4py import MPI
    from dolfinx import fem, io
    import ufl

    comm = MPI.COMM_WORLD
    mpi_rank = 0
    gdim = 1
    left = float(domain[0])
    length = float(domain[1] - domain[0])
    n_elements = int(n_elements)
    if length <= 0.0 or n_elements <= 0:
        raise ValueError("Require domain[1] > domain[0] and n_elements > 0.")

    should_finalize = not gmsh.isInitialized()
    if should_finalize:
        gmsh.initialize()

    model_name = f"double_well_timescale_sweep_{n_elements}"
    try:
        gmsh.model.add(model_name)
        mesh_width = length / n_elements
        num_nodes = n_elements + 1
        domain_marker = 1

        p1 = gmsh.model.geo.addPoint(left, 0.0, 0.0, mesh_width)
        p2 = gmsh.model.geo.addPoint(left + length, 0.0, 0.0, mesh_width)
        line = gmsh.model.geo.addLine(p1, p2)
        gmsh.model.geo.mesh.setTransfiniteCurve(line, num_nodes)
        gmsh.model.geo.synchronize()
        gmsh.model.addPhysicalGroup(1, [line], domain_marker, name="Line1")
        gmsh.model.mesh.generate(1)

        meshdata = io.gmsh.model_to_mesh(gmsh.model, comm, mpi_rank, gdim)
    finally:
        if should_finalize:
            gmsh.finalize()

    omega = meshdata.mesh
    function_space = fem.functionspace(omega, ("Lagrange", 1))
    measure = ufl.Measure("dx", domain=omega)
    return omega, function_space, measure


def dolfinx_matrix_to_csr(matrix):
    """Convert an assembled DolfinX matrix to SciPy CSR format."""
    assemble = getattr(matrix, "assemble", None)
    if callable(assemble):
        assemble()
    return sp.sparse.csr_matrix((matrix.data, matrix.indices, matrix.indptr))


def fem_generator_eigenvalues_for_beta(beta_value, *, K, function_space, measure, n_modes):
    """Solve A u = lambda G u for the overdamped double-well generator at one beta."""
    from dolfinx import fem
    import ufl

    beta_value = float(beta_value)
    if beta_value <= 0.0:
        raise ValueError("beta must be positive.")

    def boltzmann_weight(x):
        return np.exp(-beta_value * double_well_classical_formula(x[0], K=K))

    weight = fem.Function(function_space)
    weight.interpolate(boltzmann_weight)

    trial = ufl.TrialFunction(function_space)
    test = ufl.TestFunction(function_space)
    stiffness_form = (1.0 / beta_value * ufl.inner(ufl.grad(test), ufl.grad(trial)) * weight) * measure
    mass_form = (test * trial * weight) * measure

    stiffness = dolfinx_matrix_to_csr(fem.assemble_matrix(fem.form(stiffness_form)))
    mass = dolfinx_matrix_to_csr(fem.assemble_matrix(fem.form(mass_form)))

    subset_last = min(int(n_modes) - 1, stiffness.shape[0] - 1)
    eigvals = sp.linalg.eigh(
        stiffness.toarray(),
        mass.toarray(),
        subset_by_index=[0, subset_last],
        check_finite=False,
    )[0]
    eigvals = np.sort(np.real_if_close(eigvals, tol=1000).astype(float))
    eigvals[np.abs(eigvals) < 1e-12] = 0.0
    return eigvals


def pymolkin_generator_model_rates_from_samples(samples, basis, *, weights=None, beta=None, tol=1e-9):
    """Estimate relaxation rates with reversible gEDMD and feature SVD whitening."""
    if beta is None:
        raise ValueError("beta must be provided for overdamped reversible gEDMD.")
    samples = np.asarray(samples, dtype=float)
    sample_weights = None if weights is None else np.asarray(weights, dtype=float)
    # Truncate weighted-feature singular values using the relative cutoff tol.
    weighted_features, stiffness = _gedmd_matrices(
        basis, samples, diffusion=2.0 / float(beta), weights=sample_weights
    )
    whitening = whitening_transform_svd(
        weighted_features, tol=float(tol), complex_valued=basis._complex_valued
    )
    generator_matrix = whitening.conj().T @ stiffness @ whitening
    generator_matrix = 0.5 * (generator_matrix + generator_matrix.T)
    generator_evals = eigvalsh(generator_matrix)
    rates = np.sort(-np.real_if_close(generator_evals, tol=1000.0))
    rates[np.abs(rates) < float(tol)] = 0.0
    if rates[0] < -float(tol):
        raise ValueError(f"Negative relaxation rate: {rates[0]}")
    return rates


def prepare_data(data_dir, refresh=False, convergence_init="uniform"):
    """Build independent FEM, single-run spectrum, and repeated DMC snapshots."""
    from sampling import run_convergence

    data_dir.mkdir(parents=True, exist_ok=True)
    dmc_config = {**DMC_CONFIG, "init_domain": CONVERGENCE_INIT_DOMAINS[convergence_init]}
    metadata = {
        "source_notebook": "Notebooks/Paper/DoubleWell.ipynb",
        "K": K, "fem_domain": FEM_DOMAIN, "fem_n_elements": FEM_N_ELEMENTS,
        "numpy_version": np.__version__, "scipy_version": sp.__version__,
        "generator": "-grad(V).grad + (1/beta)*Laplacian",
        "gedmd_whitening": "PyMolkin weighted-feature SVD with relative singular-value cutoff tol",
        "gedmd_api": "pre-batching gedmd_rev via _gedmd_matrices and whitening_transform_svd",
        "gedmd_reference_commit": "cecfb882a345543caa2d8a3b0422d0422fca52f1",
        "dmc_reweighting": "exp(-beta*V/2)",
        "spectrum_config": SPECTRUM_CONFIG, "dmc_config": dmc_config,
        "convergence_initialization": convergence_init,
    }
    metadata_array = np.array(json.dumps(metadata))
    fem_file = data_dir / "fem_reference.npz"
    if needs_update(fem_file, "fem", force=refresh):
        _, space, measure = make_interval_fem_space(domain=FEM_DOMAIN, n_elements=FEM_N_ELEMENTS)
        # The spectrum uses beta=2 even when it is outside the convergence sweep.
        reference_betas = np.unique(np.append(FEM_BETAS, SPECTRUM_BETA))
        eigenvalues = np.array([
            fem_generator_eigenvalues_for_beta(beta, K=K, function_space=space,
                                              measure=measure, n_modes=8)
            for beta in reference_betas
        ])
        if np.any(eigenvalues[:, 1] <= 1e-12) or np.any(eigenvalues[:, 0] < -1e-8):
            raise RuntimeError("Invalid stationary or slow FEM eigenvalue.")
        # Kramers-Langer approximation with friction=1 and mass=1e-5.
        mass, friction = 1e-5, 1.0
        omega_min = np.sqrt(8 * K / mass)
        omega_barrier = np.sqrt(4 * K / mass)
        gamma = friction / mass
        lambda_plus = omega_barrier**2 / (gamma / 2 + np.sqrt((gamma / 2)**2 + omega_barrier**2))
        kramers_rates = lambda_plus * omega_min / (2 * np.pi * omega_barrier) * np.exp(-reference_betas * K)
        np.savez_compressed(
            fem_file, betas=reference_betas, eigenvalues=eigenvalues,
            relaxation_times=1 / eigenvalues[:, 1],
            kramers_relaxation_times=1 / (2 * kramers_rates), metadata=metadata_array,
        )
        data_saved(fem_file)
    with np.load(fem_file, allow_pickle=False) as saved:
        fem_data = dict(saved)

    spectrum_file = data_dir / "spectrum.npz"
    if needs_update(spectrum_file, "spectrum", force=refresh, depends_on=(fem_file,)):
        config = SPECTRUM_CONFIG
        run = run_double_well_dmc_sampler(
            K=K, beta=SPECTRUM_BETA, n_walkers=config["n_walkers"],
            time_step=config["time_step"], max_time=config["max_time"],
            init_domain=config["init_domain"], seed=config["seed"],
        )
        samples = np.asarray(run["dmc"].walkers).reshape(-1)
        if samples.size == 0 or not np.all(np.isfinite(samples)):
            raise ValueError("DMC returned empty or non-finite walker samples.")
        weights = dmc_reweighting_weights(samples, K=K, beta=SPECTRUM_BETA)
        if effective_sample_size(weights) / samples.size < DMC_CONFIG["min_ess_fraction"]:
            raise ValueError("Insufficient effective samples for the spectrum comparison.")
        basis = build_constant_rff_basis(n_features=config["n_features"], sigma=config["sigma"],
                                         seed=config["basis_seed"])
        rates = pymolkin_generator_model_rates_from_samples(
            samples[:, None], basis, weights=weights, beta=SPECTRUM_BETA, tol=config["tol"]
        )
        fem_index = np.flatnonzero(np.isclose(fem_data["betas"], SPECTRUM_BETA))[0]
        np.savez_compressed(
            spectrum_file, fem_rates=fem_data["eigenvalues"][fem_index, :SPECTRUM_MODES],
            dmc_rates=rates[:SPECTRUM_MODES],
            annotation=np.array(
                rf"$\beta={SPECTRUM_BETA:g}$, $\tau_{{\mathrm{{DMC}}}}={config['max_time']:g}$"
            ),
            metadata=metadata_array,
        )
        data_saved(spectrum_file)

    convergence_name = ("dmc_convergence.npz" if convergence_init == "localized"
                        else "dmc_convergence_uniform.npz")
    convergence_file = data_dir / convergence_name
    if needs_update(
        convergence_file, "convergence", force=refresh, depends_on=(fem_file,)
    ):
        config = dmc_config
        betas = FEM_BETAS[:config["n_beta_values"]]
        basis = build_constant_rff_basis(n_features=config["basis_n_features"],
                                         sigma=config["basis_sigma"], seed=config["seed"])

        def estimate(beta, tau, seed):
            run = run_double_well_dmc_sampler(
                K=K, beta=beta, n_walkers=config["n_walkers"], time_step=config["time_step"],
                max_time=tau, init_domain=config["init_domain"], seed=seed,
            )
            samples = np.asarray(run["dmc"].walkers).reshape(-1)
            if samples.size == 0 or not np.all(np.isfinite(samples)):
                raise ValueError("DMC returned empty or non-finite walker samples.")
            weights = dmc_reweighting_weights(samples, K=K, beta=beta)
            ess_fraction = effective_sample_size(weights) / samples.size
            if not np.isfinite(ess_fraction) or ess_fraction < config["min_ess_fraction"]:
                raise ValueError(f"ESS below threshold: {ess_fraction}")
            rates = pymolkin_generator_model_rates_from_samples(
                samples[:, None], basis, weights=weights, beta=beta, tol=config["gedmd_tol"]
            )
            return {"rates": rates, "ess_fraction": ess_fraction,
                    "tail_reference_energy": np.mean(run["energies"][-200:])}

        data = run_convergence(betas, config, estimate)
        indices = [np.flatnonzero(np.isclose(fem_data["betas"], beta))[0] for beta in betas]
        np.savez_compressed(convergence_file, **data,
                            fem_relaxation_times=fem_data["relaxation_times"][indices], metadata=metadata_array)
        data_saved(convergence_file)
