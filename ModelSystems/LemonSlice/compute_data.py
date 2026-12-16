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
import scipy.sparse.linalg as spla
from LemonSlice.potential import LemonSliceMDPotential
from py_molkin.algorithms.gedmd import gedmd
from py_molkin.models import Gaussian, PolynomialBasis
from run_report import data_saved, needs_update

FEM_BETAS = np.array([0.8, 1.0, 1.2, 1.4, 1.6])
FEM_DOMAIN = (-2.5, 2.5, -2.5, 2.5)
FEM_MESH_WIDTH = 0.07
FEM_N_MODES = 8
FEM_ZERO_TOL = 1e-7
FEM_POSITIVE_RATE_TOL = 1e-10
FEM_NEGATIVE_RATE_TOL = 1e-8
FEM_RESIDUAL_TOL = 1e-5
SPECTRUM_BETA = 1.0
SPECTRUM_TAU = 5.0
SPECTRUM_MODES = 6
DMC_CONFIG = {
    "tau_values": [0.25, 0.5, 1.0, 2.5, 5.0],
    "n_repetitions": 20,
    "n_walkers": 1_000,
    "time_step": 1e-3,
    "time_step_by_beta": {0.8: 5e-4},
    "basis_radii": [0.55, 0.75, 0.95, 1.15, 1.35, 1.55],
    "basis_n_angles": 36,
    "basis_sigma": 0.40,
    "gedmd_tol": 1e-8,
    "gedmd_batch_size": 1024,
    "n_spectrum_modes_to_store": 8,
    "min_ess_fraction": 0.05,
    "seed": 20260616,
    "init_radius_mean": 1.0,
    "init_radius_sigma": 0.12,
    "init_radius_min": 0.25,
    "init_phi_margin": 0.08,
}


def dolfinx_matrix_to_csr(matrix):
    """Convert a DolfinX matrix to SciPy CSR format."""
    # DolfinX may return either a PETSc matrix or its own MatrixCSR type.
    if hasattr(matrix, "assemble"):
        matrix.assemble()
    if hasattr(matrix, "scatter_reverse"):
        matrix.scatter_reverse()
    if hasattr(matrix, "to_scipy"):
        return matrix.to_scipy().tocsr()

    data = np.asarray(matrix.data)
    indices = np.asarray(matrix.indices, dtype=np.int32)
    indptr = np.asarray(matrix.indptr, dtype=np.int32)
    shape = matrix.getSize() if hasattr(matrix, "getSize") else (indptr.size - 1, indptr.size - 1)
    return sp.sparse.csr_matrix((data, indices, indptr), shape=shape)


def build_rectangular_mesh(domain, mesh_width):
    """Build the rectangular mesh used for every beta in the sweep."""
    import gmsh
    from mpi4py import MPI
    from dolfinx import io

    xmin, xmax, ymin, ymax = map(float, domain)

    # Clear an existing Gmsh session before building the mesh.
    gmsh_was_open = gmsh.isInitialized()
    if gmsh_was_open:
        gmsh.clear()
    else:
        gmsh.initialize()

    try:
        gmsh.model.add("lemon_slice_2d_domain")
        gmsh.model.occ.addRectangle(xmin, ymin, 0.0, xmax - xmin, ymax - ymin)
        gmsh.model.occ.synchronize()

        surfaces = gmsh.model.getEntities(dim=2)
        gmsh.model.addPhysicalGroup(2, [surface[1] for surface in surfaces], 1)
        gmsh.model.setPhysicalName(2, 1, "domain")

        boundaries = gmsh.model.getBoundary(surfaces, oriented=False)
        gmsh.model.addPhysicalGroup(1, [boundary[1] for boundary in boundaries], 30)
        gmsh.model.setPhysicalName(1, 30, "boundary")

        gmsh.option.setNumber("Mesh.MeshSizeMax", float(mesh_width))
        gmsh.model.mesh.generate(2)
        return io.gmsh.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, 2).mesh
    finally:
        if not gmsh_was_open:
            gmsh.finalize()


def eigenpair_residuals(A, G, evals, evecs):
    """Return a scaled residual for each A v = lambda G v eigenpair."""
    residuals = []
    matrix_scale = max(float(np.linalg.norm(A.data)), float(np.linalg.norm(G.data)), 1.0)

    for eigenvalue, vector in zip(evals, evecs.T):
        Av = A @ vector
        Gv = G @ vector
        error = np.linalg.norm(Av - eigenvalue * Gv)
        natural_scale = np.linalg.norm(Av) + abs(float(eigenvalue)) * np.linalg.norm(Gv)

        # The stationary mode has eigenvalue zero, so its natural scale can be
        # nearly zero as well. The matrix scale avoids dividing by a tiny number.
        scale = max(natural_scale, matrix_scale * np.linalg.norm(vector))
        residuals.append(error / scale)

    return np.array(residuals, dtype=float)


def solve_fem_eigenproblem(A, G, n_modes):
    """Solve A u = lambda G u for the smallest relaxation rates."""
    A = (0.5 * (A + A.T)).tocsr()
    G = (0.5 * (G + G.T)).tocsr()

    # Shift-invert asks ARPACK for eigenvalues closest to zero. That is the part
    # of the spectrum containing the stationary mode and the slowest relaxation.
    eigensolver_attempts = [
        ("shift-invert sigma=1e-10", {"sigma": 1e-10, "which": "LM"}),
        ("shift-invert sigma=1e-8", {"sigma": 1e-8, "which": "LM"}),
        ("smallest magnitude", {"which": "SM"}),
    ]

    last_error = None
    for method_name, kwargs in eigensolver_attempts:
        try:
            evals, evecs = spla.eigsh(A, k=int(n_modes), M=G, tol=1e-9, maxiter=30000, **kwargs)
        except Exception as exc:
            last_error = exc
            continue

        order = np.argsort(np.real(evals))
        evals = np.real(evals[order])
        evecs = np.real(evecs[:, order])
        residuals = eigenpair_residuals(A, G, evals, evecs)

        has_zero_mode = np.any(np.abs(evals) < FEM_ZERO_TOL)
        has_positive_mode = np.any((evals > FEM_POSITIVE_RATE_TOL) & (residuals < FEM_RESIDUAL_TOL))
        has_negative_rate = np.any((evals < -FEM_NEGATIVE_RATE_TOL) & (residuals < FEM_RESIDUAL_TOL))

        if has_zero_mode and has_positive_mode and not has_negative_rate:
            evals[np.abs(evals) < 1e-12] = 0.0
            return evals, evecs, residuals, method_name

        last_error = RuntimeError(
            f"{method_name} returned an unusable spectrum: "
            f"min(lambda)={np.nanmin(evals):.3e}, max(residual)={np.nanmax(residuals):.3e}"
        )

    raise RuntimeError("Could not compute a reliable FEM spectrum.") from last_error


def first_positive_rate(values, residuals):
    """Pick the first positive eigenvalue that passed the residual check."""
    values = np.asarray(values, dtype=float)
    residuals = np.asarray(residuals, dtype=float)
    positive = values[(values > FEM_POSITIVE_RATE_TOL) & (residuals < FEM_RESIDUAL_TOL)]
    return float(positive[0])


def assemble_fem_matrices(beta_value, fem_space, md, potential_shift):
    """Assemble the weighted stiffness and mass matrices for one beta."""
    from dolfinx import fem
    import ufl

    beta_value = float(beta_value)

    def boltzmann_weight_on_dolfinx_points(x):
        xy = np.column_stack([np.asarray(x[0]), np.asarray(x[1])])
        potential_values = md._md_potential(xy)
        return np.exp(-beta_value * (potential_values - potential_shift))

    fem_weight = fem.Function(fem_space)
    fem_weight.interpolate(boltzmann_weight_on_dolfinx_points)

    Phi = ufl.TrialFunction(fem_space)
    Psi = ufl.TestFunction(fem_space)
    dx = ufl.dx(domain=fem_space.mesh)
    stiffness_form = (1.0 / beta_value * ufl.inner(ufl.grad(Phi), ufl.grad(Psi)) * fem_weight) * dx
    mass_form = (Phi * Psi * fem_weight) * dx

    A_beta = dolfinx_matrix_to_csr(fem.assemble_matrix(fem.form(stiffness_form)))
    G_beta = dolfinx_matrix_to_csr(fem.assemble_matrix(fem.form(mass_form)))
    return A_beta, G_beta


def lemon_slice_dmc_reweighting_weights(samples, md, beta):
    """Return the weights that turn DMC walkers into Boltzmann samples."""
    samples = np.asarray(samples, dtype=float).reshape(-1, 2)
    potential_values = md._md_potential(samples)

    # The constant shift prevents underflow and cancels in normalized averages.
    shifted_values = potential_values - np.nanmin(potential_values)
    return np.exp(-0.5 * float(beta) * shifted_values)


def effective_sample_size(weights):
    """Return the usual importance-sampling effective sample size."""
    weights = np.asarray(weights, dtype=float).reshape(-1)
    return float(np.sum(weights) ** 2 / np.sum(weights * weights))


def sample_lemon_slice_ring_walkers(
    n_walkers,
    seed,
    radius_mean=1.0,
    radius_sigma=0.12,
    radius_min=0.25,
    phi_margin=0.08,
):
    """Start walkers near the low-energy ring and away from the singular angle."""
    rng = np.random.default_rng(int(seed))
    phi = rng.uniform(-np.pi + float(phi_margin), np.pi - float(phi_margin), size=int(n_walkers))
    radius = rng.normal(float(radius_mean), float(radius_sigma), size=int(n_walkers))
    radius = np.clip(radius, float(radius_min), None)
    return np.column_stack([radius * np.cos(phi), radius * np.sin(phi)])


def run_lemon_slice_dmc_sampler(
    beta,
    n_walkers,
    time_step,
    max_time,
    seed,
    init_radius_mean,
    init_radius_sigma,
    init_radius_min,
    init_phi_margin,
):
    """Run DMC and return the sampler, energies, and quantum potential."""
    np.random.seed(int(seed))
    quantum_potential = LemonSliceMDPotential(beta=float(beta))
    init_walkers = sample_lemon_slice_ring_walkers(
        n_walkers=int(n_walkers),
        seed=int(seed),
        radius_mean=float(init_radius_mean),
        radius_sigma=float(init_radius_sigma),
        radius_min=float(init_radius_min),
        phi_margin=float(init_phi_margin),
    )

    dmc = DiffusionMonteCarlo(
        potential_energy=quantum_potential,
        n_walkers=int(n_walkers),
        n_target=int(n_walkers),
        time_step=float(time_step),
        max_time=float(max_time),
        dimension=2,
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
        "quantum_potential": quantum_potential,
    }


def build_constant_polar_gaussian_basis(radii, n_angles, sigma, phi_margin=0.08):
    """Build a PyMolkin constant-plus-Gaussian basis on polar rings."""
    radii = np.asarray(radii, dtype=float).reshape(-1)
    if radii.size == 0 or np.any(radii <= 0.0):
        raise ValueError("radii must contain positive values")

    angles = np.linspace(
        -np.pi + float(phi_margin),
        np.pi - float(phi_margin),
        int(n_angles),
        endpoint=True,
    )
    centers = np.array(
        [(radius * np.cos(angle), radius * np.sin(angle)) for radius in radii for angle in angles],
        dtype=float,
    )
    return PolynomialBasis(d=2, degree=0) + Gaussian(centers=centers, sigma=float(sigma))


def gedmd_generator_model_rates_from_samples(samples, basis, weights, beta, tol=1e-8, batch_size=4096):
    """Fit PyMolkin reversible gEDMD and return relaxation rates for -L."""
    generator_matrix, _ = gedmd(
        basis,
        np.asarray(samples, dtype=float),
        diffusion=2.0 / float(beta),
        reversible=True,
        tol=float(tol),
        weights=np.asarray(weights, dtype=float),
        batch_size=int(batch_size),
    )
    generator_matrix = 0.5 * (generator_matrix + generator_matrix.T.conj())
    generator_evals = eigvalsh(generator_matrix)
    rates = np.sort(-np.real_if_close(generator_evals, tol=1000.0))
    rates[np.abs(rates) < float(tol)] = 0.0
    return rates


def prepare_data(data_dir, refresh=False):
    """Build the FEM reference and repeated DMC runs, then derive the spectrum plot."""
    from sampling import run_convergence

    data_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "source_notebook": "Notebooks/LemonSlice/Eigenvalues&DMC.ipynb",
        "fem_domain": FEM_DOMAIN, "fem_mesh_width": FEM_MESH_WIDTH,
        "fem_n_modes": FEM_N_MODES,
        "fem_tolerances": {"zero": FEM_ZERO_TOL, "positive": FEM_POSITIVE_RATE_TOL,
                           "negative": FEM_NEGATIVE_RATE_TOL, "residual": FEM_RESIDUAL_TOL},
        "numpy_version": np.__version__, "scipy_version": sp.__version__,
        "generator": "-grad(F).grad + (1/beta)*Laplacian",
        "gedmd_whitening": "PyMolkin Gram eigenvalue whitening with threshold tol**2",
        "gedmd_api": "gedmd(reversible=True)",
        "dmc_reweighting": "exp(-beta*(F-min(F))/2)",
        "dmc_config": DMC_CONFIG, "spectrum_beta": SPECTRUM_BETA, "spectrum_tau": SPECTRUM_TAU,
    }
    metadata_array = np.array(json.dumps(metadata))
    fem_file = data_dir / "fem_reference.npz"
    if needs_update(fem_file, "fem", force=refresh):
        from dolfinx import fem

        md = LemonSliceMDPotential(beta=SPECTRUM_BETA)
        grid = np.linspace(FEM_DOMAIN[0], FEM_DOMAIN[1], 220)
        X, Y = np.meshgrid(grid, grid)
        shift = np.min(md._md_potential(np.column_stack((X.ravel(), Y.ravel()))))
        mesh = build_rectangular_mesh(FEM_DOMAIN, FEM_MESH_WIDTH)
        space = fem.functionspace(mesh, ("Lagrange", 1))
        eigenvalues, residuals, methods = [], [], []
        for beta in FEM_BETAS:
            A, G = assemble_fem_matrices(beta, space, md, shift)
            values, _, errors, method = solve_fem_eigenproblem(A, G, FEM_N_MODES)
            eigenvalues.append(values)
            residuals.append(errors)
            methods.append(method)
            print(f"beta={beta:g}: lambda_1={first_positive_rate(values, errors):.8g}")
        relaxation_times = [1 / first_positive_rate(v, e) for v, e in zip(eigenvalues, residuals)]
        np.savez_compressed(fem_file, betas=FEM_BETAS, eigenvalues=np.array(eigenvalues),
                            relaxation_times=relaxation_times, residuals=residuals,
                            eigensolver_methods=np.array(methods), metadata=metadata_array)
        data_saved(fem_file)
    with np.load(fem_file, allow_pickle=False) as saved:
        fem_data = dict(saved)

    convergence_file = data_dir / "dmc_convergence.npz"
    if needs_update(
        convergence_file, "convergence", force=refresh, depends_on=(fem_file,)
    ):
        config = DMC_CONFIG
        basis = build_constant_polar_gaussian_basis(
            config["basis_radii"], config["basis_n_angles"], config["basis_sigma"], config["init_phi_margin"]
        )

        def estimate(beta, tau, seed):
            time_step = config["time_step_by_beta"].get(beta, config["time_step"])
            run = run_lemon_slice_dmc_sampler(
                beta=beta, n_walkers=config["n_walkers"], time_step=time_step, max_time=tau, seed=seed,
                init_radius_mean=config["init_radius_mean"], init_radius_sigma=config["init_radius_sigma"],
                init_radius_min=config["init_radius_min"], init_phi_margin=config["init_phi_margin"],
            )
            samples = np.asarray(run["dmc"].walkers).reshape(-1, 2)
            if samples.size == 0 or not np.all(np.isfinite(samples)):
                raise ValueError("DMC returned empty or non-finite walker samples.")
            weights = lemon_slice_dmc_reweighting_weights(samples, run["quantum_potential"], beta)
            ess_fraction = effective_sample_size(weights) / len(samples)
            if not np.isfinite(ess_fraction) or ess_fraction < config["min_ess_fraction"]:
                raise ValueError(f"ESS below threshold: {ess_fraction}")
            rates = gedmd_generator_model_rates_from_samples(
                samples, basis, weights, beta, tol=config["gedmd_tol"], batch_size=config["gedmd_batch_size"]
            )
            return {"rates": rates, "ess_fraction": ess_fraction,
                    "tail_reference_energy": np.mean(run["energies"][-200:])}

        data = run_convergence(FEM_BETAS, config, estimate)
        np.savez_compressed(convergence_file, **data,
                            fem_relaxation_times=fem_data["relaxation_times"], metadata=metadata_array)
        data_saved(convergence_file)

    spectrum_file = data_dir / "spectrum.npz"
    if needs_update(
        spectrum_file, "spectrum", force=refresh,
        depends_on=(fem_file, convergence_file),
    ):
        with np.load(convergence_file, allow_pickle=False) as saved:
            b = np.flatnonzero(np.isclose(saved["betas"], SPECTRUM_BETA))[0]
            t = np.flatnonzero(np.isclose(saved["tau_values"], SPECTRUM_TAU))[0]
            rate_samples = saved["rate_samples"][b, t, :, :SPECTRUM_MODES]
            rate_samples = rate_samples[np.all(np.isfinite(rate_samples), axis=1)]
        if rate_samples.size == 0:
            raise RuntimeError("No accepted DMC spectra at the selected beta/tau; inspect dmc_convergence.npz.")
        fem_index = np.flatnonzero(np.isclose(fem_data["betas"], SPECTRUM_BETA))[0]
        rate_std = np.std(rate_samples, axis=0, ddof=1) if len(rate_samples) > 1 else np.full(SPECTRUM_MODES, np.nan)
        np.savez_compressed(
            spectrum_file, fem_rates=fem_data["eigenvalues"][fem_index, :SPECTRUM_MODES],
            dmc_rates=np.mean(rate_samples, axis=0), dmc_rate_std=rate_std,
            annotation=np.array(rf"$\beta={SPECTRUM_BETA:g}$, $\tau_{{\mathrm{{DMC}}}}={SPECTRUM_TAU:g}$"),
            n_accepted=np.array(len(rate_samples)), metadata=metadata_array,
        )
        data_saved(spectrum_file)
