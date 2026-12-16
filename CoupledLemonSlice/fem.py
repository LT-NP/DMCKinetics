"""Compute the two-dimensional FEM relaxation spectrum."""

from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np
import scipy as sp
import scipy.sparse.linalg as spla


@dataclass(frozen=True)
class FEMReference:
    """Everything needed to inspect or plot one FEM reference calculation."""

    stiffness_matrix: sp.sparse.csr_matrix
    mass_matrix: sp.sparse.csr_matrix
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    dof_coordinates: np.ndarray
    potential_at_dofs: np.ndarray
    weight_at_dofs: np.ndarray
    potential_shift: float
    domain: Tuple[float, float, float, float]
    beta: float
    epsilon: float
    potential: Any


def dolfinx_matrix_to_csr(matrix):
    """Return an assembled DolfinX matrix in SciPy's sparse CSR format."""
    if hasattr(matrix, "assemble"):
        matrix.assemble()
    if hasattr(matrix, "scatter_reverse"):
        matrix.scatter_reverse()
    if hasattr(matrix, "to_scipy"):
        return matrix.to_scipy().tocsr()

    data = np.asarray(matrix.data)
    indices = np.asarray(matrix.indices, dtype=np.int32)
    indptr = np.asarray(matrix.indptr, dtype=np.int32)

    if hasattr(matrix, "getSize"):
        shape = matrix.getSize()
    else:
        n_rows = indptr.size - 1
        n_cols = int(indices.max()) + 1 if indices.size else n_rows
        shape = (n_rows, max(n_rows, n_cols))
    return sp.sparse.csr_matrix((data, indices, indptr), shape=shape)


def solve_generalized_eigenproblem(
    stiffness_matrix,
    mass_matrix,
    *,
    n_modes,
    dense_threshold=2500,
):
    """Find the requested slow relaxation modes."""
    n_dofs = stiffness_matrix.shape[0]
    n_modes = min(int(n_modes), n_dofs - 2)
    try:
        eigenvalues, eigenvectors = spla.eigsh(
            stiffness_matrix,
            k=n_modes,
            M=mass_matrix,
            which="SM",
            tol=1e-9,
            maxiter=20_000,
        )
    except Exception as exc:
        if n_dofs > int(dense_threshold):
            raise RuntimeError(
                f"Sparse generalized eigensolve failed for {n_dofs} dofs; "
                "use a coarser FEM mesh or request fewer modes."
            ) from exc
        print(
            f"Sparse eigensolve failed ({exc}); "
            f"falling back to a dense solve for {n_dofs} dofs."
        )
        eigenvalues, eigenvectors = sp.linalg.eigh(
            stiffness_matrix.toarray(),
            mass_matrix.toarray(),
            subset_by_index=[0, n_modes - 1],
        )

    order = np.argsort(np.real(eigenvalues))
    return np.real(eigenvalues[order]), np.real(eigenvectors[:, order])


def _potential_shift(potential, domain, grid_size):
    """Estimate a convenient energy offset on a regular plotting grid."""
    x_values = np.linspace(
        float(domain[0]), float(domain[1]), int(grid_size)
    )
    y_values = np.linspace(
        float(domain[2]), float(domain[3]), int(grid_size)
    )
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    values = potential.potential(x_grid, y_grid, coordinates="cartesian")
    return float(np.nanmin(values))


def _rectangular_mesh(domain, mesh_width):
    """Create the finite rectangular mesh used for the full 2D reference."""
    import gmsh
    from dolfinx import io
    from mpi4py import MPI

    x_min, x_max, y_min, y_max = map(float, domain)
    geometric_dimension = 2
    domain_marker = 1
    boundary_marker = 30

    gmsh.initialize()
    try:
        gmsh.model.add("coupled_lemon_slice_2d_domain")
        rectangle = gmsh.model.occ.addRectangle(
            x_min, y_min, 0.0, x_max - x_min, y_max - y_min
        )
        gmsh.model.occ.synchronize()

        gmsh.model.addPhysicalGroup(
            geometric_dimension, [rectangle], domain_marker
        )
        gmsh.model.setPhysicalName(
            geometric_dimension, domain_marker, "domain"
        )

        boundaries = gmsh.model.getBoundary(
            [(geometric_dimension, rectangle)], oriented=False
        )
        boundary_entities = [entity for _, entity in boundaries]
        gmsh.model.addPhysicalGroup(
            geometric_dimension - 1, boundary_entities, boundary_marker
        )
        gmsh.model.setPhysicalName(
            geometric_dimension - 1, boundary_marker, "boundary"
        )

        gmsh.option.setNumber("Mesh.MeshSizeMax", float(mesh_width))
        gmsh.model.mesh.generate(geometric_dimension)
        mesh_data = io.gmsh.model_to_mesh(
            gmsh.model,
            MPI.COMM_WORLD,
            0,
            geometric_dimension,
        )
        return mesh_data.mesh
    finally:
        gmsh.finalize()


def compute_fem_reference(
    potential,
    *,
    beta,
    epsilon,
    domain=(-2.5, 2.5, -2.5, 2.5),
    mesh_width=0.05,
    n_modes=8,
    shift_grid_size=220,
):
    """Build and solve the full two-dimensional relaxation problem."""
    from dolfinx import fem
    import ufl

    beta = float(beta)
    epsilon = float(epsilon)
    domain = tuple(map(float, domain))
    potential_shift = _potential_shift(potential, domain, shift_grid_size)
    mesh = _rectangular_mesh(domain, mesh_width)

    function_space = fem.functionspace(mesh, ("Lagrange", 1))
    measure = ufl.Measure("dx", domain=mesh)

    weight = fem.Function(function_space)

    def shifted_boltzmann_weight(points):
        """Evaluate the numerically scaled Boltzmann weight for DolfinX."""
        values = potential.potential(
            points[0], points[1], coordinates="cartesian"
        )
        return np.exp(-beta * (values - potential_shift))

    weight.interpolate(shifted_boltzmann_weight)

    trial = ufl.TrialFunction(function_space)
    test = ufl.TestFunction(function_space)
    stiffness_form = (
        beta**-1 * ufl.inner(ufl.grad(test), ufl.grad(trial)) * weight
    ) * measure
    mass_form = (test * trial * weight) * measure

    stiffness_matrix = dolfinx_matrix_to_csr(
        fem.assemble_matrix(fem.form(stiffness_form))
    )
    mass_matrix = dolfinx_matrix_to_csr(
        fem.assemble_matrix(fem.form(mass_form))
    )
    eigenvalues, eigenvectors = solve_generalized_eigenproblem(
        stiffness_matrix,
        mass_matrix,
        n_modes=n_modes,
    )

    dof_coordinates = function_space.tabulate_dof_coordinates()[:, :2]
    potential_at_dofs = potential.potential(
        dof_coordinates[:, 0],
        dof_coordinates[:, 1],
        coordinates="cartesian",
    )
    weight_at_dofs = np.exp(
        -beta * (potential_at_dofs - potential_shift)
    )
    return FEMReference(
        stiffness_matrix=stiffness_matrix,
        mass_matrix=mass_matrix,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        dof_coordinates=dof_coordinates,
        potential_at_dofs=potential_at_dofs,
        weight_at_dofs=weight_at_dofs,
        potential_shift=potential_shift,
        domain=domain,
        beta=beta,
        epsilon=epsilon,
        potential=potential,
    )
