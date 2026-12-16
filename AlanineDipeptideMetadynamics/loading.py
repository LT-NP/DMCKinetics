"""Load PLUMED output from the alanine-dipeptide metadynamics run.

The stored ``COLVAR_REWEIGHT`` bias is the *final* accumulated bias evaluated
along the saved trajectory.  It is useful for diagnostics, but it is not the
time-dependent bias and is therefore deliberately not exposed as a ready-made
reweighting factor.  The free-energy estimate is read from the PLUMED
``sum_hills`` output instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


GAS_CONSTANT_KJ_MOL_K = 8.314462618e-3


@dataclass(frozen=True)
class PlumedTable:
    """A numeric PLUMED table together with its ``FIELDS`` and ``SET`` header."""

    fields: tuple[str, ...]
    values: np.ndarray
    settings: dict[str, str]
    path: Path

    def column(self, name: str) -> np.ndarray:
        """Return one named column."""
        try:
            index = self.fields.index(name)
        except ValueError as error:
            raise KeyError(f"{name!r} is not in {self.path.name}: {self.fields}") from error
        return self.values[:, index]


@dataclass(frozen=True)
class PlumedFreeEnergy:
    """A periodic PLUMED free-energy grid indexed as ``(psi, phi)``."""

    phi: np.ndarray
    psi: np.ndarray
    free_energy_kj_mol: np.ndarray
    gradient_kj_mol: np.ndarray | None
    source: Path

    @property
    def shape(self) -> tuple[int, int]:
        return self.free_energy_kj_mol.shape

    @property
    def points(self) -> np.ndarray:
        phi_grid, psi_grid = np.meshgrid(self.phi, self.psi)
        return np.column_stack((phi_grid.ravel(), psi_grid.ravel()))

    def dimensionless(self, temperature_k: float) -> np.ndarray:
        """Return ``beta F`` at the requested temperature."""
        thermal_energy = GAS_CONSTANT_KJ_MOL_K * float(temperature_k)
        if thermal_energy <= 0.0:
            raise ValueError("temperature_k must be positive")
        return self.free_energy_kj_mol / thermal_energy


@dataclass(frozen=True)
class MetadynamicsColvar:
    """Saved collective variables and final-bias diagnostic along the trajectory."""

    frame: np.ndarray
    time_ps: np.ndarray
    phi: np.ndarray
    psi: np.ndarray
    final_bias_kj_mol: np.ndarray


@dataclass(frozen=True)
class MetadynamicsHills:
    """Gaussian hills deposited by the well-tempered metadynamics run."""

    time_ps: np.ndarray
    phi: np.ndarray
    psi: np.ndarray
    sigma_phi: np.ndarray
    sigma_psi: np.ndarray
    height_kj_mol: np.ndarray
    bias_factor: np.ndarray


@dataclass(frozen=True)
class MetadynamicsRun:
    """All lightweight tabular products of the metadynamics calculation."""

    directory: Path
    temperature_k: float
    frame_spacing_ps: float
    colvar: MetadynamicsColvar
    hills: MetadynamicsHills
    free_energy: PlumedFreeEnergy
    free_energy_snapshots: tuple[PlumedFreeEnergy, ...]
    snapshot_times_ps: np.ndarray

    @property
    def thermal_energy_kj_mol(self) -> float:
        return GAS_CONSTANT_KJ_MOL_K * self.temperature_k


def load_plumed_table(path: str | Path) -> PlumedTable:
    """Read a PLUMED text file without hard-coding its numeric column order."""
    source = Path(path)
    fields: tuple[str, ...] | None = None
    settings: dict[str, str] = {}
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped.startswith("#! FIELDS") and fields is None:
                fields = tuple(stripped.split()[2:])
            elif stripped.startswith("#! SET"):
                parts = stripped.split(maxsplit=3)
                if len(parts) == 4:
                    settings[parts[2]] = parts[3]

    values = np.loadtxt(source, comments="#", dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if fields is None:
        raise ValueError(f"No '#! FIELDS' header found in {source}.")
    if values.shape[1] != len(fields):
        raise ValueError(
            f"{source} declares {len(fields)} fields but has {values.shape[1]} columns."
        )
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite values found in {source}.")
    return PlumedTable(fields=fields, values=values, settings=settings, path=source)


def _grid_from_columns(
    phi_values: np.ndarray,
    psi_values: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phi = np.unique(phi_values)
    psi = np.unique(psi_values)
    grid = np.full((len(psi), len(phi), *values.shape[1:]), np.nan, dtype=float)
    phi_index = np.searchsorted(phi, phi_values)
    psi_index = np.searchsorted(psi, psi_values)
    grid[psi_index, phi_index] = values
    if not np.isfinite(grid).all():
        raise ValueError("PLUMED data do not form a complete rectangular grid.")
    return phi, psi, grid


def load_plumed_fes(path: str | Path) -> PlumedFreeEnergy:
    """Load and shift a two-dimensional PLUMED ``sum_hills`` FES."""
    table = load_plumed_table(path)
    phi_values = table.column("D1")
    psi_values = table.column("D2")
    free_values = table.column("file.free")
    phi, psi, free_energy = _grid_from_columns(
        phi_values,
        psi_values,
        free_values[:, None],
    )
    free_energy = free_energy[..., 0]
    free_energy -= np.min(free_energy)

    gradient = None
    if "der_D1" in table.fields and "der_D2" in table.fields:
        derivative_values = np.column_stack(
            (table.column("der_D1"), table.column("der_D2"))
        )
        _, _, gradient = _grid_from_columns(phi_values, psi_values, derivative_values)

    return PlumedFreeEnergy(
        phi=phi,
        psi=psi,
        free_energy_kj_mol=free_energy,
        gradient_kj_mol=gradient,
        source=table.path,
    )


def _numbered_fes_files(directory: Path) -> list[Path]:
    numbered: list[tuple[int, Path]] = []
    pattern = re.compile(r"fes_(\d+)\.dat$")
    for path in directory.glob("fes_*.dat"):
        match = pattern.match(path.name)
        if match:
            numbered.append((int(match.group(1)), path))
    return [path for _, path in sorted(numbered)]


def _deduplicate_surfaces(
    surfaces: list[PlumedFreeEnergy],
) -> list[PlumedFreeEnergy]:
    unique: list[PlumedFreeEnergy] = []
    for surface in surfaces:
        if unique and np.array_equal(
            surface.free_energy_kj_mol,
            unique[-1].free_energy_kj_mol,
        ):
            continue
        unique.append(surface)
    return unique


def load_metadynamics_run(
    directory: str | Path,
    *,
    temperature_k: float = 300.0,
    frame_spacing_ps: float = 0.2,
) -> MetadynamicsRun:
    """Load the CV, hills, final FES, and convergence snapshots.

    ``COLVAR_REWEIGHT`` was produced by ``plumed driver`` and its first column
    counts output frames rather than physical picoseconds.  Physical time is
    reconstructed from the 0.2 ps trajectory output spacing in the supplied
    GROMACS input.
    """
    folder = Path(directory)
    colvar_table = load_plumed_table(folder / "COLVAR_REWEIGHT")
    hills_table = load_plumed_table(folder / "HILLS")

    n_colvar = len(colvar_table.values)
    colvar = MetadynamicsColvar(
        frame=colvar_table.column("time"),
        time_ps=np.arange(n_colvar, dtype=float) * float(frame_spacing_ps),
        phi=colvar_table.column("D1"),
        psi=colvar_table.column("D2"),
        final_bias_kj_mol=colvar_table.column("meta.bias"),
    )
    hills = MetadynamicsHills(
        time_ps=hills_table.column("time"),
        phi=hills_table.column("D1"),
        psi=hills_table.column("D2"),
        sigma_phi=hills_table.column("sigma_D1"),
        sigma_psi=hills_table.column("sigma_D2"),
        height_kj_mol=hills_table.column("height"),
        bias_factor=hills_table.column("biasf"),
    )

    free_energy = load_plumed_fes(folder / "fes.dat")
    snapshots = _deduplicate_surfaces(
        [load_plumed_fes(path) for path in _numbered_fes_files(folder)]
    )
    if snapshots:
        end_time = float(hills.time_ps[-1])
        snapshot_times = np.linspace(
            end_time / len(snapshots),
            end_time,
            len(snapshots),
        )
    else:
        snapshot_times = np.empty(0, dtype=float)

    return MetadynamicsRun(
        directory=folder,
        temperature_k=float(temperature_k),
        frame_spacing_ps=float(frame_spacing_ps),
        colvar=colvar,
        hills=hills,
        free_energy=free_energy,
        free_energy_snapshots=tuple(snapshots),
        snapshot_times_ps=snapshot_times,
    )
