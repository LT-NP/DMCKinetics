# DMCKinetics

FEM reference spectra, diffusion Monte Carlo sampling, and reweighted gEDMD
relaxation estimates for double-well, uncoupled LemonSlice, and coupled
LemonSlice potentials, alanine dipeptide, and deca-alanine.
The scripts save numerical results and generate PDF figures.

## Python environment

From this directory:

```bash
uv sync --locked
uv run --locked python ModelSystems/plot_figures.py
```

The first command creates `.venv` from `uv.lock`. Python is pinned in
`.python-version`. Shared scientific code is included in `src/` and imported
directly by the scripts; no package installation or `PYTHONPATH` setting is needed.

The uv environment supports plotting saved results, generating analytic
potentials, and DMC/gEDMD calculations. Full FEM reference generation also
needs the native environment described below. FEM imports are local to the
FEM functions, so the DMC/gEDMD helpers in each `compute_data.py` can also be
imported in the uv environment. Scikit-learn is required by PyMolkin's
model-validation module.

Alanine Dipeptide uses an NVIDIA GPU (Linux) in the same `.venv`:

```bash
uv sync --locked --extra alanine
uv run --locked --extra alanine python AlanineDipeptide/plot_figures.py
```

`--extra alanine` installs CUDA 12.8 PyTorch, JAX with CUDA 12 support, and
mdtraj for MD preprocessing, energy-model training, and the notebook steps.
The NVIDIA driver must already be available. Coupled LemonSlice uses CPU
PyTorch through `--extra coupled`; the two extras conflict, so syncing one
replaces the other's PyTorch build. Existing cached figures can be plotted
without repeating these calculations.

In these commands, `--extra NAME` selects an optional dependency set declared
in `pyproject.toml`. `--locked` requires the existing lockfile to be current;
it fails rather than silently changing it. These are options to `uv run`,
so they appear before the command (`python`) that uv launches.

## Figures and numerical inputs

```text
ModelSystems/
  plot_figures.py          # Run both systems and assemble the combined figure
  plot_potentials.py       # Combined potential figure only
  figures.py              # Shared plotting
  sampling.py              # Repeated DMC runs and recorded failures
  DoubleWell/
    compute_data.py
    potential.py
    potential_plots.py
    plot_figures.py
    data/
    figures/
  LemonSlice/              # Same structure as DoubleWell
CoupledLemonSlice/         # Angular force matching, variable-diffusion DMC, and FEM
AlanineDipeptide/          # 500 ns MD: constraint-aware force matching, long plain DMC, FEM
AlanineDipeptideMetadynamics/  # 20 ns MetaD: Fourier free energy, long plain DMC, FEM
DecaAlanine/               # Fine-tuned free energy, exact-trial sampling, gEDMD, and PCCA+
Extras/                    # Historical and exploratory alanine pipelines (see Extras/README.md)
src/
  dmc.py
  torch_dmc.py
  periodic_fem.py          # Periodic P1 FEM reference spectra (alanine)
  periodic_gedmd.py        # Periodic reversible gEDMD and Fourier basis (alanine)
  plain_dmc/               # GPU plain branching DMC with pooled gEDMD (alanine)
  py_molkin/
```

Each system exports PDF versions of `eigenvalues_timescales` and
`dmc_convergence` into its own `figures/`. The potentials are shown only in the
combined potential figure, a PDF in `ModelSystems/figures/`. Individual systems can be run separately:

```bash
uv run --locked python ModelSystems/DoubleWell/plot_figures.py
uv run --locked python ModelSystems/LemonSlice/plot_figures.py
```

Coupled LemonSlice has a separate entry point for its three figures:

```bash
uv run --locked python CoupledLemonSlice/plot_figures.py
```

Saved arrays need only the base environment. Recomputing the neural models and
DMC results also needs `uv sync --locked --extra coupled`; the 2D FEM reference
uses the native FEM environment. Coupled LemonSlice runs report cached and
recomputed data like ModelSystems and accept `--refresh` with their own stages. See
[CoupledLemonSlice/README.md](CoupledLemonSlice/README.md) for the
figures, parameters, refresh stages, and recomputation commands.

Alanine Dipeptide uses the same environment with its GPU `alanine` extra:

```bash
uv run --locked --extra alanine python AlanineDipeptide/plot_figures.py
```

See [AlanineDipeptide/README.md](AlanineDipeptide/README.md) for the figures,
the pipeline from the MD data, recomputation commands, and data provenance.
The metadynamics version is in
[AlanineDipeptideMetadynamics/README.md](AlanineDipeptideMetadynamics/README.md).
Each folder has a `long_dmc.py` for its long plain-DMC run (GPU, hours).

Paper figures for alanine dipeptide and the scripts that write them:

| Figure | File | Script |
| --- | --- | --- |
| MD free energy and diffusion (Fig. 9) | `AlanineDipeptide/figures/free_energy_diffusion_v4.pdf` | `AlanineDipeptide/plot_figures.py` |
| MD quantum potentials | `AlanineDipeptide/figures/QuantumPotentials.pdf` | `AlanineDipeptide/plot_figures.py` |
| MD relaxation spectrum (Fig. 11) | `AlanineDipeptide/figures/eigenvalues_timescales_combined.pdf` | `AlanineDipeptide/plot_figures.py` after `long_dmc.py` |
| MetaD free energy and diffusion (Fig. 12) | `AlanineDipeptideMetadynamics/figures/free_energy_diffusion_reweighted_final_v4.pdf` | `AlanineDipeptideMetadynamics/plot_figures.py` |
| MetaD relaxation spectrum (Fig. 13) | `AlanineDipeptideMetadynamics/figures/eigenvalues_timescales.pdf` | `AlanineDipeptideMetadynamics/plot_figures.py` after `long_dmc.py` |

The selected deca-alanine experiment uses the `alanine` extra. Plot the
seven-mode spectrum and timescales from the saved `ftA4` results:

```bash
uv run --locked --extra alanine python DecaAlanine/plot_spectrum.py
```

See [DecaAlanine/README.md](DecaAlanine/README.md) for the four-start experiment,
the spectrum with PCCA+ structures, and the inputs used for recomputation.
The original short-run figure and its longer rerun are in [Extras](Extras/README.md).

DoubleWell convergence supports two initial populations. Both are uniform
within the stated interval; `localized` concentrates walkers near the left
minimum. `uniform` covers both wells and is the default. Switch with:

```bash
uv run --locked python ModelSystems/DoubleWell/plot_figures.py --convergence-init localized
uv run --locked python ModelSystems/DoubleWell/plot_figures.py --convergence-init uniform
```

The same option is accepted by `ModelSystems/plot_figures.py` and applies only
to DoubleWell convergence. The spectrum uses the separate `SPECTRUM_CONFIG`
settings in `DoubleWell/compute_data.py`.

| Initialization | Initial interval | Convergence snapshot | PDF under DoubleWell/figures/ |
| --- | --- | --- | --- |
| localized | [-1.01, -0.99] | data/dmc_convergence.npz | dmc_convergence.pdf |
| uniform | [-2.2, 2.2] | data/dmc_convergence_uniform.npz | dmc_convergence.pdf |

The convergence plot displays DMC times up to `DMC_TIME_MAX = 2.0` by default.
Change that constant and the font sizes in `CONVERGENCE_PLOT` near the top of
`DoubleWell/plot_figures.py`. These settings only affect the figure; the full
cached simulation results are retained.

A localized population initially samples motion within one well. The harmonic
relaxation time near a minimum is `1/(8K) = 0.05` for `K = 2.5`, consistent with
the short-time estimates near 0.05. Learning the slow interwell mode requires
coverage of both wells. The wider initial population provides that coverage
from the outset, while its density still needs to relax toward the DMC target.

Each initialization has its own snapshot. A missing convergence snapshot
requires 700 DMC runs at the default settings. The FEM reference and spectrum
are reused when available. Both initializations write
`DoubleWell/figures/dmc_convergence.pdf`, replacing that PDF with the selected
mode while preserving both numerical snapshots. Seeds, walker counts, basis,
reweighting, and tolerances are identical between the two sweeps.
`CONVERGENCE_INIT_DOMAINS` near the top of `DoubleWell/compute_data.py` defines
the intervals. `--refresh-data` rebuilds FEM, spectrum, and the selected
convergence snapshot, while retaining the other initialization's snapshot.

Each system's `data/` contains `potentials.npz`, `fem_reference.npz`,
`spectrum.npz`, and `dmc_convergence.npz`. These contain numerical arrays and
metadata, including settings, seeds, and failure records where relevant.
Ordinary runs reuse them. Parameter changes do not invalidate cached files
automatically. Missing numerical inputs are computed automatically. Rebuilding
FEM references requires the native environment. DoubleWell can regenerate its
DMC/gEDMD snapshots with uv when the FEM reference is already present.

Each run starts by saying what it recomputes and how to refresh data, and ends with one summary listing every data file once, as cached or
recomputed (with the reason and duration), and every figure written. Each
recomputed file also gets a `Computed` line when it finishes. In a terminal, a
status line that is overwritten in place shows the current step. A cached file older than
one of its inputs (for example, `spectrum.npz` older than `fem_reference.npz`)
is kept, with a warning on its summary line. To recompute
selected files, pass `--refresh` with comma-separated stages: `potentials`,
`fem`, `spectrum`, `convergence`, or `all` (`--refresh-data` is the same as
`--refresh all`). For example, to rebuild the DoubleWell spectrum with uv while
reusing its FEM reference:

```bash
uv run --locked python ModelSystems/DoubleWell/plot_figures.py --refresh spectrum
```

To regenerate only the potential grids and combined potential figure with uv:

```bash
uv run --locked python ModelSystems/plot_potentials.py --refresh-data
```

Scripts resolve their input and output paths relative to their own files.
The commands above assume the current directory is the project root so uv
can select this project's environment.

## Full FEM and DMC regeneration

DOLFINx, Gmsh, and MPI need native libraries in addition to Python packages.
`environment-fem.yml` specifies the packages for the FEM environment.
Create it inside this project, then compute the data and figures:

```bash
micromamba create --prefix "$PWD/.fem-env" --file environment-fem.yml --yes
micromamba run --prefix "$PWD/.fem-env" python ModelSystems/plot_figures.py --refresh-data
```

Keep `.fem-env` separate from `.venv`; do not run `uv sync` inside `.fem-env`.
The FEM recipe pins the direct dependencies, but does not lock every native
dependency or build. `uv.lock` covers the uv environment only.

The initial setup creates `.venv`; `.fem-env` is created by the command above.
Full data generation runs 700 DoubleWell and 500 LemonSlice DMC repetitions
at the supplied defaults and can take substantial time. Back up `data/` before
using `--refresh-data`, which replaces the numerical snapshots.

## Numerical conventions and parameters

Parameters and seeds are near the tops of each system's `compute_data.py` and
`potential_plots.py`. Analytic formulas and derivatives are in `potential.py`.
Plot styling is in `ModelSystems/figures.py` and each `potential_plots.py`.

The generator is `L = -grad(V).grad + (1/beta) Laplacian`. DMC uses
`hbar = sqrt(2/beta)` and weights proportional to `exp(-beta V/2)` to convert
ground-state-amplitude walkers to Boltzmann averages. Reversible gEDMD uses
diffusion `2/beta`. Failed repetitions and those with ESS below 5% are excluded
and recorded. Error bars show sample standard deviations, not standard errors.
Unavailable error bars or standard deviations above 500% of the mean are
marked with a cross; the numerical snapshots retain the unfiltered results.

DoubleWell assembles the weighted feature and stiffness matrices, applies
feature SVD with relative singular-value cutoff `1e-9`, and projects the
stiffness matrix into the whitened basis. Spectra with substantially negative
rates are rejected. LemonSlice uses Gram-matrix whitening with relative
eigenvalue cutoff `tol**2`, where `tol=1e-8`.

Feature SVD and Gram-matrix whitening can behave differently near numerical
rank deficiency. The Gram matrix squares the condition number of the feature
matrix, so its smallest eigenvalues are more sensitive to roundoff.

To regenerate DoubleWell DMC inputs while reusing the supplied FEM reference:

```bash
uv run --locked python - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path("ModelSystems").resolve()))
from DoubleWell.compute_data import prepare_data
prepare_data(Path("ModelSystems/DoubleWell/data"), refresh=False)
PY
```

This creates missing `spectrum.npz` and `dmc_convergence.npz` files. To explicitly
rebuild those files while keeping `fem_reference.npz`, use
`--refresh spectrum,convergence` on the plotting script. `--refresh-data`
rebuilds FEM too and requires the native environment described above.
Pinned dependencies and seeds do not guarantee bitwise agreement across
different hardware or linear-algebra libraries.

See `src/README.md` for the shared scientific modules and library credits.

Generated data and figures are present locally but excluded from Git, along
with both environment directories. Back up the numerical snapshots separately
with the paper assets. Keep the whole folder together when relocating it;
recreate the environments at the new location rather than moving `.venv`.
