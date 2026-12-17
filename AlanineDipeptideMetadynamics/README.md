# Alanine dipeptide metadynamics

Analysis of the 20 ns, 300 K well-tempered metadynamics run (bias factor 10)
from KVN's `Ala2_MetaD` dataset and `AlanineDipeptideMetadynamics.ipynb`.
All required inputs are copied into this folder. Running these scripts never
reads or writes the original KVN folder and does not import the KVN package.
Nothing here imports from `../Extras`.

The free energy is the PLUMED well-tempered FES, represented by a periodic
Fourier series (order 10); the diffusion tensor is the Fourier-fitted mass
metric from the MetaD frames. The spectrum is computed by long plain branching
DMC with pooled reversible gEDMD and checked against FEM.

```bash
.venv/bin/python AlanineDipeptideMetadynamics/plot_figures.py   # figures from saved results
.venv/bin/python AlanineDipeptideMetadynamics/long_dmc.py       # long plain DMC, ~4.7 h on an RTX A3000
```

`plot_figures.py` reads `data/results.npz` (built by `compute_data.py`, see
below) and the long run in `data/long_dmc/`, and writes to `figures/`:

- `free_energy_diffusion_reweighted_final_v4.pdf`: the MetaD frames' histogram
  reweighted with the final bias, next to the Fourier free energy, and the
  fitted tensor (`plot_reweighted_free_energy.py`), in the style of the MD
  `free_energy_diffusion_v4.pdf`;
- `eigenvalues_timescales.pdf`: the long-DMC spectrum for the fitted and the
  constant tensor, written once `long_dmc.py` has run.

The spectrum figures use Double Well's single-panel style: eigenvalues on the
left axis, timescales on the right, separate legends, stationary mode omitted.
`FIGURES`, `SPECTRUM_LEGEND`, `SPECTRUM_SERIES` and `SPECTRUM_ANNOTATION_SIZE`
at the top of `plot_figures.py` control their appearance.

Shared code comes from `../src`: `periodic_fem.py` (P1 FEM on the torus),
`periodic_gedmd.py` (reversible gEDMD and the Fourier basis) and `plain_dmc/`
(the GPU DMC run). The RFF basis studies behind the earlier short-DMC spectrum
are in `../Extras/AlanineDipeptideMetadynamicsBasisStudy`.

## Long plain-DMC run

`long_dmc.py` runs plain branching DMC (no trial wavefunction, no importance
sampling) with the production move and timestep, from walkers spread uniformly
on the torus, and pools snapshots after the burn-in into reversible gEDMD with
the complete Fourier basis of order 10 and half-Boltzmann weights. Reported run
(2026-11-13): 4 x 1,000,000 walkers to t = 40, burn-in 20, four pooling
windows, seed 20261115; 284 min on the RTX A3000 at about 7e8 walker-steps/s
(thermally throttled). An existing `data/long_dmc/results.npz` is never
overwritten without `--overwrite`.

"Basis limit" is the same order-10 Fourier gEDMD evaluated with the exact
Boltzmann density on a grid; it separates the basis error from the sampling error.

| Mode | FEM | Basis limit | Plain DMC, pooled | DMC vs basis limit | DMC vs FEM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.1558 | 0.1566 | 0.1526 | -2.5% | -2.0% |
| 2 | 2.5561 | 2.5365 | 2.5372 | +0.03% | -0.7% |
| 3 | 3.6054 | 3.5377 | 3.4793 | -1.65% | -3.5% |

- Mode 2 matches the basis limit; its difference from FEM is the basis error.
- Mode 1 carries the sampling error: single windows and populations give 0.12-0.20.
- Mode 3 is 1.65% below the basis limit, about two standard errors of the
  per-window spread; noise and a small timestep bias are not yet distinguished.
- Constant tensor: -2.6 / +0.02 / -1.7% against its basis limit.
- The Boltzmann phi>0 fraction relaxes from about 0.08 to its target by t of
  about 10; its pooled mean is 0.0273 against 0.0260 (populations 0.022-0.034).
- Growth energy 0.004 to 0.013 per population (exact 0).

Timescale ratios (`t_j = 1/lambda_j`, so they have no time unit):

| Diffusion | t2/t1 FEM | t2/t1 DMC | t3/t1 FEM | t3/t1 DMC |
| --- | ---: | ---: | ---: | ---: |
| fitted tensor a(z) | 0.061 | 0.060 +- 0.004 | 0.043 | 0.044 +- 0.002 |
| constant tensor a0 | 0.039 | 0.038 +- 0.002 | 0.023 | 0.023 +- 0.001 |
| EDMD of the long MD (Nateghi et al., Zenodo 15209618) | | 0.0603 | | 0.0403 |

The +- is the standard error over the four populations. With the fitted
tensor, the MetaD model reproduces the ratios of the long equilibrium MD.
The fitted tensor is about twice its average along phi on the phi = 0 barrier,
which speeds up the slowest transition by about 1.5x; the constant tensor
averages this out.

## Reweighted free energy (`plot_reweighted_free_energy.py`)

The MetaD frames are nearly uniform because of the bias. Weighting each frame
by the bias undoes it: `final` uses the final bias at the frame
(`COLVAR_REWEIGHT`), `td` the Tiwary-Parrinello weights
`exp[beta (V(s_i, t_i) - c(t_i))]` with the bias rebuilt from `HILLS`. The
script checks that the summed hills reproduce PLUMED's final bias (0.04 kJ/mol
RMS). Both histograms agree with the Fourier free energy (0.17 and 0.24 kT RMS
below 12 kT). The figure uses the colour scale of the MD figure (kT, 0-14).

## Recompute in the same environment

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python AlanineDipeptideMetadynamics/plot_figures.py --refresh-data
```

This rebuilds `data/results.npz` from `data/raw/`. It uses the project's
installed NumPy, SciPy, PyTorch, JAX, and MDTraj; these are already included
in the project's `alanine` extra. On a fresh installation, install that extra
using `uv sync --locked --extra alanine`. The small dihedral projection defaults
to CPU JAX, so analysis does not require a GPU. Set `JAX_PLATFORMS=cuda` before
running to explicitly request CUDA instead. The FEM reference uses SciPy,
so a separate DolfinX environment is unnecessary. With the installed CUDA JAX
plugin, a CPU-only session may print a CUDA discovery error before successfully
using the CPU backend.

Numerical settings are near the top of `compute_data.py` and in `config.py`.
After changing numerical settings, pass `--refresh-data`; saved results are
otherwise reused. The complete configuration is recorded in `results.npz`.
The command below computes without plotting:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python AlanineDipeptideMetadynamics/compute_data.py --refresh-data
```

The pipeline follows the source notebook:

1. Load PLUMED `fes.dat`, ten distinct intermediate surfaces, `HILLS`, and
   `COLVAR_REWEIGHT`. Frame spacing is 0.2 ps; snapshots are spaced by 2 ns.
2. Fit dimensionless free energy `A = F/(RT)` with Fourier order 10, ridge
   `1e-6`, and gradient weight 0.05, including PLUMED's derivative columns.
3. Project every tenth XTC frame onto the two backbone angles and compute
   `J M^-1 J^T`. Bin on a 50 by 50 grid (minimum two samples per bin), then
   fit the tensor with Fourier order 6 and ridge `1e-5`.
4. Evaluate `Vq = grad(A)^T a grad(A)/4 - div(a grad(A))/2`. Only the quantum
   potential figure compares identity diffusion to `a / mean_scale`.
5. Run matched variable-diffusion DMC using raw `a`, 5,000 walkers and 4,000
   steps, with timestep `5e-4 / mean_scale`, periodic wrapping and seed 20260803.
6. The original baseline weights DMC walkers by `exp(-A/2)` for reversible
   gEDMD with 96 periodic RFFs plus a constant (the spectrum figures use the
   long DMC run instead, see above). Compare raw fitted diffusion and the full MetaD sample-mean tensor `a_0`
   using the same walkers, weights, and basis. Each has its own periodic P1
   FEM reference on 48 and 72 meshes per direction. Save mesh refinement,
   eigenpair residuals, constant-mode defects, and effective sample sizes.

The source notebook's gEDMD configuration was inconsistent with its function
signature. Here the function's actual defaults are explicit: mass tolerance
`1e-9`, ridge `1e-10`. This is a reproducible rerun of the numerical pipeline;
notebook output images are not used as numerical inputs.

Raw biased occupancy is a sampling diagnostic, not the equilibrium free
energy. The saved final `meta.bias` is not a time-dependent reweighting factor.
Spectra use model-time units and are not calibrated to picoseconds.
Conditional diffusion binning follows the notebook's assumption that a bias
depending only on the coarse angles cancels at fixed angles; finite sampling
and nonequilibrium effects remain possible.

## Files and portability

- `loading.py`, `energy.py`, `projection.py`: PLUMED input, Fourier FES and
  analytic derivatives, atomistic projection.
- `estimates.py`, `diffusion*.py`, `constant.py`: binning and tensor models.
- `quantum.py`, `fields.py`, `dmc.py`: numerical methods (FEM and gEDMD are in `../src`).
- `dmc_fields.py`, `long_dmc.py`: the long plain-DMC run.
- `plot_reweighted_free_energy.py`, `plot_distributions.py`, `plot_free_energy_diffusion.py`: extra figures.
- `config.py`, `compute_data.py`, `plot_figures.py`: experiment parameters,
  numerical snapshots, and figure styling.
- `check_results.py`: numerical consistency checks and analytic regression checks.
- `provenance.json`: original source locations and SHA-256 hashes of copied
  modules and inputs. These paths are documentation only.

The methods are adapted from KVN's alanine-dipeptide metadynamics modules.
Shared DMC and PyMolkin are resolved relative to `../src/`; see its README
for credits. Keep this folder together with the rest of the repository when moving the project.
Keep `data/` as well: it contains the local raw inputs and computed results.
Data, figures, and caches are excluded from Git.

## Validation of the migrated run

The figures and constant-control numbers in this paragraph describe the initial
96-feature/isotropic baseline, retained in the legacy snapshot described below.

The complete pipeline was run in the repository's existing `.venv`, and all eight
PDF figures were generated. Run the checks with:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python AlanineDipeptideMetadynamics/check_results.py
```

Analytic Fourier value/gradient/Hessian and periodicity checks pass, as do
trajectory alignment, fitted tensor positivity, periodic walker bounds,
FEM eigenpair residuals, and the FEM constant mode. The largest FEM rate
change from mesh 48 to 72 is 2.54% for the fitted tensor and 1.16% for constant
diffusion. The DMC importance-weight ESS is about 2,962 of 5,000 walkers.
These consistency checks do not establish convergence of DMC/gEDMD: with the
source defaults, the slowest gEDMD timescale is about 75% below its fitted-tensor
FEM reference (85% below for constant diffusion). The spectrum comparison exposes this
limitation; increasing numerical budgets or tuning the basis is a separate
scientific convergence study.

## Earlier free-energy comparison figure

`plot_figures.py` now draws the reweighted figure above instead. The earlier
figure remains available on its own:


`figures/free_energy_diffusion.pdf` follows the usual alanine figure's layout:
PLUMED's FES and its smooth periodic Fourier fit, displayed in kJ/mol, occupy the
upper row; fitted `a_phi,phi`, `a_psi,psi`, and `a_phi,psi` occupy the lower row.
The lower panels show the raw fitted tensor used in DMC/gEDMD, not the
binned targets or trace-normalized tensor. Diagonal components share one
color scale; the off-diagonal scale is symmetric about zero. The two energy
surfaces share levels from 0 to 50 kJ/mol, with larger values indicated by the
extended colorbar. This numerical data is reused without rerunning DMC.

The normal plotting command does not include this figure. To generate it:

```bash
.venv/bin/python AlanineDipeptideMetadynamics/plot_free_energy_diffusion.py
```

Its size, fonts, colors, and contour levels are near the top of that script.
`diffusion_fit.pdf` remains available to compare the binned estimates with
the Fourier tensor fit.

## Empirically optimal constant control from MetaD data

The constant control applies Eq. `constant-diffusion` in
`../LogTransform (15).tex` to the MetaD configurations themselves:

```text
a0 = mean(J M^-1 J^T)
   = [[38.91541061, -12.92421605],
      [-12.92421605, 32.10526958]]
```

This full sample mean uniquely minimizes the unweighted empirical loss
`mean(||C - a_local||_F^2)` over constant matrices `C`. It retains anisotropy
and the off-diagonal entry. It uses the same projected MetaD frame pool as
the diffusion construction: 10,001 frames, trajectory stride 10. It does
not borrow the equilibrium-MD tensor or average under the fitted FES.
Because the samples are biased, this is the optimal constant for their
empirical sampling measure; equilibrium-weighted matching is a different
objective. The usual AlanineDipeptide baseline remains its own data mean.

`baseline.py` caches the tensor, frame count, stride, input hash, and the
mean squared local-tensor norm in `data/constant_diffusion_a0.npz`. Its inputs
are the local MetaD XTC, topology, and COLVAR. The raw inputs are read-only.
Fresh computations reuse the in-memory projected tensors when available.
The scalar `diffusion_scale = trace(a0)/2` is still used for timestep and
quantum-figure normalization; it does not replace the full matrix.

Both MetaD spectrum figures and fresh baseline computations use
`ConstantDiffusion(a0)`. Selected-spectrum caches include the matrix in their
signatures and metadata. The constant FEM reference is recomputed with this
tensor and the MetaD free energy in `data/constant_diffusion_fem.npz`.
Walkers, weights, and state-dependent spectra are unchanged.

The earlier isotropic control was `diffusion_scale * I` (approximately
35.51 I). Its snapshot remains in `data/results_isotropic_legacy.npz`.
The brief intermediate equilibrium-MD baseline has been replaced by the
MetaD sample mean. The older study tables above report the initial isotropic
control; rerunning those studies uses the full constant matrix now stored
in `data/results.npz`.

Current FEM residual and constant-mode checks pass. The largest constant-
diffusion rate change from mesh 48 to 72 is 2.26%.

The five-panel plot converts the saved dimensionless energies using RT at
the saved temperature. Internal model arrays and all dynamical calculations
remain in their original convention. Plot label text is retained as edited.

The five-panel PDF uses vector contours and text with lossless PDF compression,
rather than embedding five 300-DPI raster panels. The current export is about
376 KB, with labels, contour levels, and numerical inputs retained.
