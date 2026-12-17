# Coupled LemonSlice

The coupled potential is

```text
V(r, phi) = cos(4 phi) + sec(phi/2) + 10(r-1)^2 + 1/r
            + epsilon*(r-1)*cos(4 phi).
```

The coarse coordinate is the polar angle `phi = atan2(y, x)`. The default
coupling is `epsilon=4`. The target inverse temperature is `beta=2`; the
reweighted model uses samples from `beta=0.5`.

From the repository root, generate the three figures with:

```bash
uv run --locked python CoupledLemonSlice/plot_figures.py
```

The command reads saved arrays from `data/` and writes these PDFs to `figures/`:

- `potential_free_energy.pdf`: the coupled landscape, angular free energies,
  and angular densities at beta 0.5, 1, and 2.
- `free_energy_quantum_potential.pdf`: learned and radial-quadrature free
  energies and coarse-grained quantum potentials at beta 2.
- `eigenvalues_timescales_model_system_style_v3.pdf`: generator eigenvalues
  of the 2D FEM reference, the low- and high-temperature DMC-gEDMD models, and
  a high-temperature control with constant diffusion `a_0`, the mean local
  diffusion (`plot_spectrum_model_style.py`, `constant_diffusion_a0.py`).

Font sizes are set near the top of `plot_figures.py`, in points.
`COMMON_FONTS` provides defaults for titles, x/y labels, x/y ticks, and
parameter-box text in the potential/density figure, and `POTENTIAL_FONTS`
overrides them. `FREE_ENERGY_QUANTUM_POTENTIAL_FONTS` independently sets
the free-energy/quantum-potential fonts: `title`, `xlabel`, `ylabel`, `xtick`,
`ytick`, `annotation` (the beta boxes), and `legend`. For example, change
`"title": 26` there to resize only those two panel titles. The shared beta
legend uses `BETA_LEGEND_FONT_SIZE`. The spectrum figure's fonts are
`SPECTRUM_FONTS` near the top of `plot_spectrum_model_style.py`.
Rerun the plotting command after editing sizes; saved numerical inputs are reused.

## Computation

`compute_data.py` contains the temperatures, sample budgets, training settings,
FEM mesh settings, and DMC parameters. Sampling uses one 600,000-step Langevin
trajectory at each temperature, with time step `6e-4`, 20,000 burn-in steps,
and thinning by 20. The direct model uses 20,000 samples; the reweighted model
uses 10,000 samples from a saved 20,000-sample high-temperature pool.

Both free energies use a periodic neural network with four Fourier frequencies,
five hidden layers of width 256, and SiLU activations. Force matching uses
180 epochs. Reweighted samples carry weights proportional to
`exp(-(beta_target-beta_source)*V)`. Model caches are keyed by the training
arrays, weights, and configuration.

The angular diffusion factor is `a(phi) = E[1/r^2 | phi]`. Each model fits it
with Fourier least squares through frequency 10. The quantum potential is

```text
V_cg = beta*a*(F')^2/4 - a*F''/2 - a'*F'/2.
```

DMC uses 10,000 walkers, time step `5e-4`, and horizon 3. Its diffusion step
includes drift `a'/beta`, noise with variance `2*a*dt/beta`, and periodic
wrapping. A 32,769-point quantum-potential table avoids differentiating the
network at every step. Autograd evaluates the table in batches to limit memory
use; the maximum interpolation error is saved with the spectrum.

The final walkers are reweighted by `exp(-beta*F/2)`. Reversible gEDMD uses
the learned covariance `2*a/beta`, a constant plus 44 Gaussian basis functions,
and tolerance `1e-8`. The gray control curve reuses the reweighted model's
walkers and weights, replacing `a` by one only in gEDMD.

## Cached data and recomputation

As in ModelSystems, each run starts by saying what it recomputes and how to
refresh data, and ends with one summary listing every data file used, as
cached or recomputed (with the reason and duration), and every figure written.
Each recomputed file also gets a `Computed` line when it finishes. In a
terminal, a status line that is overwritten in place shows the current step.

Files in `data/` are reused unless they are missing or their stage is named
with `--refresh` (comma-separated, or `all`):

| Stage | File(s) in `data/` |
| --- | --- |
| `landscape` | `potential_free_energy.npz` |
| `samples` | `stationary/*.npz`, the Langevin samples at both temperatures |
| `models` | `models/*.pt`, both neural free-energy models |
| `profiles` | `free_energy_quantum_potential.npz` |
| `spectrum` | `spectrum.npz`, with the DMC runs `dmc_*.npz` |
| `a0` | `spectrum_a0.npz`, the `a_0` control |

`--refresh-data` is short for `--refresh landscape,profiles,spectrum,a0`, which
reuses samples, models, and the FEM reference. `--retrain` is short for
`--refresh models,profiles,spectrum,a0`. A cached file older than one of its
inputs (for example, `spectrum_a0.npz` older than the DMC runs) is kept, with
a warning on its summary line. Samples and models are loaded only when a file
that needs them is computed.

Sample and model files are named by their settings: sample filenames contain
the sampling parameters, and model filenames a hash of the training data and
configuration. After a settings change, they are recomputed automatically
because no matching file exists; the older files stay in `data/`. Other files
are not invalidated by parameter changes; refresh their stages explicitly.

Plotting cached data needs only the base environment. Computing any of these
files needs the optional CPU PyTorch dependency; without it, the run stops and
names the command to use. For example, to rebuild the spectrum and
the `a_0` control while reusing the models:

```bash
uv sync --locked --extra coupled
uv run --locked --extra coupled python CoupledLemonSlice/plot_figures.py --refresh spectrum,a0
```

Missing stationary samples are generated locally; sampling and training can
take substantially longer than plotting.

The FEM reference is not a `--refresh` stage. It needs the native environment
described in the main README. Refresh it separately when changing the target
beta, coupling, or mesh, then run the command above with `--refresh spectrum`:

```bash
micromamba run --prefix "$PWD/.fem-env" python CoupledLemonSlice/compute_data.py --fem-only --refresh-data
```

The reference uses linear finite elements on `[-2.5, 2.5]^2`, mesh width 0.05,
and eight eigenmodes. FEM residuals, DMC effective sample sizes, model keys,
and numerical parameters are saved with the results.

All calculations use code and data inside this repository, plus installed Python
and native packages. Keep `data/` with the project when moving it. Numerical
snapshots, model checkpoints, and PDFs are excluded from Git.

## Modules

- `potential.py`: classical potential and analytic derivatives.
- `sampling.py`, `equilibration.py`: equilibrium sampling and filtering.
- `force_matching/`: periodic neural networks and training.
- `angular.py`: radial quadrature, angular diffusion, DMC, and gEDMD.
- `fem.py`: microscopic FEM reference.
- `compute_data.py`: experiment settings and numerical snapshots.
- `plot_figures.py`: the three PDF figures.
- `constant_diffusion_a0.py`: the `a_0` constant-diffusion control.
- `plot_spectrum_model_style.py`: the eigenvalue spectrum figure.

The potential and numerical methods follow the coupled LemonSlice model in KVN
revision `e69dafd8df69e282db952781f1c63167e65b375d`. The shared DMC and PyMolkin
modules and their credits are listed in `../src/README.md`.
