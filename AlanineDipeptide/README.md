# Alanine dipeptide from the 500 ns MD

Relaxation spectra and quantum potentials of alanine dipeptide in its two
backbone dihedrals `z = (phi, psi)`, at 300 K, from a 500 ns unbiased MD run
(`data/md`). The free energy is learned by force matching from coarse forces
that respect the MD's bond constraints; the diffusion tensor is the
(constraint-projected) mass metric. The spectrum is computed by long plain
branching DMC with pooled reversible gEDMD and checked against FEM.

The earlier version of this pipeline, with forces that miss the constraint
forces, is kept in `../Extras/AlanineDipeptideOriginalForces` (see
"What was wrong" below). Nothing here imports from `../Extras`.

```bash
uv sync --locked --extra alanine
.venv/bin/python AlanineDipeptide/plot_figures.py   # runs any missing stage, then plots
.venv/bin/python AlanineDipeptide/long_dmc.py       # long plain DMC, ~1.5 h on an RTX A3000
```

`plot_figures.py` calls `compute_data.prepare`, which runs each missing stage
in order and stops if a validation gate fails:

| Stage | Script | Time (RTX A3000) | Output |
| --- | --- | --- | --- |
| Coarse forces, tensors | `preprocessing.py` | ~40 min | `data/trajectory.npz` |
| Force checks | `validate_forces.py` (and `validate_constraints.py`, ~10 min, run by hand) | ~3 min | `data/force_validation.json` |
| Network | `train.py` | ~5 min | `data/energy_model.pt` |
| Model checks | `validate_model.py` | | `data/model_validation.json` |
| Diffusion fit, quantum potentials, short DMC | `compute_data.compute_results` | | `data/constrained/results.npz` |
| FEM references | `plot_spectrum_with_fem.prepare_reference`, `compute_data.constant_fem` | | `data/constrained/fem_*.npz` |
| Long DMC | `long_dmc.py` (run by hand) | ~1.5 h | `data/long_dmc/` |

`--tensor unconstrained` uses the original diffusion tensor (`data/unconstrained/`,
`figures/unconstrained/`). `pilot_training.py` and `epoch_scan.py` reproduce
the studies that chose the training settings; they are not part of the pipeline.

Figures (`figures/`):

- `free_energy_diffusion_v4.pdf`: histogram vs network free energy (top), binned
  diffusion tensor (bottom), every colorbar horizontal below its panels,
  `a_phipsi` in viridis over its sampled range;
- `QuantumPotentials.pdf`: quantum potentials for the constant and the fitted
  tensor, bins without MD samples left white;
- `eigenvalues_timescales_combined.pdf`: the long-DMC spectrum, written once
  `long_dmc.py` has run.

A separate script, not run by `plot_figures.py`, writes
`md_vs_metad_barrier.pdf` (`plot_md_vs_metad.py`, reads the MetaD results as data):
  free energy and fitted `a_phiphi` along phi for the MD and MetaD models.

Shared code comes from `../src`: `periodic_fem.py` (P1 FEM on the torus),
`periodic_gedmd.py` (Fourier basis) and `plain_dmc/` (the GPU DMC run).

## What was wrong

The MD keeps every bond to hydrogen at fixed length (GROMACS
`constraints = h-bonds`). The force file contains the force-field forces, but
not the constraint forces that hold those bonds. The original preprocessing
estimates the mean force along (phi, psi) with the projection
`G = J^T (J J^T)^-1`. Its columns move atoms along constrained bonds (N-H,
CA-HA, ...), so the missing constraint forces enter the estimate.

`preprocessing.py` uses, for each angle, the minimum-norm field `b_i` with
`J b_i = e_i` and zero component along all 12 X-H bond gradients. Moving
along `b_i` changes phi (or psi) without stretching a constrained bond, so
constraint forces do no work along it. The per-frame estimate of
`-grad(beta A)` is `f_i = beta b_i . F + div b_i`, computed in float64 with
autograd.

The same reasoning applies to the diffusion tensor. The mass metric of the
constrained dynamics is
`J (M^-1 - M^-1 C^T (C M^-1 C^T)^-1 C M^-1) J^T`, with `C` the constraint
gradients. It is 2-5% smaller per frame than the original `J M^-1 J^T`; the
mean tensor goes from [[34.38, -8.44], [-8.44, 28.58]] to
[[33.71, -7.87], [-7.87, 27.95]]. It is the default here.
`--tensor unconstrained` keeps the original.

## Checks on the forces (no network involved)

Results of `validate_forces.py` and `validate_constraints.py`, all passed
(`data/force_validation.json`, `data/constraint_validation.json`):

| Check | Original forces | Constraint-aware forces |
| --- | --- | --- |
| Recomputed here vs the saved original forces | median difference 0.004 (float32) | — |
| X-H bonds constrained in the MD | bond-length spread 0.00041 nm for all 12 (xtc precision); heavy-atom bonds 0.0025-0.003 nm | |
| Zero-mean identity: `E[f] = 0` on a periodic angle | (0.506, -1.061) +- (0.006, 0.022) | (0.011, -0.009) +- (0.009, 0.012) |
| Bin-mean force vs gradient of ln(histogram), RMS / bias per rad | (0.60, 1.10) / (+0.55, -1.07) | (0.16, 0.10) / (+0.05, +0.01) |
| Fourier free energy (order 10) fitted to the forces: phi>0 / alphaR / beta | 1.5 / 86.8 / 11.7% | 2.4 / 30.6 / 67.0% |
| Its RMS against -ln(histogram) | 1.42 kT | 0.07 kT |

The MD frame counts give 3.38 +- 1.22 / 30.38 +- 1.01 / 66.24 +- 0.74%. The
errors come from ten 50 ns blocks.

**Independent test of the constraint explanation.** The Stein identity
`E[beta F . v + div v] = 0` must hold for any displacement field `v` that does
no work against a constraint. `validate_constraints.py` tests it on the 9
heavy-atom bond lengths, using every 10th frame:

- **Plain bond direction.** It holds for the two C=O bonds, whose atoms carry
  no hydrogen (0.2 and 2.1 sigma). It fails for the bonds next to a
  constrained hydrogen: six of seven at 6-22 sigma on every 10th frame, and
  all seven on the full trajectory.
- **Constraint-projected field.** This is the same construction as the forces.
  It holds for all nine bonds, the largest at 2.1 sigma.

The same check also confirms that positions and forces are paired frame by
frame in consistent units. The force file prints times with 6 significant
digits, so 131072.4 ps appears as 131072. `preprocessing.py` pairs frames by
index and checks the printed times.

## Training

`train.py` is the original `train_energy_model` with the original
configuration, except:

- **No curvature penalties.** With the original caps, the calibrated weights
  sit at the caps (Laplacian 1e-3, Hessian 1e-4). That penalty, about 0.5, is
  much larger than the force-fit signal, about 0.07: force loss 1.93 against
  2.0 for a zero model. Five-epoch pilots (`pilot_training.py`, data in
  `data/pilots/`) gave:

  | Penalty caps | phi>0 / alphaR / beta | Unvisited-bin weight | RMS vs histogram | ln(model/MD), sparse bins |
  | --- | --- | --- | --- | --- |
  | original (x1) | 20.4 / 31.2 / 48.4% | 10.9% | 0.88 kT | 3.06 |
  | x0.1 | 4.9 / 31.2 / 63.9% | 0.26% | 0.45 kT | 1.56 |
  | none | 4.0 / 29.5 / 66.5% | 0.015% | 0.15 kT | 0.57 |

- **`penalty_warmup_epochs = 1`.** The original keeps the epoch with the
  lowest validation total while the penalty weights are still warming up.
  Later epochs were therefore scored with larger penalties, and the original
  run kept epoch 1.

- **Training length: 5 epochs, last epoch kept.** The original schedule is
  320 epochs, selected by validation loss. The per-frame forces are
  noise-dominated, so the validation force loss moves by only about 1e-4.
  Meanwhile longer training fits noise in the sparsely sampled barrier bins,
  which the sampler oversamples. A 19-epoch run lowered the phi=0 barrier from
  9 to 5 kT and put about 6,500 frames' worth of weight in bins the MD never
  visited. `epoch_scan.py` trains 1-12 epochs and runs every model gate on
  each (`data/epoch_scan/summary.json`):

  | Epochs | Gates | phi>0 / alphaR / beta | ln(model/MD), sparse bins | Expected frames in empty bins | FEM lambda_1-3 (72 mesh) |
  | ---: | --- | --- | ---: | ---: | --- |
  | 1 | pass | 3.96 / 29.5 / 66.5% | 0.57 | 363 | 0.170, 2.33, 2.75 |
  | 2 | pass | 3.92 / 29.7 / 66.4% | 0.55 | 357 | 0.390, 2.15, 3.43 |
  | 3 | pass | 3.75 / 29.9 / 66.3% | 0.53 | 282 | 0.261, 2.19, 3.27 |
  | **5** | **pass** | **3.50 / 28.6 / 67.9%** | **0.48** | **259** | **0.252, 2.49, 3.10** |
  | 8 | fail (alphaR 3.2 points off) | 4.99 / 27.2 / 67.9% | 0.53 | 572 | 0.232, 2.37, 4.09 |
  | 12 | fail (empty bins: 3,371 frames) | 5.41 / 27.6 / 67.0% | 0.59 | 3371 | 0.478, 2.14, 4.64 |

  Five epochs is the passing model that best matches the MD's sparse-bin
  occupancy. The MSM and MetaD comparisons below were not used to choose it.

### Model gates (`validate_model.py`, `data/model_validation.json`), all passed

| Gate | Result | Reference |
| --- | --- | --- |
| phi>0 / alphaR / beta populations, whole torus | 3.50 / 28.6 / 67.9% | MD 3.38 +- 1.22 / 30.38 +- 1.01 / 66.24 +- 0.74% |
| RMS of beta*A vs -ln(histogram), bins >= 100 frames | 0.14 kT | original network 0.92, MetaD surface 0.19 |
| ln(model/MD) over the 1,035 bins with 1-99 frames | RMS 0.48, mean +0.03, along phi = 0 +0.05 | the MD's own noise there is 0.34, so the model error is about 0.34 kT (gate: < 0.5) |
| Expected frames in the 1,565 bins the MD never visited | 259 (largest bin 5) | one MD half puts 448 in bins the other never visited (gate: < 2 x 448, largest bin < 50) |
| Boltzmann weight on unvisited bins | 0.010% | < 1% |

Frames are correlated, so the sparse-bin tolerances come from comparing the
two 250 ns halves, not from Poisson statistics. Each half has twice the
variance of the full run, and the difference between them twice that again,
so the full run's noise is half the half-to-half RMS. For comparison, the
MetaD surface (independent data) scores 0.34 on the same sparse bins.

The network is deterministic: retraining with `train.py` reproduces
`data/energy_model.pt` bit for bit.

**Reported, not gated** (`model_validation.json`):

- **Barriers.** The lowest points on the phi = 0 and phi = pi lines are
  8.8 / 4.7 kT, against 9.9 / 4.9 for the MetaD surface. The phi>0 minimum is
  1.9 kT, against 2.5.
- **Markov state model of the MD** (60x60 grid, lag 10-50 ps):
  - t1 = 1.63-1.68 ns;
  - t2/t1 = 0.059-0.061 and t3/t1 = 0.032-0.035.

## Spectrum

FEM references of the selected model (`data/constrained/`, written by `compute_data.py`). Rates are in
model time units. Mesh refinement 48 -> 72 changes lambda_1-3 by at most 2.5%;
`compute_data.py` stops if it exceeds 3%.

| Diffusion | lambda_1 | lambda_2 | lambda_3 | t2/t1 | t3/t1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fitted tensor a(z), constraint-projected (default) | 0.2519 | 2.4905 | 3.0985 | 0.101 | 0.081 |
| constant mean tensor, constraint-projected | 0.1434 | 2.4010 | 3.7282 | 0.060 | 0.038 |
| fitted tensor, original J M^-1 J^T (`--tensor unconstrained`) | 0.2578 | 2.5391 | 3.1391 | 0.102 | 0.082 |
| MD Markov state model | | | | 0.060 | 0.034 |
| original network (original forces, `../Extras/AlanineDipeptideOriginalForces`), fitted tensor | 0.2970 | 3.331 | 8.483 | 0.089 | 0.035 |

The constraint-projected tensor lowers the rates by about 2% relative to the
original tensor.

### What the MD does not determine

Every gate-passing training length (1-5 epochs) reproduces the MD equally
well, but their FEM lambda_1 ranges from 0.17 to 0.39. The phi = 0 crossing is
visited too rarely in 500 ns for the forces or the histogram to fix the
barrier more tightly; the two halves of the MD disagree by about 0.7 in log
occupancy there. So this model's lambda_1 carries roughly a factor-1.5
uncertainty *as a description of the molecule*. That does not affect a DMC
versus FEM comparison on this fixed model, which tests the numerical method.
Pinning the barrier further would need data that samples it, for example the
MetaD run.

## Long plain-DMC run

The quantum potential of this model is resolved by the 192-point field grid:
cubic interpolation from 192 points matches direct evaluation on 384 points to
better than 0.05 (amplitude-weighted RMS). Its amplitude-weighted spread is
622, against 543 for the original network and 607 for MetaD. Its maximum
is 13,600, against 4,100 and 11,100. With a 3.5% phi>0 basin and lambda_1
about 0.25, plain branching DMC costs about as much per unit of accuracy as MetaD, not like
the original network.

`long_dmc.py` runs plain branching DMC (no trial wavefunction, no importance
sampling) with the production move and timestep, from walkers spread uniformly
on the torus, and pools snapshots after the burn-in into reversible gEDMD with
the complete Fourier basis of order 10 and half-Boltzmann weights. Reported run
(2026-11-13): 4 x 500,000 walkers to t = 30, burn-in 15, three pooling windows,
seed 20261116; 98 min on the RTX A3000 at about 7e8 walker-steps/s (thermally
throttled).

"Basis limit" is the same order-10 Fourier gEDMD evaluated with the exact
Boltzmann density on a grid. It separates the basis error (basis limit vs FEM)
from the DMC sampling error (DMC vs basis limit).

| Mode | FEM | Basis limit | Plain DMC, pooled | DMC vs basis limit | DMC vs FEM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.2519 | 0.2534 | 0.2578 | +1.7% | +2.3% |
| 2 | 2.4905 | 2.4731 | 2.4740 | +0.03% | -0.7% |
| 3 | 3.0985 | 3.0422 | 3.0481 | +0.2% | -1.6% |

- Modes 2 and 3 match the basis limit; their differences from FEM are the basis error.
- Mode 1 carries the sampling error: single windows and populations give 0.22-0.36.
- Constant tensor: +1.7 / +0.02 / +0.2% against its basis limit.
- The Boltzmann phi>0 fraction relaxes from about 0.09 to its target by t of
  about 10; its pooled mean is 0.034 against 0.035 (populations 0.022-0.041).
- Growth energy -0.003 to +0.021 per population (exact 0).

Timescale ratios (`t_j = 1/lambda_j`, so they have no time unit):

| Diffusion | t2/t1 FEM | t2/t1 DMC | t3/t1 FEM | t3/t1 DMC |
| --- | ---: | ---: | ---: | ---: |
| fitted tensor | 0.101 | 0.104 +- 0.008 | 0.081 | 0.085 +- 0.007 |
| constant tensor | 0.060 | 0.062 +- 0.005 | 0.039 | 0.040 +- 0.003 |
| MD Markov state model | | 0.059-0.061 | | 0.032-0.035 |
| EDMD of the long MD (Nateghi et al., Zenodo 15209618) | | 0.0603 | | 0.0403 |

The +- is the standard error over the four populations. The fitted-tensor
ratios are larger than the MD's. The fitted tensor is the same as the one from
the MetaD trajectory; the difference is the free energy at the phi = 0
barrier, which the 500 ns MD visits about 20 times and which the network
therefore partly extrapolates (see "What the MD does not determine"). The
agreement of the constant-tensor ratios with the MD is a cancellation of that
error against the missing tensor variation. The MetaD model
(`../AlanineDipeptideMetadynamics`) reproduces the ratios with its fitted tensor.

## Data

`data/` is excluded from Git; keep it with the project when moving it.

- `md/`: the MD output (`md_0_center.xtc`, `forces_0.xvg`, `ala2_newbox.gro`,
  `atom_masses.npy`). The simulation itself is not part of this folder.
- `trajectory.npz`, `force_validation.json`, `constraint_validation.json`,
  `energy_model.pt`/`.json`, `model_validation.json`: pipeline stages 1-4.
- `constrained/`, `unconstrained/`: diffusion fit, quantum potentials, short
  DMC and FEM references for each tensor (`energy_model.pt` there is a link).
- `long_dmc/`: the long DMC run (`history.json`, `results.npz`, `snapshots/`,
  `run.log`).
- `pilots/`, `epoch_scan/`: the training-setting studies.
- `original/`: the earlier dihedral trajectory and network from KVN, used here
  as references by `validate_forces.py` (the control reproduction) and
  `validate_model.py` (the original network).

The original trajectory and network come from KVN revision
`e69dafd8df69e282db952781f1c63167e65b375d`: the trajectory from the
preprocessing cells of `src/kvn/Notebooks/AlaDipeptide/AlaDipeptide.ipynb`,
the network from training run
`2026-02-21_09-52-43__job545934__H100__float32__bs8192__lr0.0008__w256__d5__seed0__fffe`.
The figure inputs were computed with
`src/kvn/Notebooks/Paper/AlanineDipeptide/AlanineDipeptide.ipynb`. SHA-256
checksums:

```text
c395e25e7096a7cbceac2b080e588cb0cc14191f6a13438d3ba80d1076ff6dc0  md/md_0_center.xtc
728bae0c86ef1615a2dd32b74fa7ce2049322f8d4a835b653f9782ba914739c5  md/forces_0.xvg
2ab21366622db05680613ab32be17be6522e24b41a06682833264aed1ef6ff93  md/ala2_newbox.gro
1169cf1dccb1ac276c88bff40b886229654fed4d4b7af202e410498cdc73f2fc  md/atom_masses.npy
dc36dd6cfaf818b019523a1792d1992c6553511c03a9ace4e67a15bd687b49bf  original/trajectory.npz
ff22d59cc193133db9a4dae3719a12dda352bae129e08fdecc700f7649f5ca12  original/energy_model.pt
```

The original pipeline (`../Extras/AlanineDipeptideOriginalForces`) reproduces
those KVN calculations. The original network was selected at epoch 1: the
curvature penalties grow during the warm-up, so the total validation loss is
lowest after the first epoch.

## Modules

- `preprocessing.py`: MD frames to dihedrals, constraint-aware coarse forces and tensors.
- `validate_forces.py`, `validate_constraints.py`: checks of the forces without a network.
- `force_matching/`: energy network (`model.py`) and training (`training.py`); `train.py` sets the configuration.
- `validate_model.py`: gates of the network against the MD.
- `diffusion.py`: binned and Fourier-fitted diffusion tensors.
- `quantum.py`: quantum potentials, short periodic DMC and RFF gEDMD.
- `compute_data.py`: parameters and the pipeline (`prepare`).
- `plot_spectrum_with_fem.py`: fitted-tensor FEM reference and the with-FEM plot.
- `dmc_fields.py`, `long_dmc.py`: the long plain-DMC run.
- `plot_figures.py`: all figures.
