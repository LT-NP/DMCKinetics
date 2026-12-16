# Deca-alanine

**Status (2026-11-16): the selected model is the maximum-likelihood network
`data/ml/finetune_a/final.pt`; its results are below. The later sections are
the investigation that led to it.**

The `ftA4` run files, fine-tuned network, and gEDMD results are under `data/`.
`data/md/` supplies the MD trajectories and `data/original/` supplies the
base checkpoint and diffusion dataset. The original short-run and time-5
figures are documented in [Extras](../Extras/README.md). `data/` and
`figures/` are excluded from Git.

From the repository root, render the selected spectrum and structures:

```bash
uv run --locked --extra alanine python DecaAlanine/plot_spectrum.py
uv run --locked --extra alanine python DecaAlanine/pcca_structures.py --spectrum combined
```

New structure renders require VMD.

## Current state

### Model

The original score-matched free energy `U`
has the right basin shapes but the wrong basin weights: 12% of the residues
at `phi > 0` against 0.65% in the MD (section 1). With the user's approval it
was fine-tuned by maximum likelihood (`train_ml.py finetune_a`, defaults):
same architecture (16 torsions to harmonic 3 plus 32 sparse joint modes,
MLP width 64, depth 2), started from the paper weights, trained on MD runs
0-4 only. The gradient is `E_MD[grad U] - E_model[grad U]`; the model
average comes from 100,000 persistent MALA chains (50 moves per update,
4,000 Adam steps, lr 1e-4 to 1e-5, about 70 minutes on the A3000).

### Equilibrium, from four starts

`run.py val_ftA_START --start START --walkers 25000 --time 40 --dt-factor 16
--seed 41 --record 0.25 --snapshot-every 4 --snapshot-walkers 20000
--tracked 1000 --weights DecaAlanine/data/ml/finetune_a/final.pt`
(uniform start: `--time 60`), then `validate_model.py ftA4 <4 runs> --burn-in 20`.
Burn-in t = 20; MALA acceptance 0.86-0.91.

| start | helix count | phi > 0 | rare bins | largest \|z\| without rare |
| --- | ---: | ---: | ---: | ---: |
| uniform | 3.79 | 0.66% | 0.28% | 2.2 |
| all helical | 3.81 | 0.66% | 0.28% | 2.0 |
| all extended | 3.76 | 0.67% | 0.28% | 2.4 |
| MD training frames | 3.80 | 0.67% | 0.28% | 2.0 |
| MD (8 runs) | 3.72 +- 0.09 | 0.65% | 0.12% | |

All gates (per-residue Ramachandran regions, helix count distribution, mean
helicity, neighbour helix pairs) pass except the weight in 30-degree bins that
hold 0.12% of the MD frames (z = 8). The targets are the mean of all eight
MD runs, five of which trained the model, so these gates are not a held-out
test. The four starts agree, so the populations are at equilibrium.

### Spectrum (gEDMD)

Basis "+ residue 2" (257 functions; chosen by the user as good enough):

    1, cos/sin(n theta_j)              j = 1..16, n = 1..4
       cos/sin(a phi_i + b psi_i)      i = 1..8, a in {1, 2}, b in {+-1, +-2}

`basis_study.py run <4 runs> --burn-in 20 --device cuda --label ftA4
--max-functions 641` (and `--state --label ftA4_state`); MD: `basis_study.py md`
(and `--state`). In-sample rates on the pooled samples (2,000,000 walkers;
800,008 MD frames), model time units:

| mode | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DMC, constant | 0.544 | 0.966 | 1.093 | 1.473 | 1.747 | 2.029 | 2.295 | 2.558 |
| MD, constant | 0.544 | 0.971 | 1.082 | 1.520 | 1.835 | 2.166 | 2.338 | 2.714 |
| DMC, state-dependent | 0.508 | 0.955 | 1.033 | 1.388 | 1.626 | 1.926 | 2.137 | 2.530 |
| MD, state-dependent | 0.504 | 0.942 | 1.019 | 1.419 | 1.711 | 2.016 | 2.169 | 2.649 |

- DMC against MD in the same basis: 0 to -6.3% (constant), -5.0 to +1.5%
  (state-dependent); modes 1-3 within 1.5%.
- The four populations agree to a standard error of at most 0.004.
- Ratios `lambda_2/lambda_1, lambda_3/lambda_1, lambda_4/lambda_1`: DMC 1.78,
  2.01, 2.71 and MD 1.79, 1.99, 2.79 (constant); DMC 1.88, 2.03, 2.73 and MD
  1.87, 2.02, 2.81 (state-dependent).
- The absolute rates are not basis-converged: they fall as the basis grows
  (MD mode 1: 0.544 here, 0.345 at 3,329 functions; section 3). Compare DMC
  and MD in the same basis, or compare ratios; do not convert these rates to
  nanoseconds.
- Figure: `plot_spectrum.py` writes `figures/eigenvalues_timescales_combined.pdf`
  (alanine dipeptide style: DMC constant and state-dependent diffusion,
  modes 1-7; error bars would be smaller than the markers).

### Kinetics from the walkers' own trajectories (no generator)

`vac_run.py ftA_x2 --weights DecaAlanine/data/ml/finetune_a/final.pt
--start-file DecaAlanine/data/runs/val_ftA_uniform.npz --walkers 20000
--tracked 20000 --time 20` (MALA x2, acceptance 0.995; stopped at t = 10).
Reversible EDMD of the walker paths, basis "+ neighbour 2" (1,089 functions),
lag 4: slowest rate 0.197, ratios k2/k1, k3/k1, k4/k1 = 1.83, 2.00, 2.25.
MD trajectories, same basis, 5 ns lag (`md_edmd.py`): 0.123 ns^-1, ratios
1.87, 2.12, 2.18 (at 10 ns lag: 1.73, 1.82, 2.01). Matching the slowest rates
gives **one model time unit = 1.6 ns** (0.197 / 0.123). This is a fit, not a
calibration: `a0` carries no time unit.

### Literature

- Nuske et al. 2014 (JCTC 10, 1739; same kind of data, 6 x 500 ns Amber03)
  give only the slowest timescale: about 6.5 ns (Gaussian basis) and 8-8.5 ns
  (MSMs). Our MD EDMD gives 8.1 ns at 5 ns lag.
- Nuske and Klus 2023 (JCP 159, 074105; arXiv:2306.00849, Fig. 3B) print no
  numbers. Read from the vector paths of the figure: MSM rates 0.134, 0.281,
  0.289 (ratios 2.10, 2.16; slowest time about 7.5 ns if the unit is ns^-1);
  their overdamped model at sigma = 4 gives ratios 1.69, 1.91. Our ratios
  (about 1.8, 2.0) lie between the two.

### PCCA+ states

`pcca_structures.py` writes `figures/spectrum_structures.pdf`, in the layout
of the original figure: spectrum modes 1-4
on top, four groups below. PCCA+ on the constant and the three slowest
constant-diffusion eigenfunctions of 200,000 walkers; the rotation scores
1,000 evenly spaced MD frames, and the ten highest scores of each group are
rendered (VMD), as in the paper.

"Helix" counts the helical residues among the eight interior ones (ALA2-ALA9):
a residue counts when phi is in (-100, -30) degrees and psi in (-80, -10)
degrees (`helix_counts` in `structures.py`). It is a
per-residue torsion test, not a contiguous or hydrogen-bonded helix.

| panel | walkers | MD frames | mean helix (walkers) | shown frames | what it is |
| --- | ---: | ---: | ---: | ---: | --- |
| A | 6.6% | 7.9% | 1.06 | 0.4 | unfolded |
| B | 70.4% | 70.3% | 3.57 | 1.8 | centre helical, first residue not |
| C | 3.3% | 3.4% | 3.44 | 3.2 | first residue helical, second not |
| D | 19.8% | 18.4% | 5.57 | 4.9 | helical except the C-terminal end |

- The slow eigenfunctions: mode 1 is the helix count (correlation -0.84),
  mode 2 the helicity of the first interior residue (-0.79), mode 3 moves
  helicity between the second residue and the C-terminal half.
- The MD frames fall into the groups in the same proportions as the walkers.
- The highest scores are extreme members, not typical ones: the frames shown
  for B have 1.8 helical residues against a group mean of 3.6. Taking the MD
  frames nearest each group's centre (in eigenfunction coordinates) instead
  was tried: more typical for A and B (1.1 and 2.6), less for D (4.3), and the
  overlays were cluttered and D did not render upright; not kept. The
  typical-member selection below replaces both.
- No group is a fully formed helix: in this model and in the MD the
  C-terminal residues are rarely helical (19% in D).

Other groupings (`--slow-modes`, figures `spectrum_structures_TAG.pdf`);
helical residues are walker means / mean of the ten shown MD frames:

| slow modes | groups (share of walkers, helix) |
| --- | --- |
| 1 2 (3 groups) | unfolded 5.5% (1.6 / 0.2), partial 73% (3.5 / 4.0), folded 21% (5.5 / 7.3) |
| 1 3 (3 groups) | unfolded 20% (1.4 / 1.3), partial 12% (2.7 / 2.2), mostly helical 68% (4.7 / 4.5) |
| 1 3 4 (4 groups) | unfolded 7% (0.8 / 0.1), partial 11% (2.6 / 3.2), partial 30% (3.9 / 3.8), mostly helical 52% (4.4 / 4.7) |

The three-group split on the two slowest modes gives unfolded, partially
folded and folded states; its shown frames are a full helix (7.3 of 8), a
half helix and a coil. The spectrum does not single it out: the rates
(0.544, 0.971, 1.082, 1.52; ratios 1.79, 1.11, 1.40) have a clear gap after
mode 1 (two groups) and a smaller one after mode 3 (four groups), and none
between modes 2 and 3, so keeping one of these two and dropping the other is
arbitrary (hence the different groups of modes 1 2 and 1 3). Five and six
groups are fuzzy (most walkers have no membership above 0.8).

#### Typical members (`--select typical`)

Each of the 50,000 MD frames joins the group of its largest membership.
Among the group's frames with the group's median helix count, the frame with
the smallest summed torsion distance to the others (the medoid; distance
`sqrt(sum_i 2 - 2 cos(z_i - z'_i))` over the 16 torsions) is drawn solid and
its nine nearest frames as overlays. Panels are ordered by the group mean
helix count (the shown frames of the two partial groups tie at 3). Four
groups (modes 1 2 3), figure `spectrum_structures_typical[_combined][_fast].pdf`:

| panel | MD frames | helix: group mean / median / shown | shown frames' backbone RMSD |
| --- | ---: | --- | ---: |
| A | 7.7% | 1.1 / 1 / 1 | 2.0 A |
| B | 3.9% | 3.4 / 3 / 3 | 1.7 A |
| C | 69.9% | 3.5 / 3 / 3 | 1.6 A |
| D | 18.5% | 5.6 / 6 / 6 | 0.7 A |

- Per-residue helical fractions (ALA2-ALA9) of the groups: C never has ALA2
  helical and 41-64% for ALA3-ALA8; B has ALA2 helical (63%) and ALA3 almost
  never (3%); D 80-88% for ALA2-ALA6, then fraying. The groups differ mainly
  at the N-terminus.
- The medoid alone, without the median-helix restriction, overstates the
  helicity (B 5.8, D 7.1): at each residue it takes the majority state.
  Restricting to memberships above 0.5 or 0.8 picked the same frames (checked
  for the medoid alone).
- Near neighbours show one conformation, not the group's spread; C is broad
  (helix counts 1-6 about equally often).
- Other helix definitions (the +-20 degree box around (-70, -37); DSSP H or
  H+G+I on all MD frames) keep A < B < C < D by group mean but change almost
  all shown frames; the solid frames of the partial and helical groups move
  by 0.7-1.3 A, A's by about 2.5 A. With DSSP the partial groups have median
  0, so the median restriction picks frames DSSP calls coil; not used.

Rendering options: `--fast-render` (16 threads, no shadows, 1000x1250
pixels; `structures_fast/`, about 2 minutes for four groups against up to
6 minutes per group), `--drop STATE:SAMPLE` (leave a selected frame out; used
as `2:0` for the 3-group figure, whose best-scoring folded frame is 3.5 A from
the other nine), and `--spectrum combined` (the one-panel spectrum of
`plot_spectrum.py`, seven modes, on top).

### Tried and dropped

- `maxent_correction.py`: a per-residue maximum-entropy correction (residue
  (phi, psi) Fourier functions to order 6, 1,344 coefficients) on top of
  `finetune_a`. It fixes the rare-bin gate, but its walker kinetics have a
  spurious slow mode (k2/k1 = 1.25 against the MD's 1.87) and its correction
  has 2-2.6 kT ripples. `production_runs.sh` and the `prod_*` runs, `prod.json`
  and `prod_x2.json` belong to it.
- `finetune_b` (8 times larger batch) and `scratch_hr` (larger network from
  scratch): did not fix the rare bins; stopped.
- gEDMD bases of thousands of functions: not needed for DMC-MD agreement
  within about 5%, and the 5,569-function basis used 4.3 GB of GPU memory.
- Residue-state memberships and products of one-residue eigenfunctions as
  gEDMD bases: they overfit (0.055 on 50k MD frames, 0.36 on 400k).

### Open

- PCCA+: four groups (paper, supported by the gap after mode 3) or three
  (unfolded / partial / folded, not supported by a gap); the paper text
  describes four as unfolded, two partial folds and folded.
- Optional control: does longer score matching alone fix the basin weights?

## Method (importance-sampled DMC with the exact trial)

DMC uses the exact trial `psi_T = exp(-U/2)`. Its local energy is
identically zero: the original code (Hutchinson probes shared with `V_q`)
returns exactly 0.0 on MD frames for both diffusion models, so all branching
weights are equal and systematic resampling returns every walker unchanged.
The walkers are independent chains of the drift-diffusion move.
`sampler.py` can make that move without evaluating the zero local energy, which
costs about 30 times the move (8e6 walker-steps/s on the A3000 instead of
about 3.5e5). The sampler nevertheless evaluates it and branches every step by
default, as in standard DMC, in every script that uses it (`run.py`,
`vac_run.py`, `train_ml.py`, `maxent_correction.py`,
`finetune_feasibility.py`); `--no-branching` (or `branching=False`) skips it
and gives identical walkers. `checks.py` verifies it: one step of `torch_dmc` and one step of
the sampler from the same walkers and seed agree to 5e-7 in all eight cases
(Euler and Metropolis, constant and state-dependent, time step x1 and x16).

### The Metropolis-adjusted move (MALA)

Each walker step is the drift-diffusion move of importance-sampled DMC:

    z' = z - dt a0 grad U(z) + sqrt(2 dt) chol(a0) xi,     xi ~ N(0, 1)

With a finite `dt` this plain (Euler) move samples a slightly wrong
distribution, worse for larger steps. The Metropolis-adjusted move (MALA;
in DMC the accept/reject step of Umrigar, Nightingale and Runge, JCP 99,
2865 (1993)) accepts `z'` with probability

    min(1, exp(-U(z')) q(z | z') / (exp(-U(z)) q(z' | z)))

(`q`: the Gaussian proposal density) and otherwise keeps `z`. Then
`exp(-U)` is the exact equilibrium distribution for any `dt`. It is the
`torch_dmc` default (commit 4031a12).

- Equilibrium (all populations, `train_ml.py` chains): x16 the paper's step,
  acceptance about 0.9. Exact equilibrium, 16 times fewer steps.
- Cost: rejected moves slow the clock (section 4: x16 at t = 2 is about x1 at
  t = 1.6), so x16 trajectories are not used for kinetics. gEDMD uses only
  the equilibrium samples and is unaffected.
- Kinetics (`vac_run.py`): x2, acceptance 0.995.

**Status: used for every result above; not yet formally approved by the user.**

## Investigation (how the current state was reached)

### 1. The model's equilibrium is not the MD's

Per-residue fraction of `phi > 0` (MD: 0.65%, residues 0.4-1.1%), mean over
the eight interior residues, MALA x16, 50,000 walkers each (`run.py`
populations `explore_*`):

| start | t = 0.3 | 2.3 | 5.3 | 9.3 |
| --- | ---: | ---: | ---: | ---: |
| MD frames, training runs | 1.03% | 3.49% | 6.15% | 8.16% |
| MD frames, held-out runs | 1.11% | 3.60% | 6.13% | 8.19% |
| all residues helical | 0.50% | 3.38% | 6.15% | 8.43% |
| all residues extended | 1.33% | 3.40% | 5.80% | 7.76% |
| uniform on the torus | 33.7% | 25.8% | 21.0% | 17.7% |

- The populations rise from below and fall from above. Two longer runs
  (25,000 walkers, t = 60, `long_*`) close the bracket: 11.9% from training
  frames and 12.1% from uniform, 18 times the MD. Per residue (2-9): 34, 9,
  10, 8-9, 6, 8, 7.5, 13% against 0.4-1.1% in the MD. The helix count meets
  at 4.00-4.06 (MD 3.72).
- The [archived time-5 runs](../Extras/DecaAlanineOriginalLongerDMC/README.md)
  show the same rise: 1.2% at t = 0.25, 6.3% at t = 4.25, and 7.0% at t = 5.
- Where the weight goes: pooled over residues, the walkers at t = 9-10 put
  5.2% in 30-degree (phi, psi) bins that hold 0.12% of the MD frames, mostly
  phi 30-90 degrees with psi -60..0 or 120..180.
- With MD frames as context for the other residues, the network itself gives
  residues 2 and 9 (the termini) 3.4% and 4.9% weight on bins the MD never
  visits; interior residues 0.01-0.24%. The interior residues reach phi > 0
  only cooperatively, in contexts that the MD frames do not contain.

### 2. Equilibration is slow

Mean helix count (MD 3.72; training runs 3.85) at t = 9.3: 4.68 from the
helical start, 3.52 from the extended start, 3.27 from the uniform start.
The slow relaxations have rates of order 0.1-0.2 in model time (indicative:
from relaxing populations on the x16 clock). The t = 60 runs from opposite
starts agree only after t of about 50; the DMC of the paper stopped at
t = 0.056 and the earlier long runs at t = 5.

### 3. The paper's gEDMD basis is 4-5 times too fast

gEDMD on all 800,008 MD frames with `a0` (`basis_study.py md`), slowest four
rates. The structured bases are complete real Fourier sets: every torsion
alone to order 4, each residue's (phi, psi) jointly, couplings of
neighbouring residues, and consecutive triples along the backbone
(`gedmd.py`); the solve keeps the constant mode exactly.

| basis | functions | mode 1 | mode 2 | mode 3 | mode 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| paper (90 random waves) | 181 | 1.540 | 2.927 | 3.320 | 4.280 |
| single torsions, order 4 | 129 | 0.610 | 1.042 | 1.198 | 1.685 |
| + residue pairs, order 4 | 641 | 0.429 | 0.779 | 0.874 | 1.198 |
| + neighbour couplings, order 2 | 1,089 | 0.371 | 0.682 | 0.763 | 1.040 |
| + backbone triples, order 2 | 1,985 | 0.350 | 0.653 | 0.723 | 0.987 |
| + all torsion pairs, order 2 | 3,329 | 0.345 | 0.639 | 0.715 | 0.973 |

- Runs 0-3 and 4-7 fitted separately agree to 1%, so the fall is basis, not noise.
- The rates still fall at 3,329 functions: the structured basis is better
  but not converged.
- The slowest MD mode is the helix count (correlation 0.84); modes 2-7 are
  local helix/coil changes; the first alphaL mode is mode 8 (rate 1.9).
- State-dependent diffusion: 1.473 (paper basis) to 0.323 (3,329 functions).

### 4. Time step

Same start, same noise, 20,000 walkers; `phi > 0` at t = 2 (standard error 0.05%):
Euler x1 3.81%, Euler x4 3.75%, MALA x1 3.75%, MALA x4 3.71%, MALA x16
3.18%, MALA x32 2.58%. Euler x1 has no detectable bias against MALA x1; the
earlier long runs are not time-step limited. Large Metropolis steps sample the
right distribution but slow the clock (x16 at t = 2 is about x1 at t = 1.6),
so time-correlation estimates must use x1-x4.

### 5. MD kinetics with the structured basis

Reversible EDMD of the MD time series (`md_edmd.py`), slowest rate in ns^-1:

| lag (ns) | 0.1 | 0.5 | 1 | 2 | 5 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| single torsions, order 4 | 0.248 | 0.190 | 0.172 | 0.156 | 0.139 | 0.120 |
| + neighbour couplings, order 2 | 0.174 | 0.142 | 0.136 | 0.131 | 0.123 | 0.109 |

Still no clean plateau (slowest time 7-9 ns); the 25 ns lag is at the noise
floor and is not used.

### 6. Feasibility of a fix (led to `train_ml.py`, above)

`finetune_feasibility.py` fine-tunes the network by maximum likelihood: the
gradient is `E_MD[grad_theta U] - E_model[grad_theta U]`, with the model
expectation from persistent MALA chains (400 steps of Adam, lr 1e-4, 7
minutes). The tuned weights are in `data/finetune/`. Sampled at equilibrium
with the same sampler (`tuned_*`):

| | phi > 0 at t = 9.3 | helix count at t = 9.3 |
| --- | ---: | ---: |
| MD | 0.65% | 3.72 |
| tuned, from training frames | 0.66% (stable from t = 0.3) | 3.67 (falling slowly) |
| tuned, from uniform | 0.80% (falling) | 3.38 (rising) |
| paper network, from uniform | 17.7% | 3.27 |

The held-out score-matching loss improves from -209.7 to -215.7. This is a
feasibility test: the helix-count equilibrium of the tuned network is not yet
pinned, and no gates or spectra have been computed for it.


## Retractions

- Earlier summaries in this folder said that the long-DMC snapshot rates
  "settle by t = 2" and that the slowest rate of the model is 26-31% above the
  MD. Both used the paper's 90-wave basis (section 3) on walkers that were not
  equilibrated (sections 1-2) and are withdrawn. The tables of the earlier
  summary are kept below for the record.
- An earlier version of this README gave one model time unit as 0.6 ns; the
  ratio was inverted. It is 1.6 ns (above).
- It also said gEDMD on DMC walkers and on MD frames agree "to 1-5%". That
  compared in-sample DMC rates with cross-validated MD rates. Like for like
  (in-sample, uniform start only) it was 3-9%; with the four pooled starts
  and the 257-function basis it is 0-6% (above).
- It also called the max-ent corrected model "the selected model"; it was
  dropped (above).

## Open decision (2026-11-15, decided: option 1, see "Current state")

1. **Correct `U`** by maximum-likelihood fine-tuning (section 6), with gates
   computed by sampling, long MALA populations from several starts, gEDMD
   with the structured basis, and a basis-free cross-check from the walkers'
   own time correlations.
2. Alternatively keep `U` and report the converged spectrum of this model,
   stating that its equilibrium differs from the MD.

## Files

- `sampler.py`, `checks.py`: the exact-trial move and its equivalence checks.
- `run.py`: one population with recordings (`data/runs/NAME.npz`).
- `train_ml.py`: maximum-likelihood training (`data/ml/LABEL/`).
- `md_targets.py`, `observables.py`, `validate_model.py`: MD targets and
  gates (`data/md_targets.json`, `data/validation/LABEL.json`).
- `gedmd.py`, `basis_study.py`: structured Fourier bases and pooled gEDMD
  (`data/basis/LABEL.json`).
- `vac.py`, `vac_run.py`, `md_edmd.py`: time-lagged estimates (walkers and MD).
- `spectrum_report.py`: tables of gEDMD and time-lagged rates.
- `plot_spectrum.py`: eigenvalue and timescale figure (alanine dipeptide style).
- `pcca_structures.py`: PCCA+ groups and the spectrum-structure figure.
- `maxent_correction.py`, `production_runs.sh`: the dropped max-ent model.
- `timestep_runs.sh`: the section-4 populations.
- `finetune_feasibility.py`: section 6.

## Earlier summary (superseded where noted above)

The [archived comparison](../Extras/DecaAlanineOriginalLongerDMC/README.md)
refits gEDMD to the saved MD frames and original DMC walkers. In the
original basis:

| sample | mode 1 | mode 2 | mode 3 | mode 4 |
| --- | ---: | ---: | ---: | ---: |
| MD frames, all runs (50,000) | 1.541 | 2.932 | 3.331 | 4.278 |
| DMC constant, t = 0.056 (paper) | 1.658 | 3.168 | 3.393 | 4.468 |
| DMC constant, pooled snapshots t = 2-5 | 2.085 | 3.124 | 3.876 | 4.387 |

PCCA+ group helicities (paper figure: 1.6, 2.1, 2.1, 7.7) and the plain-DMC
residue-trial failure (414 of 10,000 walkers with descendants at t = 0.025)
are recorded in the archived comparison summary and in
`git show 8b23173^:DecaAlanineResidueTrial/README.md`.
