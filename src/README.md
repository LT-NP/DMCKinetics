# Shared scientific code

This directory contains the DMC sampler and the basis functions, gEDMD
estimators, and numerical utilities used by the model systems.

- `dmc.py` implements diffusion Monte Carlo with optional importance sampling,
  fixed or variable walker populations, and systematic or multinomial resampling.
- `torch_dmc.py` is a Torch version of the fixed-population DMC with
  state-dependent diffusion tensors and periodic coordinates, used by Deca-alanine.
- With a trial wavefunction, both accept or reject each drift-diffusion move with
  the Metropolis-Hastings ratio for `psi_T^2` and branch with the effective time
  step (Toulouse, Assaraf and Umrigar, arXiv:1508.02989, Sec. 2.2). Pass
  `metropolis=False` for the plain Euler move.
- `py_molkin/` provides basis functions, generator approximations, and kinetic models.
- `periodic_fem.py`: periodic P1 finite-element reference spectra of the
  two-angle generator (alanine dipeptide).
- `periodic_gedmd.py`: reversible gEDMD on periodic two-angle samples, and the
  complete periodic Fourier basis.
- `plain_dmc/`: plain branching DMC for two-angle models on the GPU (fused
  Triton step, pooled Fourier-moment gEDMD); used by `long_dmc.py` in both
  alanine folders.

The scripts add this directory to their Python import path relative to their
own location. No package installation or `PYTHONPATH` setting is required.
Model-specific potentials and derivatives live in each system's `potential.py`.

Python dependencies are declared in `../pyproject.toml`. FEM calculations also
need the native packages listed in `../environment-fem.yml`.

## Library credits

The DMC implementation is based on KVN revision `1c08fbb`. `torch_dmc.py` is
a copy of `src/kvn/dmc/torch_dmc.py` at KVN revision `e69dafd`. The Metropolis
step was added here to both files. PyMolkin 0.1.1 is
included at revision `980540fecd3973b3944a429fd0354576f0c80338` and is distributed
under the GPL; see `py_molkin/LICENSE`.
