"""Plain branching DMC for two-angle models on the GPU, with pooled gEDMD.

- ``run.py``: the run loop (``run_plain_dmc``).
- ``kernels.py``: fused Triton move/branch/resample step.
- ``spline.py``: fused periodic cubic B-spline field evaluation.
- ``moments.py`` / ``pooled.py``: reversible gEDMD sums over pooled snapshots.
- ``fields.py``: field tables and equilibrium targets from a model context.
- ``plots.py``: basin-relaxation and spectrum figure.
"""
