"""Shared deca-alanine data and simulation settings."""

from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
MD_DIR = DATA_DIR / "md"
ORIGINAL_DIR = DATA_DIR / "original"

TEMPERATURE_K = 300.0
RUN_SPLIT = {"train": (0, 1, 2, 3, 4), "validation": (5, 6), "test": (7,)}
RENDER_CONFIG = {"size": (1600, 2000), "rotate_z": -90, "zoom": 1.4, "cpu_threads": 4, "timeout": 300}

DMC_CONFIG = {
    "n_walkers": 10_000, "n_steps": 4_000, "time_step_normalized": 5.0e-4,
    "seed": 20260831, "trace_probes": 4, "energy_batch_size": 128,
}


def load_npz(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}
