"""FEM references for the alanine model (fitted tensor) and the spectrum-with-FEM plot."""

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from AlanineDipeptide.compute_data import load_trajectory
from AlanineDipeptide.diffusion import estimate_diffusion, fit_fourier_diffusion
from AlanineDipeptide.force_matching.model import load_energy_model
from AlanineDipeptide.plot_figures import (
    CONSTANT_LABEL, TENSOR_LABEL, COMBINED_SPECTRUM_TITLE_SIZE,
    COMBINED_SPECTRUM_AXIS_LABEL_SIZE, COMBINED_SPECTRUM_TICK_LABEL_SIZE,
)
from periodic_fem import estimate_periodic_fem_spectrum

DIRECTORY = Path(__file__).resolve().parent
FEM_MESHES = (48, 72)
FEM_TOLERANCE = 1e-9
FIGURE_SIZE = (12.8, 6.0)
LEGEND_SIZE = 15
LEGEND_POSITIONS = (0.72, 0.25)


def prepare_reference(directory, results, *, refresh=False):
    """Use the saved neural energy and exactly the original diffusion fit."""
    settings = json.loads(str(results['settings']))
    digest = hashlib.sha256(json.dumps(dict(settings=settings, meshes=FEM_MESHES,
                                          tolerance=FEM_TOLERANCE), sort_keys=True).encode())
    for name in ('energy_model.pt', 'trajectory.npz'):
        with (directory / name).open('rb') as handle:
            for block in iter(lambda: handle.read(1024*1024), b''):
                digest.update(block)
    signature = digest.hexdigest()
    output = directory / 'fem_spectrum_comparison.npz'
    if output.exists() and not refresh:
        with np.load(output, allow_pickle=False) as cached:
            if str(cached['signature']) == signature:
                return dict(cached)
    angles, tensors = load_trajectory(directory / 'trajectory.npz')
    grid = estimate_diffusion(*angles, tensors, bins=settings['grid_bins'])
    diffusion = fit_fourier_diffusion(grid, **settings['diffusion'])
    energy = load_energy_model(directory / 'energy_model.pt', torch.device('cpu'))
    references = []
    saved = dict(signature=signature, meshes=FEM_MESHES)
    for mesh in FEM_MESHES:
        print(f'Computing fitted-tensor FEM reference on {mesh} x {mesh} mesh.', flush=True)
        ref = estimate_periodic_fem_spectrum(energy, diffusion,
            beta=settings['quantum_beta'], diffusion_scale=1., mesh_size=mesh,
            n_modes=len(results['tensor_rates']), eigen_tolerance=FEM_TOLERANCE)
        assert np.max(ref.diagnostics.eigenpair_residuals) < 1e-7
        assert ref.diagnostics.constant_mode_defect < 1e-10
        references.append(ref.normalized_eigenvalues)
        saved[f'residuals_{mesh}'] = ref.diagnostics.eigenpair_residuals
        saved[f'constant_defect_{mesh}'] = ref.diagnostics.constant_mode_defect
    saved['rates'] = references[-1]
    saved['refinement'] = np.abs(references[-1][1:]/references[-2][1:]-1)
    np.savez_compressed(output, **saved)
    print(f'Maximum FEM refinement change: {np.max(saved["refinement"]):.2%}', flush=True)
    return saved


def plot(results, reference, output):
    """Keep the saved usual-alanine curves and add a black fitted-tensor FEM."""
    modes = np.arange(1, len(results['tensor_rates']))
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout='constrained')
    ax_time = ax.twinx()
    ax.set_yscale('symlog', linthresh=1e-5)
    ax_time.set_yscale('log')
    for rates, label, rate_color, time_color, style in (
        (reference['rates'], 'FEM', 'black', 'black', 's--'),
        (results['constant_rates'], CONSTANT_LABEL, 'tab:blue', 'tab:orange', 's--'),
        (results['tensor_rates'], TENSOR_LABEL, 'tab:green', 'tab:red', 'o-'),
    ):
        ax.plot(modes, rates[1:], style, color=rate_color, lw=2, label=label)
        positive = rates[1:] > 1e-12
        ax_time.plot(modes[positive], 1/rates[1:][positive], style,
                     color=time_color, lw=1.8, label=label)
    ax.set(title='Eigenvalues and timescales', xlabel=r'mode index $j$',
           ylabel=r'generator eigenvalue $\lambda_j$', xticks=modes,
           xlim=(0.7, modes[-1]+0.7*(modes[-1]-modes[0])))
    ax_time.set_ylabel(r'relaxation time $1/\lambda_j$')
    ax.title.set_size(COMBINED_SPECTRUM_TITLE_SIZE)
    for axis in (ax, ax_time):
        axis.xaxis.label.set_size(COMBINED_SPECTRUM_AXIS_LABEL_SIZE)
        axis.yaxis.label.set_size(COMBINED_SPECTRUM_AXIS_LABEL_SIZE)
        axis.tick_params(which='both', labelsize=COMBINED_SPECTRUM_TICK_LABEL_SIZE)
    ax.grid(alpha=.25)
    for axis, title, y in zip((ax, ax_time), ('Eigenvalues', 'Timescales'), LEGEND_POSITIONS):
        legend = axis.legend(title=title, loc='center right', bbox_to_anchor=(.99, y),
                             frameon=False, fontsize=LEGEND_SIZE, title_fontsize=LEGEND_SIZE)
        plt.setp([legend.get_title(), *legend.get_texts()], alpha=.75)
    fig.savefig(output, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {output}')

