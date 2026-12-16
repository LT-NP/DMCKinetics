"""Empirically optimal full constant tensor a0 from the MetaD configurations."""

import hashlib
import json
from pathlib import Path

import numpy as np

DIRECTORY = Path(__file__).resolve().parent

def load_metadynamics_a0(*, projection=None, stride=10, batch_size=8192, refresh=False):
    """Minimize the unweighted empirical constant-tensor loss on MetaD frames."""
    digest = hashlib.sha256(json.dumps(dict(stride=stride), sort_keys=True).encode())
    for name in ('ala2_meta.xtc', 'Input/ala2_newbox.gro', 'COLVAR_REWEIGHT'):
        with (DIRECTORY / 'data/raw' / name).open('rb') as handle:
            for block in iter(lambda: handle.read(1024*1024), b''):
                digest.update(block)
    signature = digest.hexdigest()
    output = DIRECTORY / 'data/constant_diffusion_a0.npz'
    if output.exists() and not refresh:
        with np.load(output, allow_pickle=False) as saved:
            if str(saved['source_sha256']) == signature:
                return saved['tensor']
    if projection is None:
        from .loading import load_metadynamics_run
        from .projection import load_metadynamics_projection
        run = load_metadynamics_run(DIRECTORY / 'data/raw')
        projection = load_metadynamics_projection(DIRECTORY / 'data/raw', run.colvar,
                                                  stride=stride, batch_size=batch_size)
    assert projection.stride == stride
    tensors = projection.diffusion_samples
    tensor = tensors.mean(axis=0)
    np.testing.assert_allclose(tensor, tensor.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(tensor)) > 0
    np.savez_compressed(output, tensor=tensor, frame_count=len(tensors), stride=stride,
        source_sha256=signature, source='data/raw/ala2_meta.xtc',
        definition='unweighted MetaD sample mean of J M^-1 J^T',
        mean_squared_local_norm=np.mean(np.sum(tensors*tensors, axis=(1, 2))))
    return tensor


def prepare_constant_reference(data, tensor):
    """Cache FEM for this constant tensor on the MetaD free-energy model."""
    source = json.loads(str(data['config']))
    settings = dict(beta=source['shared']['quantum_beta'], **source['shared']['fem'])
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    digest.update(np.ascontiguousarray(data['energy_coefficients']).tobytes())
    digest.update(np.ascontiguousarray(tensor).tobytes())
    signature = digest.hexdigest()
    output = DIRECTORY / 'data/constant_diffusion_fem.npz'
    if output.exists():
        with np.load(output, allow_pickle=False) as saved:
            if str(saved['signature']) == signature:
                return {key: saved[key] for key in saved.files if key != 'signature'}
    from .constant import ConstantDiffusion
    from .energy import PeriodicFourierEnergy
    from periodic_fem import estimate_periodic_fem_spectrum
    model = ConstantDiffusion(tensor)
    energy = PeriodicFourierEnergy(order=source['energy']['order'])
    energy.coefficients = data['energy_coefficients']
    arrays = {}
    rates = []
    for mesh in settings['mesh_sizes']:
        ref = estimate_periodic_fem_spectrum(energy, model, beta=settings['beta'], diffusion_scale=1.,
            mesh_size=mesh, n_modes=settings['n_modes'], eigen_tolerance=settings['eigen_tolerance'])
        assert np.max(ref.diagnostics.eigenpair_residuals) < 1e-7
        assert ref.diagnostics.constant_mode_defect < 1e-10
        rates.append(ref.normalized_eigenvalues)
        arrays[f'constant_fem_residuals_{mesh}'] = ref.diagnostics.eigenpair_residuals
        arrays[f'constant_fem_constant_defect_{mesh}'] = ref.diagnostics.constant_mode_defect
    arrays['constant_fem_rates'] = rates[-1]
    arrays['constant_fem_timescales'] = ref.normalized_timescales
    arrays['constant_fem_refinement'] = np.abs(rates[-1][1:]/rates[-2][1:]-1)
    np.savez_compressed(output, signature=signature, **arrays)
    return arrays
