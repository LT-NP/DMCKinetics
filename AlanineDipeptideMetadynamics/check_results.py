"""Check the local numerical results and an analytic Fourier example."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from AlanineDipeptideMetadynamics.energy import PeriodicFourierEnergy


def main():
    axis = np.linspace(-np.pi, np.pi, 11, endpoint=False)
    phi, psi = np.meshgrid(axis, axis)
    z = np.column_stack([phi.ravel(), psi.ravel()])
    values = np.sin(z[:, 0]) + 0.3*np.cos(z[:, 0]-z[:, 1])
    gradient = np.column_stack([np.cos(z[:, 0])-0.3*np.sin(z[:, 0]-z[:, 1]),
                                0.3*np.sin(z[:, 0]-z[:, 1])])
    model = PeriodicFourierEnergy(order=2, ridge=1e-12, gradient_weight=0.1).fit(
        z, values, gradients=gradient)
    np.testing.assert_allclose(model.predict(z), values, atol=2e-11)
    np.testing.assert_allclose(model.gradient(z), gradient, atol=3e-11)
    np.testing.assert_allclose(model.predict(z+[2*np.pi, -2*np.pi]), values, atol=2e-11)
    hessian = np.empty((len(z), 2, 2))
    for coordinate in range(2):
        step = np.zeros_like(z)
        step[:, coordinate] = 1e-5
        hessian[:, :, coordinate] = (model.gradient(z+step)-model.gradient(z-step))/2e-5
    np.testing.assert_allclose(model.hessian(z), hessian, atol=2e-10)

    with np.load(Path(__file__).resolve().parent / 'data/results.npz', allow_pickle=False) as d:
        assert d['fes'].shape == (89, 89)
        assert d['snapshots'].shape == (10, 89, 89)
        assert d['walkers'].shape == (5000, 2)
        assert len(d['reference_energy']) == 4000
        assert np.max(d['angle_rmse']) < 0.02
        assert np.all((d['walkers'] >= -np.pi) & (d['walkers'] < np.pi))
        assert np.min(np.linalg.eigvalsh(d['diffusion_fitted'])) > 0
        np.testing.assert_allclose(d['snapshots'][-1], d['fes'])
        for label in ['tensor', 'constant']:
            assert np.isfinite(d[f'{label}_rates']).all()
            assert np.all(d[f'{label}_rates'][1:] > 0)
            for mesh in [48, 72]:
                assert np.max(d[f'{label}_fem_residuals_{mesh}']) < 1e-7
                assert d[f'{label}_fem_constant_defect_{mesh}'] < 1e-10
            change = np.max(d[f'{label}_fem_refinement'])
            print(f'{label}: FEM refinement max change {change:.2%}; ESS {d[f"{label}_ess"]:.1f}')
    print('Fourier derivative, periodicity, trajectory alignment, tensor, and FEM checks passed.')


if __name__ == '__main__':
    main()
