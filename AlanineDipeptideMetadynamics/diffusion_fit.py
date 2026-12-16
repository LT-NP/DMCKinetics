"""Fit the Fourier diffusion model to a binned tensor.

This module joins the gridded estimate to the Fourier model and calculates a
few simple fit checks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .estimates import DiffusionGrid

from .diffusion import PeriodicFourierDiffusion


COMPONENT_INDICES = ((0, 0), (0, 1), (1, 1))
COMPONENT_LABELS = (
    r"$a_{\phi\phi}$",
    r"$a_{\phi\psi}$",
    r"$a_{\psi\psi}$",
)


@dataclass(frozen=True)
class FourierDiffusionFit:
    """The fitted tensor and simple checks of its quality.

    The residual is fitted minus binned. ``rmse`` contains one value for each
    unique tensor component.
    """

    model: PeriodicFourierDiffusion
    tensor: np.ndarray
    residual: np.ndarray
    rmse: np.ndarray
    smallest_eigenvalue: np.ndarray


def fit_fourier_diffusion(
    grid: DiffusionGrid,
    *,
    order: int = 6,
    ridge: float = 1.0e-5,
) -> FourierDiffusionFit:
    """Fit a smooth periodic tensor to the supported grid bins.

    Bin counts are used as weights, so bins containing more frames have more
    influence. ``ridge`` gently limits large Fourier coefficients.
    """
    flat_tensor = grid.tensor.reshape(-1, 2, 2)
    flat_support = grid.support.ravel()
    weights = grid.counts.ravel()[flat_support]

    model = PeriodicFourierDiffusion(order=order, ridge=ridge).fit(
        grid.points[flat_support],
        flat_tensor[flat_support],
        sample_weight=weights,
    )
    fitted = model.predict(grid.points).reshape(grid.tensor.shape)
    residual = fitted - grid.tensor

    normalized_weights = weights.astype(float)
    normalized_weights /= normalized_weights.sum()
    rmse = []
    for i, j in COMPONENT_INDICES:
        error = residual[..., i, j][grid.support]
        rmse.append(np.sqrt(np.sum(normalized_weights * error**2)))

    return FourierDiffusionFit(
        model=model,
        tensor=fitted,
        residual=residual,
        rmse=np.asarray(rmse),
        smallest_eigenvalue=np.linalg.eigvalsh(fitted)[..., 0],
    )
