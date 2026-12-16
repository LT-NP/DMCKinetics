"""Cubic interpolation of scalar and tensor fields on a periodic angle grid."""

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter


class PeriodicCubicInterpolator:
    """Periodic cubic B-splines on (psi, phi), preserving trailing axes.

    The grid excludes its duplicate endpoint. Each scalar component is
    prefiltered once with ``grid-wrap``; evaluation uses the same boundary
    convention and disables repeated prefiltering. Tensor component axes
    are never treated as spatial interpolation axes.
    """

    def __init__(self, values, *, lower=-np.pi, period=2*np.pi):
        self.values = np.array(values, dtype=np.float64, copy=True)
        if self.values.ndim < 2 or self.values.shape[0] != self.values.shape[1]:
            raise ValueError("Field must have equal leading (psi, phi) grid axes")
        if self.values.shape[0] < 4 or not np.isfinite(self.values).all():
            raise ValueError("Field needs at least four grid points and finite values")
        if not np.isfinite(lower) or not np.isfinite(period) or period <= 0:
            raise ValueError("Bounds must be finite with a positive period")
        self.size = self.values.shape[0]
        self.lower, self.period = float(lower), float(period)
        self.trailing_shape = self.values.shape[2:]
        components = self.values.reshape(self.size, self.size, -1)
        self.coefficients = tuple(
            spline_filter(components[..., i], order=3, mode="grid-wrap")
            for i in range(components.shape[-1])
        )

    def __call__(self, points):
        z = np.asarray(points, dtype=np.float64)
        if z.ndim != 2 or z.shape[1] != 2 or not np.isfinite(z).all():
            raise ValueError("Points must be a finite array of shape (n, 2)")
        coordinates = ((z - self.lower) % self.period) * (self.size/self.period)
        coordinates = coordinates[:, ::-1].T  # (psi, phi) array order
        values = np.column_stack([
            map_coordinates(c, coordinates, order=3, mode="grid-wrap", prefilter=False)
            for c in self.coefficients
        ])
        return values.reshape((len(z),) + self.trailing_shape)
