"""Constant diffusion tensors for reference calculations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConstantDiffusion:
    """A positive-definite tensor with no position dependence."""

    tensor: np.ndarray

    def __post_init__(self) -> None:
        tensor = np.asarray(self.tensor, dtype=float)
        if tensor.shape != (2, 2):
            raise ValueError(f"tensor must have shape (2, 2), got {tensor.shape}")
        tensor = 0.5 * (tensor + tensor.T)
        minimum_eigenvalue = float(np.min(np.linalg.eigvalsh(tensor)))
        if not np.isfinite(tensor).all() or minimum_eigenvalue <= 0.0:
            raise ValueError("tensor must be finite and positive definite")
        object.__setattr__(self, "tensor", tensor.copy())

    @classmethod
    def isotropic(cls, scale: float = 1.0) -> "ConstantDiffusion":
        """Construct ``scale * I`` in the two-angle coordinate space."""
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("scale must be finite and positive")
        return cls(float(scale) * np.eye(2))

    @staticmethod
    def _points(points: np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=float)
        if values.ndim != 2 or values.shape[1] != 2:
            raise ValueError(f"points must have shape (number, 2), got {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError("points must be finite")
        return values

    def predict(self, points: np.ndarray) -> np.ndarray:
        """Return the same tensor at every supplied angle pair."""
        values = self._points(points)
        return np.broadcast_to(self.tensor, (len(values), 2, 2)).copy()

    def gradient(self, points: np.ndarray) -> np.ndarray:
        """Return the identically zero tensor derivative."""
        values = self._points(points)
        return np.zeros((len(values), 2, 2, 2), dtype=float)
