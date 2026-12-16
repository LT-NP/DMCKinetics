"""Normalized neural networks for scalar free energies."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def count_parameters(model: nn.Module) -> int:
    """Return the total number of parameters registered on ``model``."""

    return int(sum(parameter.numel() for parameter in model.parameters()))


class NormalizedMLP(nn.Module):
    """Feed-forward scalar network with fixed feature normalization."""

    def __init__(
        self,
        *,
        input_dim: int,
        width: int,
        depth: int,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        torch_dtype: torch.dtype,
        activation: type[nn.Module] = nn.SiLU,
    ) -> None:
        """Initialize a normalized-feature MLP."""

        super().__init__()
        if int(depth) < 1:
            raise ValueError("depth must be >= 1")
        if int(input_dim) < 1:
            raise ValueError("input_dim must be >= 1")

        mean = torch.as_tensor(feature_mean, dtype=torch_dtype).reshape(-1)
        std = torch.as_tensor(feature_std, dtype=torch_dtype).reshape(-1)
        if mean.numel() != int(input_dim) or std.numel() != int(input_dim):
            raise ValueError(
                "feature_mean and feature_std must both have length input_dim "
                f"({input_dim}); got {mean.numel()} and {std.numel()}."
            )

        # Small clamping protects against accidental zero-variance feature
        # columns while preserving caller-provided scaling in ordinary cases.
        safe_std = torch.clamp(std, min=torch.finfo(torch_dtype).eps)
        self.register_buffer("feature_mean", mean)
        self.register_buffer("feature_std", safe_std)

        layers: list[nn.Module] = []
        in_dim = int(input_dim)
        for _ in range(int(depth)):
            layers.append(nn.Linear(in_dim, int(width)))
            layers.append(activation())
            in_dim = int(width)
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers).to(dtype=torch_dtype)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Return feature vectors for ``x``."""

        if x.ndim != 2:
            raise ValueError(f"Expected a 2D feature matrix, got shape {tuple(x.shape)}.")
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate scalar network outputs for a batch of inputs."""

        z = (self.features(x) - self.feature_mean) / self.feature_std
        return self.net(z)
