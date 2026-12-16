"""Fourier angle features and periodic free-energy networks."""

from __future__ import annotations

import numpy as np
import torch

from .neural_nets import NormalizedMLP


def periodic_angle_features_numpy(
    angles: np.ndarray,
    *,
    n_fourier_frequencies: int,
) -> np.ndarray:
    """Encode scalar angles as sine/cosine Fourier features."""

    angle_column = np.asarray(angles, dtype=np.float64).reshape(-1, 1)
    k_max = max(1, int(n_fourier_frequencies))

    columns: list[np.ndarray] = []
    for frequency in range(1, k_max + 1):
        columns.append(np.sin(frequency * angle_column))
        columns.append(np.cos(frequency * angle_column))
    return np.concatenate(columns, axis=1)


def periodic_angle_features_torch(
    angles: torch.Tensor,
    *,
    n_fourier_frequencies: int,
) -> torch.Tensor:
    """Torch version of ``periodic_angle_features_numpy``."""

    angle_column = angles.reshape(-1, 1)
    k_max = max(1, int(n_fourier_frequencies))

    columns: list[torch.Tensor] = []
    for frequency in range(1, k_max + 1):
        frequency_float = float(frequency)
        columns.append(torch.sin(frequency_float * angle_column))
        columns.append(torch.cos(frequency_float * angle_column))
    return torch.cat(columns, dim=1)


class PeriodicOneAngleEnergyMLP(NormalizedMLP):
    """Scalar MLP for a single periodic angular coordinate."""

    def __init__(
        self,
        *,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        width: int,
        depth: int,
        n_fourier_frequencies: int,
        torch_dtype: torch.dtype = torch.float64,
    ) -> None:
        """Initialize a periodic one-angle energy model."""

        self.n_fourier_frequencies = max(1, int(n_fourier_frequencies))
        super().__init__(
            input_dim=2 * self.n_fourier_frequencies,
            width=int(width),
            depth=int(depth),
            feature_mean=feature_mean,
            feature_std=feature_std,
            torch_dtype=torch_dtype,
        )

    def features(self, angles: torch.Tensor) -> torch.Tensor:
        """Return periodic Fourier features for scalar angle inputs."""

        return periodic_angle_features_torch(
            angles,
            n_fourier_frequencies=self.n_fourier_frequencies,
        )


def build_periodic_one_angle_mlp(
    train_angles: np.ndarray,
    *,
    width: int,
    depth: int,
    n_fourier_frequencies: int,
    device: torch.device,
    torch_dtype: torch.dtype = torch.float64,
) -> PeriodicOneAngleEnergyMLP:
    """Build and normalize a ``PeriodicOneAngleEnergyMLP`` from training angles."""

    features = periodic_angle_features_numpy(
        train_angles,
        n_fourier_frequencies=n_fourier_frequencies,
    )

    # Store feature normalization inside the module so training and inference
    # always use the same scaling.
    feature_mean = features.mean(axis=0)
    feature_std = features.std(axis=0) + 1e-6

    model = PeriodicOneAngleEnergyMLP(
        width=int(width),
        depth=int(depth),
        n_fourier_frequencies=int(n_fourier_frequencies),
        feature_mean=feature_mean,
        feature_std=feature_std,
        torch_dtype=torch_dtype,
    )
    return model.to(device)
