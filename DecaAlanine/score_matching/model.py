"""Periodic neural free energy U = beta A on the 16 backbone torsions."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def sparse_integer_frequencies(
    n_modes: int,
    n_angles: int,
    *,
    min_active_coordinates: int = 1,
    max_active_coordinates: int = 3,
    max_harmonic: int = 2,
    identify_sign_pairs: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Draw unique nonzero integer frequencies with sparse coordinate support.

    If ``identify_sign_pairs`` is true, ``k`` and ``-k`` count as the same
    mode.  This avoids duplicate model features when both cosine and sine are
    included for every frequency.
    """

    n_modes = int(n_modes)
    n_angles = int(n_angles)
    min_active_coordinates = int(min_active_coordinates)
    max_active_coordinates = int(max_active_coordinates)
    max_harmonic = int(max_harmonic)
    if n_modes < 0:
        raise ValueError("n_modes cannot be negative.")
    if n_angles < 1:
        raise ValueError("n_angles must be positive.")
    if not 1 <= min_active_coordinates <= max_active_coordinates <= n_angles:
        raise ValueError(
            "active-coordinate bounds must satisfy "
            "1 <= minimum <= maximum <= n_angles."
        )
    if max_harmonic < 1:
        raise ValueError("max_harmonic must be positive.")
    if n_modes == 0:
        return np.empty((0, n_angles), dtype=np.int64)

    rng = np.random.default_rng(int(seed))
    modes: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    max_attempts = max(10_000, 100 * n_modes)
    for _ in range(max_attempts):
        active = int(
            rng.integers(min_active_coordinates, max_active_coordinates + 1)
        )
        support = rng.choice(n_angles, size=active, replace=False)
        magnitudes = rng.integers(1, max_harmonic + 1, size=active)
        signs = rng.choice(np.array([-1, 1], dtype=np.int64), size=active)
        mode = np.zeros(n_angles, dtype=np.int64)
        mode[support] = magnitudes * signs
        if identify_sign_pairs:
            first_nonzero = int(np.flatnonzero(mode)[0])
            if mode[first_nonzero] < 0:
                mode = -mode
        key = tuple(int(value) for value in mode)
        if key in seen:
            continue
        seen.add(key)
        modes.append(mode)
        if len(modes) == n_modes:
            break
    if len(modes) != n_modes:
        raise ValueError(
            "Could not draw the requested number of unique modes; increase "
            "the active-coordinate range or max_harmonic."
        )
    return np.stack(modes)


def periodic_features(
    angles: torch.Tensor,
    *,
    harmonic_order: int = 1,
    joint_frequencies: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return sine/cosine features that are periodic in every angle."""

    if angles.ndim != 2:
        raise ValueError(f"Expected shape (batch, angles), got {angles.shape}.")
    if int(harmonic_order) < 1:
        raise ValueError("harmonic_order must be positive.")

    harmonics = torch.arange(
        1, int(harmonic_order) + 1, dtype=angles.dtype, device=angles.device
    )
    arguments = angles[:, :, None] * harmonics
    features = [
        torch.stack((arguments.cos(), arguments.sin()), dim=-1).flatten(1)
    ]

    if joint_frequencies is not None and joint_frequencies.numel():
        if joint_frequencies.shape[1:] != (angles.shape[1],):
            raise ValueError(
                "joint_frequencies must have shape (modes, angle_dimension)."
            )
        joint_arguments = angles @ joint_frequencies.T
        features.append(
            torch.stack((joint_arguments.cos(), joint_arguments.sin()), dim=-1)
            .flatten(1)
        )
    return torch.cat(features, dim=1)


class PeriodicEnergy(nn.Module):
    """Neural model of the dimensionless free energy ``U = beta A``."""

    def __init__(
        self,
        n_angles: int = 18,
        *,
        width: int = 128,
        depth: int = 4,
        harmonic_order: int = 1,
        joint_fourier_modes: int = 0,
        joint_max_active_coordinates: int = 3,
        joint_max_harmonic: int = 2,
        fourier_seed: int = 0,
    ) -> None:
        super().__init__()
        self.n_angles = int(n_angles)
        self.width = int(width)
        self.depth = int(depth)
        self.harmonic_order = int(harmonic_order)
        self.joint_fourier_modes = int(joint_fourier_modes)
        self.joint_max_active_coordinates = int(joint_max_active_coordinates)
        self.joint_max_harmonic = int(joint_max_harmonic)
        self.fourier_seed = int(fourier_seed)

        if min(self.n_angles, self.width, self.depth, self.harmonic_order) < 1:
            raise ValueError("n_angles, width, depth, and harmonic_order must be positive.")
        if self.joint_fourier_modes < 0:
            raise ValueError("joint_fourier_modes cannot be negative.")
        if self.joint_max_harmonic < 1:
            raise ValueError("joint_max_harmonic must be positive.")
        if self.joint_fourier_modes and not (
            2 <= self.joint_max_active_coordinates <= self.n_angles
        ):
            raise ValueError(
                "joint_max_active_coordinates must lie between 2 and n_angles."
            )

        frequencies = np.empty((0, self.n_angles), dtype=np.int64)
        if self.joint_fourier_modes:
            frequencies = sparse_integer_frequencies(
                self.joint_fourier_modes,
                self.n_angles,
                min_active_coordinates=2,
                max_active_coordinates=self.joint_max_active_coordinates,
                max_harmonic=self.joint_max_harmonic,
                identify_sign_pairs=True,
                seed=self.fourier_seed,
            )
        self.register_buffer(
            "joint_frequencies",
            torch.as_tensor(frequencies, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("energy_offset", torch.zeros(()))

        input_size = 2 * (
            self.n_angles * self.harmonic_order + self.joint_fourier_modes
        )
        layers: list[nn.Module] = []
        for _ in range(self.depth):
            layers += [nn.Linear(input_size, self.width), nn.SiLU()]
            input_size = self.width
        layers.append(nn.Linear(input_size, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        if angles.ndim != 2 or angles.shape[1] != self.n_angles:
            raise ValueError(
                f"Expected shape (batch, {self.n_angles}), got {tuple(angles.shape)}."
            )
        features = periodic_features(
            angles,
            harmonic_order=self.harmonic_order,
            joint_frequencies=self.joint_frequencies,
        )
        return self.network(features).squeeze(-1) - self.energy_offset

    def configuration(self) -> dict[str, int]:
        """Return the constructor arguments needed to reload the model."""

        return {
            "n_angles": self.n_angles,
            "width": self.width,
            "depth": self.depth,
            "harmonic_order": self.harmonic_order,
            "joint_fourier_modes": self.joint_fourier_modes,
            "joint_max_active_coordinates": self.joint_max_active_coordinates,
            "joint_max_harmonic": self.joint_max_harmonic,
            "fourier_seed": self.fourier_seed,
        }


def load_energy_model(path, device):
    """Load a score checkpoint and reconstruct its periodic energy model."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = PeriodicEnergy(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
