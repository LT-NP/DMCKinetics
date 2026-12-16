"""Energy network A(phi, psi) on normalized Fourier angle features."""

import numpy as np
import torch
from torch import nn


def fourier_features(x, n_frequencies):
    """Return sin and cos of k*phi and k*psi for k = 1..n_frequencies."""
    phi, psi = x[:, 0:1], x[:, 1:2]
    if isinstance(x, torch.Tensor):
        columns = []
        for k in range(1, n_frequencies + 1):
            kf = float(k)
            columns.extend([torch.sin(kf * phi), torch.cos(kf * phi),
                            torch.sin(kf * psi), torch.cos(kf * psi)])
        return torch.cat(columns, dim=1)
    columns = []
    for k in range(1, n_frequencies + 1):
        columns.extend([np.sin(k * phi), np.cos(k * phi),
                        np.sin(k * psi), np.cos(k * psi)])
    return np.concatenate(columns, axis=1)


class EnergyMLP(nn.Module):
    """SiLU network mapping normalized angle features to one energy value."""

    def __init__(self, *, width, depth, n_fourier_frequencies, feature_mean,
                 feature_std, dtype=torch.float32):
        super().__init__()
        self.feature_mode = "fourier"
        self.n_fourier_frequencies = int(n_fourier_frequencies)
        self.register_buffer("feature_mean", torch.as_tensor(feature_mean, dtype=dtype))
        self.register_buffer("feature_std", torch.as_tensor(feature_std, dtype=dtype))
        layers = []
        in_dim = 4 * self.n_fourier_frequencies
        for _ in range(int(depth)):
            layers += [nn.Linear(in_dim, int(width)), nn.SiLU()]
            in_dim = int(width)
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        features = fourier_features(x, self.n_fourier_frequencies)
        return self.net((features - self.feature_mean) / self.feature_std)


def load_energy_model(path, device):
    """Load a saved energy network in evaluation mode."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    dtype = torch.float64 if "float64" in str(checkpoint.get("torch_dtype", "")) else torch.float32
    model = EnergyMLP(
        width=int(checkpoint["config"]["width"]),
        depth=int(checkpoint["config"]["depth"]),
        n_fourier_frequencies=int(checkpoint["n_fourier_frequencies"]),
        feature_mean=np.asarray(checkpoint["feature_mean"], dtype=float),
        feature_std=np.asarray(checkpoint["feature_std"], dtype=float),
        dtype=dtype,
    ).to(device=device, dtype=dtype)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model
