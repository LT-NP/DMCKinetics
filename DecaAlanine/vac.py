"""Time-lagged (VAC / reversible EDMD) rates from walker trajectories.

The exact-trial walkers never branch, so each one is a trajectory of the
drift-diffusion process whose generator gEDMD estimates. For a basis f and a
lag tau, the reversible estimator solves ``C(tau) v = mu C(0) v`` with

    C(0)   = E[f(z_t) f(z_t)^T]     (averaged over both ends of each pair),
    C(tau) = E[f(z_t) f(z_{t+tau})^T + f(z_{t+tau}) f(z_t)^T] / 2,

on mean-free functions, and reports ``-log(mu) / tau``. Like gEDMD rates,
these are upper bounds on the true rates for any basis, but unlike gEDMD they
approach the true rate as tau grows (faster components decay out of the
estimate). Agreement of the two at a fixed basis therefore measures how far
gEDMD is from basis convergence.
"""

import numpy as np
import torch
from scipy.linalg import eigh


def features(z, k):
    phase = z @ k.T
    return torch.cat((torch.cos(phase), torch.sin(phase)), 1)


class LaggedAccumulator:
    def __init__(self, frequencies, lags, *, device="cuda"):
        self.k = torch.as_tensor(frequencies, dtype=torch.float32, device=device)
        self.lags = list(lags)
        size = 2 * len(frequencies)
        self.device = device
        self.sum = {lag: torch.zeros(size, dtype=torch.float64, device=device) for lag in self.lags}
        self.c0 = {lag: torch.zeros((size, size), dtype=torch.float64, device=device) for lag in self.lags}
        self.ct = {lag: torch.zeros((size, size), dtype=torch.float64, device=device) for lag in self.lags}
        self.count = {lag: 0 for lag in self.lags}

    def add(self, trajectory, *, batch=4000):
        """``trajectory``: (records, walkers, 16); lags are in records."""
        trajectory = torch.as_tensor(trajectory, dtype=torch.float32)
        for start in range(0, trajectory.shape[1], batch):
            block = trajectory[:, start:start + batch].to(self.device)
            values = features(block.reshape(-1, block.shape[-1]), self.k).reshape(*block.shape[:2], -1)
            for lag in self.lags:
                if lag >= len(values):
                    continue
                x = values[:-lag].reshape(-1, values.shape[-1])
                y = values[lag:].reshape(-1, values.shape[-1])
                self.sum[lag] += (x.sum(0) + y.sum(0)).double()
                self.c0[lag] += (0.5 * (x.T @ x + y.T @ y)).double()
                cross = (x.T @ y).double()
                self.ct[lag] += 0.5 * (cross + cross.T)
                self.count[lag] += len(x)

    def add_pair(self, start, end, lag):
        """Add the walkers at t (``start``) and at t + lag records (``end``)."""
        x = features(torch.as_tensor(start, dtype=torch.float32, device=self.device), self.k)
        y = features(torch.as_tensor(end, dtype=torch.float32, device=self.device), self.k)
        self.sum[lag] += (x.sum(0) + y.sum(0)).double()
        self.c0[lag] += (0.5 * (x.T @ x + y.T @ y)).double()
        cross = (x.T @ y).double()
        self.ct[lag] += 0.5 * (cross + cross.T)
        self.count[lag] += len(x)

    def rates(self, lag, time_per_record, *, cutoff=1e-6, n_modes=8):
        n = self.count[lag]
        mean = (self.sum[lag] / (2 * n)).cpu().numpy()
        c0 = self.c0[lag].cpu().numpy() / n - np.outer(mean, mean)
        ct = self.ct[lag].cpu().numpy() / n - np.outer(mean, mean)
        values, vectors = eigh(c0)
        keep = values > cutoff * values[-1]
        w = vectors[:, keep] / np.sqrt(values[keep])
        mu = eigh(w.T @ ct @ w, eigvals_only=True)[::-1][:n_modes]
        tau = lag * time_per_record
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(mu > 0, -np.log(mu) / tau, np.nan)
