from __future__ import annotations

from typing import Optional

import numpy as np


def reflect_in_box(x: np.ndarray, L: float) -> np.ndarray:
    """Reflect coordinates into [-L, L] (component-wise) to avoid runaway walkers."""
    x = np.where(x > L, 2 * L - x, x)
    x = np.where(x < -L, -2 * L - x, x)
    return x


def equilibrate_boltzmann_overdamped(
    md,
    x0: np.ndarray,
    *,
    dt: float,
    n_steps: int,
    beta: Optional[float] = None,
    box_L: Optional[float] = None,
    grad_clip: Optional[float] = None,
    seed: Optional[int] = None,
    thin: int = 1,
    burn_in: int = 0,
    return_chain: bool = False,
):
    """Approximate samples from π(x) ∝ exp(-β F(x)) by simulating overdamped Langevin:"""
    beta = float(md.beta if beta is None else beta)
    x = np.array(x0, dtype=float, copy=True)
    rng = np.random.default_rng(seed)

    noise_scale = np.sqrt(2.0 * dt / beta)
    chain = [] if return_chain else None

    for k in range(n_steps):
        gradF = np.asarray(md._md_gradient(x), dtype=float)

        if grad_clip is not None:
            norms = np.linalg.norm(gradF, axis=1, keepdims=True) + 1e-12
            factor = np.minimum(1.0, float(grad_clip) / norms)
            gradF = gradF * factor

        x += -dt * gradF + noise_scale * rng.normal(size=x.shape)

        if box_L is not None:
            x = reflect_in_box(x, float(box_L))

        if return_chain and k >= burn_in and ((k - burn_in) % thin == 0):
            chain.append(x.copy())

    if return_chain:
        return x, np.stack(chain, axis=0) if chain else np.empty((0,) + x.shape)

    return x
