"""Periodic Hyvarinen score matching of the deca-alanine free energy.

Whole independent MD runs are used for training and validation, so the
selected epoch is not chosen on frames correlated with the training data.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .model import PeriodicEnergy


@dataclass(frozen=True)
class ScoreMatchingConfig:
    """Settings for periodic neural score matching."""

    epochs: int = 30
    steps_per_epoch: int = 500
    batch_size: int = 1024
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-6
    width: int = 256
    depth: int = 4
    harmonic_order: int = 3
    joint_fourier_modes: int = 256
    joint_max_active_coordinates: int = 3
    joint_max_harmonic: int = 2
    fourier_seed: int = 20260831
    laplacian: str = "hutchinson"
    probes: int = 2
    validation_samples: int = 1024
    validation_batch_size: int = 128
    gradient_clip: float = 10.0
    training_noise_std: float = 0.0
    early_stopping_patience: int | None = None
    early_stopping_min_delta: float = 0.0
    seed: int = 20260831


SCORE_MATCHING_CONFIG = ScoreMatchingConfig(
    epochs=25, steps_per_epoch=200, batch_size=512, learning_rate=5.0e-4,
    weight_decay=1.0e-4, width=64, depth=2, harmonic_order=3, joint_fourier_modes=64,
    probes=4, validation_samples=1024, validation_batch_size=128,
    training_noise_std=0.05, early_stopping_patience=5, early_stopping_min_delta=0.05,
)


@dataclass(frozen=True)
class ScoreMatchingTerms:
    """Batch means of the three quantities shown during training."""

    loss: torch.Tensor
    half_gradient_squared: torch.Tensor
    laplacian: torch.Tensor


def score_matching_terms(
    model: nn.Module,
    angles: torch.Tensor,
    *,
    laplacian: str = "hutchinson",
    probes: int = 1,
) -> ScoreMatchingTerms:
    r"""Return ``E[|grad U|^2 / 2 - Laplacian U]`` for one batch.

    ``exact`` differentiates once per coordinate. ``hutchinson`` uses random
    plus-or-minus-one directions.
    """

    x = angles.detach().requires_grad_(True)
    energy = model(x)
    gradient = torch.autograd.grad(energy.sum(), x, create_graph=True)[0]

    method = laplacian.lower()
    if method == "exact":
        trace = torch.zeros(len(x), dtype=x.dtype, device=x.device)
        for coordinate in range(x.shape[1]):
            hessian_row = torch.autograd.grad(
                gradient[:, coordinate].sum(),
                x,
                create_graph=True,
                retain_graph=True,
            )[0]
            trace = trace + hessian_row[:, coordinate]
    elif method == "hutchinson":
        if int(probes) < 1:
            raise ValueError("probes must be at least one.")
        trace = torch.zeros(len(x), dtype=x.dtype, device=x.device)
        for _ in range(int(probes)):
            direction = torch.empty_like(x).bernoulli_(0.5).mul_(2).sub_(1)
            hessian_direction = torch.autograd.grad(
                (gradient * direction).sum(),
                x,
                create_graph=True,
                retain_graph=True,
            )[0]
            trace = trace + (hessian_direction * direction).sum(dim=1)
        trace = trace / int(probes)
    else:
        raise ValueError("laplacian must be 'exact' or 'hutchinson'.")

    gradient_term = 0.5 * gradient.square().sum(dim=1)

    return ScoreMatchingTerms(
        loss=(gradient_term - trace).mean(),
        half_gradient_squared=gradient_term.mean(),
        laplacian=trace.mean(),
    )


def dataset_signature(
    frame_indices: np.ndarray,
    weights: np.ndarray,
    atom_quads: np.ndarray,
    temperature_k: float,
) -> str:
    """Fingerprint the exact ordered coarse dataset used by a checkpoint."""
    digest = hashlib.sha256()
    for array in (frame_indices, weights, atom_quads):
        contiguous = np.ascontiguousarray(array)
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())
    digest.update(np.asarray(temperature_k, dtype=np.float64).tobytes())
    return digest.hexdigest()


def _validated_angles(angles: np.ndarray, *, name: str) -> np.ndarray:
    values = np.asarray(angles, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError(f"{name} must have shape (at least 2, n_angles); got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")
    return values


def exact_score_matching_loss(
    model: PeriodicEnergy,
    angles: np.ndarray,
    *,
    batch_size: int = 128,
) -> float:
    """Evaluate the exact Hyvarinen loss in bounded-memory batches."""
    values = _validated_angles(angles, name="angles")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    parameter = next(model.parameters())
    total = 0.0
    model.eval()
    for start in range(0, len(values), int(batch_size)):
        batch = torch.as_tensor(
            values[start : start + int(batch_size)],
            dtype=parameter.dtype,
            device=parameter.device,
        )
        loss = score_matching_terms(model, batch, laplacian="exact").loss
        total += float(loss.detach()) * len(batch)
    return total / len(values)


def train_score_model(
    train_angles: np.ndarray,
    validation_angles: np.ndarray,
    *,
    config: ScoreMatchingConfig,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> tuple[PeriodicEnergy, list[dict[str, float]]]:
    """Fit ``U`` from angle samples and restore the best validation epoch."""
    settings = config
    train = _validated_angles(train_angles, name="train_angles")
    validation_all = _validated_angles(validation_angles, name="validation_angles")
    if train.shape[1] != validation_all.shape[1]:
        raise ValueError("Training and validation dimensions differ")
    if min(settings.epochs, settings.steps_per_epoch, settings.batch_size) < 1:
        raise ValueError("epochs, steps_per_epoch, and batch_size must be positive")
    if settings.training_noise_std < 0.0:
        raise ValueError("training_noise_std cannot be negative")
    if (
        settings.early_stopping_patience is not None
        and settings.early_stopping_patience < 1
    ):
        raise ValueError("early_stopping_patience must be positive or None")
    if settings.early_stopping_min_delta < 0.0:
        raise ValueError("early_stopping_min_delta cannot be negative")

    run_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    torch.manual_seed(settings.seed)
    generator = torch.Generator(device="cpu").manual_seed(settings.seed)
    train_cpu = torch.as_tensor(train, dtype=torch.float32)

    n_validation = min(int(settings.validation_samples), len(validation_all))
    validation_rows = np.rint(
        np.linspace(0, len(validation_all) - 1, n_validation)
    ).astype(np.int64)
    validation = validation_all[validation_rows]

    model = PeriodicEnergy(
        n_angles=train.shape[1],
        width=settings.width,
        depth=settings.depth,
        harmonic_order=settings.harmonic_order,
        joint_fourier_modes=settings.joint_fourier_modes,
        joint_max_active_coordinates=settings.joint_max_active_coordinates,
        joint_max_harmonic=settings.joint_max_harmonic,
        fourier_seed=settings.fourier_seed,
    )
    model = model.to(run_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )

    history: list[dict[str, float]] = []
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    for epoch in range(1, settings.epochs + 1):
        model.train()
        accumulated = 0.0
        for _ in range(settings.steps_per_epoch):
            rows = torch.randint(
                len(train_cpu), (settings.batch_size,), generator=generator
            )
            batch = train_cpu[rows].to(run_device)
            if settings.training_noise_std > 0.0:
                batch = torch.remainder(
                    batch
                    + settings.training_noise_std * torch.randn_like(batch)
                    + torch.pi,
                    2.0 * torch.pi,
                ) - torch.pi
            optimizer.zero_grad(set_to_none=True)
            terms = score_matching_terms(
                model,
                batch,
                laplacian=settings.laplacian,
                probes=settings.probes,
            )
            terms.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip)
            optimizer.step()
            accumulated += float(terms.loss.detach())

        validation_loss = exact_score_matching_loss(
            model,
            validation,
            batch_size=settings.validation_batch_size,
        )
        record = {
            "epoch": float(epoch),
            "training_loss": accumulated / settings.steps_per_epoch,
            "validation_loss": validation_loss,
        }
        history.append(record)
        if validation_loss < best_loss - settings.early_stopping_min_delta:
            best_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        else:
            epochs_without_improvement += 1
        if verbose:
            print(
                f"epoch {epoch:3d} | train {record['training_loss']: .6f} "
                f"| independent-run validation {validation_loss: .6f}",
                flush=True,
            )
        if (
            settings.early_stopping_patience is not None
            and epochs_without_improvement >= settings.early_stopping_patience
        ):
            if verbose:
                print(
                    "early stopping after "
                    f"{settings.early_stopping_patience} epochs without improvement"
                )
            break

    if best_state is None:
        raise RuntimeError("Score matching did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.selected_epoch = best_epoch
    model.selected_validation_loss = best_loss
    return model, history


def score_checkpoint(
    model: PeriodicEnergy,
    *,
    config: ScoreMatchingConfig,
    history: list[dict[str, float]],
    torsion_labels: Sequence[str],
    dataset_signature: str,
    temperature_k: float,
) -> dict:
    """The score model with the metadata required for safe reuse."""
    return {
        "state_dict": model.state_dict(),
        "model_config": model.configuration(),
        "training_config": vars(config),
        "history": history,
        "selected_epoch": getattr(model, "selected_epoch", None),
        "selected_validation_loss": getattr(model, "selected_validation_loss", None),
        "torsion_labels": list(torsion_labels),
        "dataset_signature": str(dataset_signature),
        "temperature_k": float(temperature_k),
    }
