"""Train scalar free-energy models from force labels."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class ScalarForceMatchingData:
    """Coordinate samples and target force labels."""

    coordinates: np.ndarray
    target_forces: np.ndarray
    sample_weights: np.ndarray | None = None


@dataclass(frozen=True)
class ScalarForceMatchingSplit:
    """Train/validation arrays for scalar force matching."""

    train_coordinates: np.ndarray
    train_forces: np.ndarray
    train_weights: np.ndarray
    validation_coordinates: np.ndarray
    validation_forces: np.ndarray
    validation_weights: np.ndarray


@dataclass(frozen=True)
class ScalarForceMatchingTrainingConfig:
    """Training hyperparameters shared by scalar force-matching experiments."""

    epochs: int = 180
    batch_size: int = 2048
    learning_rate: float = 1.5e-3
    weight_decay: float = 1e-6
    validation_fraction: float = 0.20
    gradient_clip: float = 10.0
    smoothness_penalty: float = 2e-5
    random_seed: int = 20260611


@dataclass
class ScalarForceMatchingResult:
    """Result returned by ``train_scalar_force_matching_model``."""

    model: nn.Module
    history: list[dict[str, float]]
    best_validation_mse: float


def energy_and_gradient(
    model: nn.Module,
    coordinates: torch.Tensor,
    *,
    create_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate scalar model values and coordinate gradients."""

    energy = model(coordinates).squeeze(-1)
    (gradient,) = torch.autograd.grad(
        outputs=energy.sum(),
        inputs=coordinates,
        create_graph=bool(create_graph),
    )
    return energy, gradient


def energy_and_force(
    model: nn.Module,
    coordinates: torch.Tensor,
    *,
    create_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate scalar model values and forces ``-grad_x energy``."""

    energy, gradient = energy_and_gradient(
        model,
        coordinates,
        create_graph=create_graph,
    )
    return energy, -gradient


def split_scalar_force_matching_data(
    data: ScalarForceMatchingData,
    *,
    validation_fraction: float,
    seed: int,
) -> ScalarForceMatchingSplit:
    """Create a reproducible train/validation split."""

    coordinates = np.asarray(data.coordinates)
    forces = np.asarray(data.target_forces)
    if coordinates.shape != forces.shape:
        raise ValueError(
            "coordinates and target_forces must have identical shapes; "
            f"got {coordinates.shape} and {forces.shape}."
        )
    if data.sample_weights is None:
        weights = np.ones(coordinates.shape[0], dtype=np.float64)
    else:
        weights = np.asarray(data.sample_weights, dtype=np.float64)
        if weights.shape != (coordinates.shape[0],):
            raise ValueError(
                "sample_weights must have shape (n_samples,); "
                f"got {weights.shape} for {coordinates.shape[0]} samples."
            )
        if not np.all(np.isfinite(weights)):
            raise ValueError("sample_weights must be finite.")
        if np.any(weights < 0.0):
            raise ValueError("sample_weights must be nonnegative.")
        weight_sum = float(np.sum(weights))
        if weight_sum <= 0.0:
            raise ValueError("sample_weights must contain positive total weight.")

    sample_count = int(coordinates.shape[0])
    if sample_count < 2:
        raise ValueError("At least two samples are required for a train/validation split.")

    rng = np.random.default_rng(int(seed))
    permutation = rng.permutation(sample_count)
    validation_count = max(1, int(round(float(validation_fraction) * sample_count)))
    validation_count = min(validation_count, sample_count - 1)

    validation_indices = permutation[:validation_count]
    train_indices = permutation[validation_count:]
    return ScalarForceMatchingSplit(
        train_coordinates=coordinates[train_indices],
        train_forces=forces[train_indices],
        train_weights=weights[train_indices],
        validation_coordinates=coordinates[validation_indices],
        validation_forces=forces[validation_indices],
        validation_weights=weights[validation_indices],
    )


def make_scalar_force_data_loader(
    coordinates: np.ndarray,
    target_forces: np.ndarray,
    sample_weights: np.ndarray | None = None,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int | None = None,
    torch_dtype: torch.dtype = torch.float64,
) -> DataLoader:
    """Build a ``DataLoader`` for coordinate/force-label batches."""

    if sample_weights is None:
        weights = np.ones(np.asarray(coordinates).shape[0], dtype=np.float64)
    else:
        weights = np.asarray(sample_weights, dtype=np.float64)

    dataset = TensorDataset(
        torch.as_tensor(coordinates, dtype=torch_dtype),
        torch.as_tensor(target_forces, dtype=torch_dtype),
        torch.as_tensor(weights, dtype=torch_dtype),
    )
    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(int(seed))

    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        generator=generator,
        drop_last=False,
    )


def train_scalar_force_matching_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    smoothness_penalty: float,
    gradient_clip: float,
) -> dict[str, float]:
    """Run one optimizer epoch for scalar force matching."""

    model.train()
    force_squared_error = 0.0
    total_objective = 0.0
    weight_total = 0.0

    for coordinates, target_forces, sample_weights in data_loader:
        coordinates = coordinates.to(device).detach().clone().requires_grad_(True)
        target_forces = target_forces.to(device)
        sample_weights = sample_weights.to(device)
        weight_sum = torch.sum(sample_weights)
        if float(weight_sum.detach().cpu().item()) <= 0.0:
            continue

        optimizer.zero_grad(set_to_none=True)
        _, predicted_forces = energy_and_force(model, coordinates, create_graph=True)
        weight_view = sample_weights.reshape(
            -1, *([1] * (predicted_forces.ndim - 1))
        )
        component_count = int(np.prod(predicted_forces.shape[1:])) or 1
        force_loss = torch.sum(
            weight_view * (predicted_forces - target_forces) ** 2
        ) / (weight_sum * component_count)

        if float(smoothness_penalty) > 0.0:
            # Penalize the derivative of the force.  In one dimension this is
            # equivalent to penalizing the second derivative of the energy.
            (force_derivative,) = torch.autograd.grad(
                outputs=predicted_forces.sum(),
                inputs=coordinates,
                create_graph=True,
            )
            smoothness_loss = torch.sum(
                weight_view * force_derivative.square()
            ) / (weight_sum * component_count)
        else:
            smoothness_loss = torch.zeros((), dtype=target_forces.dtype, device=device)

        objective = force_loss + float(smoothness_penalty) * smoothness_loss
        objective.backward()

        if float(gradient_clip) > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(gradient_clip))
        optimizer.step()

        batch_weight = float(weight_sum.detach().cpu().item())
        force_squared_error += float(force_loss.item()) * batch_weight
        total_objective += float(objective.item()) * batch_weight
        weight_total += batch_weight

    normalizer = max(1e-12, weight_total)
    return {
        "force_mse": force_squared_error / normalizer,
        "objective": total_objective / normalizer,
    }


def validation_force_mse(
    model: nn.Module,
    data_loader: DataLoader,
    *,
    device: torch.device,
) -> float:
    """Compute validation mean-squared error for predicted forces."""

    model.eval()
    squared_error = 0.0
    weight_total = 0.0

    # We still need gradients with respect to coordinates, even though model
    # parameters are not updated during validation.
    with torch.enable_grad():
        for coordinates, target_forces, sample_weights in data_loader:
            coordinates = coordinates.to(device).detach().clone().requires_grad_(True)
            target_forces = target_forces.to(device)
            sample_weights = sample_weights.to(device)
            weight_sum = torch.sum(sample_weights)
            if float(weight_sum.detach().cpu().item()) <= 0.0:
                continue

            _, predicted_forces = energy_and_force(
                model,
                coordinates,
                create_graph=False,
            )
            weight_view = sample_weights.reshape(
                -1, *([1] * (predicted_forces.ndim - 1))
            )
            component_count = int(np.prod(predicted_forces.shape[1:])) or 1
            loss = torch.sum(
                weight_view * (predicted_forces - target_forces) ** 2
            ) / (weight_sum * component_count)

            batch_weight = float(weight_sum.detach().cpu().item())
            squared_error += float(loss.item()) * batch_weight
            weight_total += batch_weight

    return squared_error / max(1e-12, weight_total)


def train_scalar_force_matching_model(
    data: ScalarForceMatchingData,
    config: ScalarForceMatchingTrainingConfig,
    *,
    build_model: Callable[[np.ndarray, object, torch.device], nn.Module],
    device: torch.device | str | None = None,
    torch_dtype: torch.dtype = torch.float64,
) -> ScalarForceMatchingResult:
    """Train a scalar energy/free-energy model from force labels."""

    if device is None:
        resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved_device = torch.device(device)

    split = split_scalar_force_matching_data(
        data,
        validation_fraction=config.validation_fraction,
        seed=config.random_seed,
    )
    model = build_model(split.train_coordinates, config, resolved_device)

    train_loader = make_scalar_force_data_loader(
        split.train_coordinates,
        split.train_forces,
        split.train_weights,
        batch_size=config.batch_size,
        shuffle=True,
        seed=config.random_seed,
        torch_dtype=torch_dtype,
    )
    validation_loader = make_scalar_force_data_loader(
        split.validation_coordinates,
        split.validation_forces,
        split.validation_weights,
        batch_size=config.batch_size,
        shuffle=False,
        torch_dtype=torch_dtype,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(config.epochs)),
        eta_min=0.05 * float(config.learning_rate),
    )

    history: list[dict[str, float]] = []
    best_state = deepcopy(model.state_dict())
    best_validation = float("inf")

    for epoch in range(1, int(config.epochs) + 1):
        train_metrics = train_scalar_force_matching_epoch(
            model,
            train_loader,
            optimizer,
            device=resolved_device,
            smoothness_penalty=float(config.smoothness_penalty),
            gradient_clip=float(config.gradient_clip),
        )
        validation_mse = validation_force_mse(
            model,
            validation_loader,
            device=resolved_device,
        )
        learning_rate = float(optimizer.param_groups[0]["lr"])

        history.append(
            {
                "epoch": float(epoch),
                "train_force_mse": float(train_metrics["force_mse"]),
                "train_objective": float(train_metrics["objective"]),
                "validation_force_mse": float(validation_mse),
                "learning_rate": float(learning_rate),
            }
        )

        if validation_mse < best_validation:
            best_validation = float(validation_mse)
            best_state = deepcopy(model.state_dict())

        if epoch == 1 or epoch % 40 == 0 or epoch == int(config.epochs):
            print(
                f"epoch={epoch:4d} "
                f"train={train_metrics['force_mse']:.4e} "
                f"val={validation_mse:.4e} "
                f"lr={learning_rate:.2e}"
            )

        scheduler.step()

    model.load_state_dict(best_state)
    return ScalarForceMatchingResult(
        model=model,
        history=history,
        best_validation_mse=float(best_validation),
    )


def evaluate_energy_and_force_numpy(
    model: nn.Module,
    coordinates: np.ndarray,
    *,
    device: torch.device | None = None,
    torch_dtype: torch.dtype = torch.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate scalar model values and forces for NumPy inputs."""

    resolved_device = next(model.parameters()).device if device is None else device
    coordinate_tensor = (
        torch.as_tensor(coordinates, dtype=torch_dtype, device=resolved_device)
        .detach()
        .clone()
        .requires_grad_(True)
    )
    energy, force = energy_and_force(model, coordinate_tensor, create_graph=False)
    return energy.detach().cpu().numpy(), force.detach().cpu().numpy()
