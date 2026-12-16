"""Force matching: fit -grad A(phi, psi) to the coarse-grained forces.

The loss is the force error scaled by the per-component training force
spread, plus Laplacian and Hessian-norm penalties. Penalty weights come from
a short pre-run on the untrained network and are warmed up linearly over the
first epochs. Training samples are drawn with weights proportional to
``count**-alpha`` of their (phi, psi) histogram bin, so sparse regions are
seen more often. The weights of the epoch with the lowest total validation
loss are kept.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .model import EnergyMLP, fourier_features


def split_train_validation(x, f, *, validation_fraction, seed):
    """Split the samples by one random permutation."""
    shuffled = np.random.default_rng(int(seed)).permutation(len(x))
    n_val = min(max(int(round(float(validation_fraction) * len(x))), 1), len(x) - 1)
    val, train = shuffled[:n_val], shuffled[n_val:]
    return x[train], f[train], x[val], f[val]


def balanced_weights(x, *, bins, alpha):
    """Sampling weights ``count**-alpha`` of each sample's histogram bin."""
    x = np.asarray(x, dtype=np.float64)
    counts, phi_edges, psi_edges = np.histogram2d(
        x[:, 0], x[:, 1], bins=bins, range=[[-np.pi, np.pi], [-np.pi, np.pi]]
    )
    phi_idx = np.clip(np.searchsorted(phi_edges, x[:, 0], side="right") - 1, 0, bins - 1)
    psi_idx = np.clip(np.searchsorted(psi_edges, x[:, 1], side="right") - 1, 0, bins - 1)
    sample_counts = np.maximum(counts[phi_idx, psi_idx], 1.0)
    weights = np.power(sample_counts, -alpha).astype(np.float64, copy=False)
    return weights / np.mean(weights)


def force_and_curvature(model, x, *, create_graph, need_curvature):
    """Return -grad A and, optionally, the Laplacian and squared Hessian norm."""
    energy = model(x).squeeze(-1)
    need_graph = bool(create_graph or need_curvature)
    grad = torch.autograd.grad(energy.sum(), x, create_graph=need_graph,
                               retain_graph=need_graph)[0]
    if not need_curvature:
        return -grad, None, None
    rows = [
        torch.autograd.grad(grad[:, i].sum(), x, create_graph=create_graph,
                            retain_graph=bool(create_graph or i < x.shape[1] - 1))[0]
        for i in range(x.shape[1])
    ]
    hessian = torch.stack(rows, dim=1)
    laplacian = torch.diagonal(hessian, dim1=1, dim2=2).sum(dim=1)
    return -grad, laplacian, torch.sum(hessian * hessian, dim=(1, 2))


def calibrate_penalties(model, x, f, force_scale, *, device, dtype, seed, config):
    """Choose curvature penalties as fixed fractions of the initial force loss."""
    n = len(x)
    batch_size = min(int(config["prerun_batch_size"]), n)
    scale = torch.as_tensor(force_scale, dtype=dtype, device=device)
    rng = np.random.default_rng(int(seed) + 17)
    losses = {"force": [], "lap": [], "hess": []}
    model.eval()
    with torch.enable_grad():
        for _ in range(int(config["prerun_batches"])):
            idx = rng.choice(n, size=batch_size, replace=False)
            xb = torch.as_tensor(x[idx], dtype=dtype, device=device).clone().detach().requires_grad_(True)
            fb = torch.as_tensor(f[idx], dtype=dtype, device=device)
            pred, lap, hess = force_and_curvature(model, xb, create_graph=False, need_curvature=True)
            diff = (pred - fb) / (scale + 1e-12)
            losses["force"].append(float(torch.mean(torch.sum(diff * diff, dim=1)).item()))
            losses["lap"].append(float(torch.mean(lap * lap).item()))
            losses["hess"].append(float(torch.mean(hess).item()))
    force_ref = max(1e-12, float(np.median(losses["force"])))
    lap_ref = max(1e-20, float(np.median(losses["lap"])))
    hess_ref = max(1e-20, float(np.median(losses["hess"])))
    return (
        min(config["target_laplacian_fraction"] * force_ref / lap_ref, config["max_laplacian_penalty"]),
        min(config["target_hessian_fraction"] * force_ref / hess_ref, config["max_hessian_penalty"]),
    )


def run_epoch(model, loader, scale, *, device, dtype, lam_lap, lam_hess,
              optimizer=None, grad_clip=0.0):
    """Train (with an optimizer) or evaluate one pass; return mean losses."""
    model.train() if optimizer is not None else model.eval()
    totals = np.zeros(4)
    count = 0
    with torch.enable_grad():
        for xb, fb in loader:
            xb, fb = xb.to(device), fb.to(device)
            create_graph = optimizer is not None
            pred, _, _ = force_and_curvature(model, xb.clone().detach().requires_grad_(True),
                                             create_graph=create_graph, need_curvature=False)
            diff = (pred - fb) / (scale + 1e-12)
            loss_force = torch.mean(torch.sum(diff * diff, dim=1))
            _, lap, hess = force_and_curvature(model, xb.clone().detach().requires_grad_(True),
                                               create_graph=create_graph, need_curvature=True)
            loss_lap = torch.mean(lap * lap)
            loss_hess = torch.mean(hess)
            loss = loss_force + float(lam_lap) * loss_lap + float(lam_hess) * loss_hess
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                optimizer.step()
            n = int(xb.shape[0])
            totals += n * np.array([loss_force.item(), loss_lap.item(), loss_hess.item(), loss.item()])
            count += n
    return totals / max(1, count)


def train_energy_model(dihedrals, forces, config, *, device):
    """Fit the energy network and return it with its checkpoint dictionary."""
    dtype = torch.float32
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    seed = int(config["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        dihedrals = np.asarray(dihedrals, dtype=np.float64)
        forces = np.asarray(forces, dtype=np.float64)
        x = np.stack([dihedrals[0], dihedrals[1]], axis=1)
        f = np.stack([forces[0], forces[1]], axis=1)
        finite = np.isfinite(x).all(axis=1) & np.isfinite(f).all(axis=1)
        x, f = x[finite], f[finite]
        x_train, f_train, x_val, f_val = split_train_validation(
            x, f, validation_fraction=config["validation_fraction"], seed=seed)
        print(f"train={len(x_train):,} validation={len(x_val):,}", flush=True)

        features = fourier_features(x_train, config["n_fourier_frequencies"])
        feature_mean = features.mean(axis=0)
        feature_std = features.std(axis=0) + 1e-6
        force_scale = f_train.std(axis=0) + 1e-6
        model = EnergyMLP(width=config["width"], depth=config["depth"],
                          n_fourier_frequencies=config["n_fourier_frequencies"],
                          feature_mean=feature_mean, feature_std=feature_std,
                          dtype=dtype).to(device)

        lam_lap, lam_hess = calibrate_penalties(
            model, x_train, f_train, force_scale, device=device, dtype=dtype,
            seed=seed, config=config)
        print(f"penalties: laplacian={lam_lap:.3e} hessian={lam_hess:.3e}", flush=True)

        train_set = TensorDataset(torch.as_tensor(x_train, dtype=dtype), torch.as_tensor(f_train, dtype=dtype))
        val_set = TensorDataset(torch.as_tensor(x_val, dtype=dtype), torch.as_tensor(f_val, dtype=dtype))
        generator = torch.Generator()
        generator.manual_seed(seed)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(balanced_weights(x_train, bins=config["sampler_bins"],
                                                     alpha=config["sampler_alpha"]), dtype=torch.float64),
            num_samples=len(x_train), replacement=True, generator=generator)
        train_loader = DataLoader(train_set, batch_size=config["batch_size"], shuffle=False,
                                  sampler=sampler, drop_last=False)
        val_loader = DataLoader(val_set, batch_size=config["batch_size"], shuffle=False, drop_last=False)

        lr = float(config["learning_rate"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(config["weight_decay"]))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=float(config["plateau_factor"]),
            patience=int(config["plateau_patience"]), min_lr=lr * float(config["min_lr_factor"]))
        scale = torch.as_tensor(force_scale, dtype=dtype, device=device)

        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_val, best_epoch, bad_epochs = float("inf"), 0, 0
        history = []
        for epoch in range(1, int(config["epochs"]) + 1):
            warmup = min(1.0, max(0.0, epoch / config["penalty_warmup_epochs"]))
            options = dict(device=device, dtype=dtype, lam_lap=lam_lap * warmup, lam_hess=lam_hess * warmup)
            train_losses = run_epoch(model, train_loader, scale, optimizer=optimizer,
                                     grad_clip=config["gradient_clip"], **options)
            val_losses = run_epoch(model, val_loader, scale, **options)
            val_total = float(val_losses[3])
            scheduler.step(val_total)
            history.append({"epoch": epoch, "train_force": train_losses[0], "val_force": val_losses[0],
                            "train_total": train_losses[3], "val_total": val_total,
                            "lr": optimizer.param_groups[0]["lr"]})
            if epoch == 1 or epoch % 20 == 0:
                print(f"epoch {epoch:4d} train_force={train_losses[0]:.6e} val_force={val_losses[0]:.6e} "
                      f"val_total={val_total:.6e}", flush=True)
            if val_total < best_val - float(config["early_stop_min_delta"]):
                best_val, best_epoch, bad_epochs = val_total, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= int(config["patience"]):
                    print(f"early stop at epoch {epoch}; best epoch {best_epoch}", flush=True)
                    break
        model.load_state_dict(best_state)
    finally:
        torch.set_default_dtype(previous_dtype)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "feature_mode": "fourier",
        "n_fourier_frequencies": int(config["n_fourier_frequencies"]),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "force_scale": force_scale,
        "config": dict(config),
        "torch_dtype": str(dtype),
        "best_epoch": int(best_epoch),
        "selected_laplacian_penalty": float(lam_lap),
        "selected_hessian_penalty": float(lam_hess),
        "history": history,
    }
    return model.eval(), checkpoint
