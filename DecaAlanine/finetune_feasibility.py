"""FEASIBILITY TEST, NOT ADOPTED: persistent-contrastive (maximum-likelihood) fine-tuning of U.

    python DecaAlanine/finetune_feasibility.py LR STEPS_PER_ITER ITERATIONS   (used: 1e-4 50 400)

Writes data/finetune/pcd_lr<LR>_<ITERATIONS>.pt (state dict of the tuned network).

NLL gradient = E_data[grad_theta U] - E_model[grad_theta U]; model samples come
from persistent MALA chains (x16 time step). Monitors per-residue phi>0 and
helix count of the chains against the MD training frames, and the held-out
score-matching loss.
"""
import copy, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
OUT = Path(__file__).resolve().parent / "data" / "finetune"
import numpy as np, torch
from DecaAlanine.sampler import ExactTrialSampler, load_model, helix_counts_torch
from DecaAlanine.run import md_angles
from DecaAlanine.score_matching.training import exact_score_matching_loss

dev = "cuda"
model, ds, dt = load_model()
train = torch.as_tensor(md_angles("train"), device=dev)
held = md_angles("heldout")
tuned = copy.deepcopy(model)
for p in tuned.parameters(): p.requires_grad_(True)
frozen = copy.deepcopy(tuned)
for p in frozen.parameters(): p.requires_grad_(False)
chains = ExactTrialSampler(frozen, ds["a0"], time_step=16 * dt, seed=5)
g = torch.Generator(device=dev).manual_seed(3)
chains.start(train[torch.randint(len(train), (50_000,), device=dev, generator=g)])
opt = torch.optim.Adam(tuned.parameters(), lr=float(sys.argv[1]) if len(sys.argv) > 1 else 1e-4)
steps_per_iter = int(sys.argv[2]) if len(sys.argv) > 2 else 50
def stats(z):
    phi = torch.rad2deg(z[:, :8])
    return (100 * (phi > 0).float().mean(0)).cpu().numpy().round(2), helix_counts_torch(z).float().mean().item()
print("data phi>0 %", stats(train)[0], "helix", round(stats(train)[1], 3))
print("held-out SM loss (start)", exact_score_matching_loss(model, held[::50]))
start = time.monotonic()
for it in range(1, int(sys.argv[3]) + 1 if len(sys.argv) > 3 else 401):
    for _ in range(steps_per_iter):
        chains.step()
    batch = train[torch.randint(len(train), (8192,), device=dev, generator=g)]
    model_batch = chains.walkers[torch.randint(len(chains.walkers), (8192,), device=dev, generator=g)]
    loss = tuned(batch).mean() - tuned(model_batch).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    frozen.load_state_dict(tuned.state_dict())
    chains.state = chains._terms(chains.walkers)        # energies changed
    if it % 25 == 0:
        p, h = stats(chains.walkers)
        print(f"it {it} (chain time {it * steps_per_iter * 16 * dt:.2f}): chains phi>0 % {p}, helix {h:.3f}, "
              f"acc {chains.acceptance:.3f}, {time.monotonic() - start:.0f} s", flush=True)
print("held-out SM loss (end)", exact_score_matching_loss(tuned, held[::50]))
torch.save(tuned.state_dict(), str(OUT / f"pcd_lr{sys.argv[1] if len(sys.argv) > 1 else '1e-4'}_{sys.argv[3] if len(sys.argv) > 3 else 400}.pt"))
