"""Maximum-likelihood training of the deca-alanine free energy U.

    python DecaAlanine/train_ml.py LABEL [--init paper|scratch] [options]

The log-likelihood of the MD frames under ``p(z) = exp(-U(z)) / Z`` has the
gradient ``-E_MD[grad_theta U] + E_U[grad_theta U]``. The model expectation
comes from persistent chains of the exact-trial DMC move (``sampler.py``,
Metropolis-adjusted, so they sample ``exp(-U)`` exactly for the current U);
they are advanced ``--steps`` moves between parameter updates and never reset
(persistent contrastive divergence). Score matching only fits the slope of U
where the MD has frames, so it leaves the relative weight of rarely visited
regions free; this loss fixes the weights directly.

``--init paper`` starts from the original score-matched network (fine-tuning);
``--init scratch`` first fits a new network by score matching (the
original procedure, run longer, on the GPU) and then continues by
maximum likelihood. Training uses MD runs 0-4, as the original network.

Every ``--eval-every`` updates the chains are scored against the MD targets
(``md_targets.py``) and the held-out score-matching loss (runs 5-6) is
recorded; the weights are saved in ``data/ml/LABEL/``. Chain statistics are a
progress monitor only: a model is judged by independent long populations
(``validate_model.py``).
"""

import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "src"))

from DecaAlanine.md_targets import load_targets
from DecaAlanine.observables import score, statistics
from DecaAlanine.run import md_angles
from DecaAlanine.sampler import ExactTrialSampler, load_model


def score_matching_pretrain(train, validation, args, device):
    from dataclasses import replace
    from DecaAlanine.score_matching.training import SCORE_MATCHING_CONFIG, train_score_model
    config = replace(SCORE_MATCHING_CONFIG, epochs=args.sm_epochs, width=args.width, depth=args.depth,
                     joint_fourier_modes=args.joint_modes, harmonic_order=args.harmonic_order,
                     joint_max_harmonic=args.joint_max_harmonic, early_stopping_patience=5, seed=args.seed)
    model, history = train_score_model(train, validation, config=config, device=device)
    return model, dict(config=config.__dict__, history=history, selected_epoch=model.selected_epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("label")
    parser.add_argument("--init", choices=("paper", "scratch"), default="paper")
    parser.add_argument("--init-weights", default=None, help="State dict to start from (overrides --init paper weights).")
    parser.add_argument("--iterations", type=int, default=4000)
    parser.add_argument("--chains", type=int, default=100_000)
    parser.add_argument("--steps", type=int, default=50, help="Chain moves between updates.")
    parser.add_argument("--dt-factor", type=float, default=16.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-final", type=float, default=1e-5)
    parser.add_argument("--data-batch", type=int, default=32_768)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--branching", action=argparse.BooleanOptionalAction, default=True,
                        help="Evaluate the local energy and branch every step (default); "
                             "--no-branching skips it (about 30 times faster, identical walkers).")
    parser.add_argument("--sm-epochs", type=int, default=100)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--joint-modes", type=int, default=64)
    parser.add_argument("--harmonic-order", type=int, default=3)
    parser.add_argument("--joint-max-harmonic", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda")
    out = HERE / "data" / "ml" / args.label
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    paper_model, dataset, base_dt = load_model()
    train_np, held = md_angles("train"), md_angles("heldout")
    validation_np = held[: len(held) * 2 // 3]                     # runs 5-6
    log = dict(args=vars(args), evaluations=[])
    if args.init == "scratch":
        model, pretrain = score_matching_pretrain(train_np, validation_np, args, device)
        log["pretrain"] = pretrain
        torch.save(dict(model_config=model.configuration(), state_dict=model.state_dict()), out / "pretrained.pt")
    else:
        model = copy.deepcopy(paper_model)
    if args.init_weights:
        model = load_model(weights=args.init_weights)[0]
    model = model.to(device)
    model.train()
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    frozen = copy.deepcopy(model).eval()
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)

    from DecaAlanine.score_matching.training import exact_score_matching_loss
    held_sm = validation_np[np.linspace(0, len(validation_np) - 1, 2000).astype(int)]
    targets = load_targets()
    train = torch.as_tensor(train_np, device=device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    chains = ExactTrialSampler(frozen, dataset["a0"], time_step=args.dt_factor * base_dt, seed=args.seed + 1,
                               branching=args.branching)
    chains.start(train[torch.randint(len(train), (args.chains,), device=device, generator=generator)])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    decay = (args.lr_final / args.lr) ** (1.0 / max(args.iterations, 1))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, decay)

    def evaluate(iteration):
        chain_stats = statistics(chains.walkers.cpu().numpy(), targets["rare_mask"])
        result = score(chain_stats, targets)
        loss = exact_score_matching_loss(model, held_sm)
        entry = dict(iteration=iteration, chain_time=iteration * args.steps * chains.dt,
                     acceptance=chains.acceptance, held_out_score_matching=loss,
                     helix=float(chain_stats["helix_mean"][0]),
                     alpha_l=float(chain_stats["region"][:, 3].mean()),
                     z={k: dict(rms=v["rms_z"], max=v["max_abs_z"]) for k, v in result.items() if isinstance(v, dict)})
        log["evaluations"].append(entry)
        torch.save(dict(model_config=model.configuration(), state_dict=model.state_dict()),
                   out / f"iter_{iteration:05d}.pt")
        (out / "log.json").write_text(json.dumps(log, indent=1))
        print(f"{args.label} it {iteration:5d} t {entry['chain_time']:6.2f}: helix {entry['helix']:.3f} "
              f"alphaL {100 * entry['alpha_l']:.2f}% held-out SM {loss:.2f} | "
              + "; ".join(f"{k} {v['rms']:.1f}/{v['max']:.1f}" for k, v in entry["z"].items())
              + f" | acc {chains.acceptance:.3f}, {time.monotonic() - started:.0f} s", flush=True)

    started = time.monotonic()
    evaluate(0)
    for iteration in range(1, args.iterations + 1):
        for _ in range(args.steps):
            chains.step()
        rows = torch.randint(len(train), (args.data_batch,), device=device, generator=generator)
        loss = model(train[rows]).mean() - model(chains.walkers).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        frozen.load_state_dict(model.state_dict())
        chains.state = chains._terms(chains.walkers)          # U changed: refresh the cached move terms
        if iteration % args.eval_every == 0:
            evaluate(iteration)
    torch.save(dict(model_config=model.configuration(), state_dict=model.state_dict()), out / "final.pt")
    np.save(out / "chains.npy", chains.walkers.cpu().numpy())
    print(f"Saved {out / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
