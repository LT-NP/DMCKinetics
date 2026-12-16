"""Per-residue maximum-entropy correction of a trained free energy.

    python DecaAlanine/maxent_correction.py LABEL --weights BASE [options]

Adds to a network U a correction that depends on one residue at a time,

    U'(z) = U(z) + sum_i c_i . f(phi_i, psi_i),

where f are the residue Fourier functions cos/sin(k_phi phi + k_psi psi) up to
``--order``. The coefficients are chosen so that the model reproduces the MD
expectations of f for every residue (training runs 0-4), the maximum-entropy
solution closest to U. Each iteration advances persistent chains of the
exact-trial move under the current U', estimates E[f] and Cov[f], and takes a
damped Newton step ``dc = Cov^-1 (E_model[f] - E_MD[f])``. It is the
maximum-likelihood gradient restricted to these features, with a curvature
estimate that makes it converge in a few steps where stochastic gradients on
the whole network stall (the weight in barrier regions, ~0.1% of the frames).

The result is saved as a checkpoint that ``sampler.load_model`` reads
(``data/ml/LABEL/final.pt``).
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "src"))

from DecaAlanine.gedmd_features import residue_frequencies
from DecaAlanine.md_targets import load_targets
from DecaAlanine.observables import score, statistics
from DecaAlanine.run import md_angles
from DecaAlanine.sampler import ExactTrialSampler, load_model


class ResidueCorrection(torch.nn.Module):
    """sum_i c_i . [cos(k.(phi_i, psi_i)), sin(k.(phi_i, psi_i))] for the frequencies ``k2``.

    ``forward`` evaluates it as bilinear forms in cos/sin of the angle
    multiples (cos(a phi + b psi) = cos a phi cos b psi - sin a phi sin b psi,
    and so on), which needs 4 (order + 1) transcendental calls per residue
    instead of 2 n; ``features`` gives the functions themselves for moments.
    """

    def __init__(self, k2):
        super().__init__()
        k2 = np.asarray(k2)
        self.order = int(np.abs(k2).max())
        self.register_buffer("k2", torch.as_tensor(k2, dtype=torch.float32))
        self.register_buffer("coefficients", torch.zeros(8, 2 * len(k2)))
        self.register_buffer("a", torch.as_tensor(k2[:, 0].astype(np.int64)))
        self.register_buffer("b", torch.as_tensor(np.abs(k2[:, 1]).astype(np.int64)))
        self.register_buffer("sign", torch.as_tensor(np.sign(k2[:, 1]), dtype=torch.float32))
        self.register_buffer("multiples", torch.arange(self.order + 1, dtype=torch.float32))

    def features(self, z):
        """(N, 8, 2n) residue Fourier functions."""
        pairs = torch.stack((z[:, :8], z[:, 8:]), -1)                    # (N, 8, 2)
        phase = pairs @ self.k2.T                                         # (N, 8, n)
        return torch.cat((torch.cos(phase), torch.sin(phase)), -1)

    def tables(self):
        """Coefficient tables A, B, C, D (8, order+1, order+1) of the bilinear forms."""
        n = len(self.a)
        alpha, beta = self.coefficients[:, :n], self.coefficients[:, n:]
        rows = torch.arange(8, device=alpha.device)[:, None].expand(-1, n)
        tables = []
        for values in (alpha, -self.sign * alpha, beta, self.sign * beta):
            table = torch.zeros((8, self.order + 1, self.order + 1), device=values.device, dtype=values.dtype)
            table.index_put_((rows, self.a.expand(8, -1), self.b.expand(8, -1)), values, accumulate=True)
            tables.append(table)
        return tables

    def forward(self, z):
        A, B, C, D = self.tables()
        phi = z[:, :8, None] * self.multiples                            # (N, 8, order+1)
        psi = z[:, 8:, None] * self.multiples
        x = torch.cat((torch.cos(phi), torch.sin(phi)), -1).transpose(0, 1)      # (8, N, 2(order+1))
        y = torch.cat((torch.cos(psi), torch.sin(psi)), -1).transpose(0, 1)
        table = torch.cat((torch.cat((A, D), 2), torch.cat((C, B), 2)), 1)        # (8, 2(o+1), 2(o+1))
        return (torch.bmm(x, table) * y).sum((0, 2))


class CorrectedEnergy(torch.nn.Module):
    def __init__(self, base, correction):
        super().__init__()
        self.base, self.correction = base, correction

    def forward(self, z):
        return self.base(z) + self.correction(z)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("label")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--chains", type=int, default=100_000)
    parser.add_argument("--chain-time", type=float, default=1.0, help="Chain time between Newton steps.")
    parser.add_argument("--first-chain-time", type=float, default=4.0, help="Chain time before the first step.")
    parser.add_argument("--dt-factor", type=float, default=16.0)
    parser.add_argument("--damping", type=float, default=0.5)
    parser.add_argument("--ridge", type=float, default=1e-3, help="Relative ridge on the covariance.")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--branching", action=argparse.BooleanOptionalAction, default=True,
                        help="Evaluate the local energy and branch every step (default); "
                             "--no-branching skips it (about 30 times faster, identical walkers).")
    args = parser.parse_args()

    device = torch.device("cuda")
    out = HERE / "data" / "ml" / args.label
    out.mkdir(parents=True, exist_ok=True)
    base, dataset, base_dt = load_model(weights=args.weights)
    k2 = residue_frequencies(args.order)
    correction = ResidueCorrection(k2).to(device)
    model = CorrectedEnergy(base, correction).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    train = torch.as_tensor(md_angles("train"), device=device)
    with torch.no_grad():
        target = torch.cat([correction.features(train[i:i + 50_000]).double().sum(0, keepdim=True)
                            for i in range(0, len(train), 50_000)]).sum(0) / len(train)       # (8, 2n)
    targets = load_targets()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    chains = ExactTrialSampler(model, dataset["a0"], time_step=args.dt_factor * base_dt, seed=args.seed + 1,
                               branching=args.branching)
    chains.start(train[torch.randint(len(train), (args.chains,), device=device, generator=generator)])
    steps = int(round(args.chain_time / chains.dt))
    log = dict(args=vars(args), iterations=[])
    started = time.monotonic()
    for iteration in range(args.iterations + 1):
        for _ in range(steps if iteration else int(round(args.first_chain_time / chains.dt))):
            chains.step()
        with torch.no_grad():
            f = correction.features(chains.walkers)                                    # (N, 8, 2n), float32
            mean = f.double().mean(0)
            residual = mean - target                                                   # (8, 2n)
            stats = statistics(chains.walkers.cpu().numpy(), targets["rare_mask"])
            result = score(stats, targets)
            entry = dict(iteration=iteration, residual_max=float(residual.abs().max()),
                         helix=float(stats["helix_mean"][0]), alpha_l=float(stats["region"][:, 3].mean()),
                         z={k: dict(rms=v["rms_z"], max=v["max_abs_z"]) for k, v in result.items()
                            if isinstance(v, dict)})
            log["iterations"].append(entry)
            print(f"{args.label} iteration {iteration}: max |E_model f - E_MD f| {entry['residual_max']:.4f}, "
                  f"helix {entry['helix']:.3f}, alphaL {100 * entry['alpha_l']:.2f}% | "
                  + "; ".join(f"{k} {v['rms']:.1f}/{v['max']:.1f}" for k, v in entry["z"].items())
                  + f" | acc {chains.acceptance:.3f}, {time.monotonic() - started:.0f} s", flush=True)
            if iteration == args.iterations:
                break
            # Newton step per residue: E[f] moves by -Cov dc when U gains dc . f.
            for i in range(8):
                centred = f[:, i] - mean[i].float()
                cov = (centred.T @ centred).double() / len(f)
                cov += args.ridge * torch.diagonal(cov).mean() * torch.eye(len(cov), device=device, dtype=cov.dtype)
                step = torch.linalg.solve(cov, residual[i])
                correction.coefficients[i] += (args.damping * step).float()
            chains.state = chains._terms(chains.walkers)
        torch.save(dict(kind="corrected", base_weights=str(args.weights), order=args.order,
                        coefficients=correction.coefficients.cpu()), out / "final.pt")
        (out / "log.json").write_text(json.dumps(log, indent=1))
    np.save(out / "chains.npy", chains.walkers.cpu().numpy())
    print(f"Saved {out / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
