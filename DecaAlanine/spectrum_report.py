"""Spectrum of the selected deca-alanine model from DMC, against the MD.

    python DecaAlanine/spectrum_report.py [--model prod] [--vac prod_x2]

Reads the saved outputs (nothing is recomputed):

- ``data/basis/md.json``, ``md_state.json``: gEDMD on all MD frames, basis ladder,
  with cross-validated rates (runs 0-3 <-> 4-7);
- ``data/basis/MODEL.json``, ``MODEL_state.json``: the same ladder on the DMC
  walkers of the production populations (cross-validated between populations);
- ``data/vac/VAC.json``: time-lagged rates of the DMC walkers (model time);
- ``data/md_edmd.json``: time-lagged rates of the MD trajectories (ns^-1);
- ``data/validation/MODEL.json``: the equilibrium gates.

Writes ``data/spectrum_summary.json`` and ``figures/spectrum.pdf`` (and .png).
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MD_COLOR, DMC_COLOR = "#2a78d6", "#eb6834"
TITLE, LABEL, TICK, LEGEND = 14, 13, 11, 10


def load(path):
    return json.loads(Path(path).read_text())


def cv_mean(entry, mode=0):
    """Mean of the two cross-validated rates (in-sample if none)."""
    if entry.get("cv"):
        return float(np.mean([c[mode] for c in entry["cv"]]))
    return float(entry["rates"][mode])


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=TITLE, loc="left", color=INK)
    ax.set_xlabel(xlabel, fontsize=LABEL, color=INK)
    ax.set_ylabel(ylabel, fontsize=LABEL, color=INK)
    ax.tick_params(labelsize=TICK, colors=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="prod")
    parser.add_argument("--vac", default="prod_x2")
    args = parser.parse_args()

    md = {k: load(DATA / "basis" / f"{k}.json")["results"] for k in ("md", "md_state")}
    dmc = {"md": load(DATA / "basis" / f"{args.model}.json")["results"],
           "md_state": load(DATA / "basis" / f"{args.model}_state.json")["results"]}
    rungs = [name for name in md["md"] if name in dmc["md"] and name != "single 1"]
    summary = dict(model=args.model, gedmd={})
    for key, label in (("md", "constant"), ("md_state", "state-dependent")):
        rows = []
        for name in rungs:
            m, d = md[key][name], dmc[key][name]
            rows.append(dict(basis=name, functions=m["functions"],
                             md=[cv_mean(m, j) for j in range(4)], dmc=[cv_mean(d, j) for j in range(4)],
                             md_in_sample=m["rates"][:4], dmc_in_sample=d["rates"][:4]))
        summary["gedmd"][label] = rows

    vac = load(DATA / "vac" / f"{args.vac}.json")
    md_edmd = load(DATA / "md_edmd.json")
    basis = "+ neighbour 2"
    vac_rates = {float(k): v for k, v in vac["rates"][basis].items()}
    md_rates = {float(k): v for k, v in md_edmd["results"][basis]["all"].items() if float(k) <= 10}
    summary["vac"] = dict(basis=basis, dmc_model_time={str(k): v[:4] for k, v in vac_rates.items()},
                          md_ns={str(k): v[:4] for k, v in md_rates.items()})
    longest = max(vac_rates)
    md_lag = 5.0
    summary["time_unit_ns"] = vac_rates[longest][0] / md_rates[md_lag][0]
    summary["shape"] = dict(dmc_vac=(np.array(vac_rates[longest][1:4]) / vac_rates[longest][0]).tolist(),
                            md_edmd=(np.array(md_rates[md_lag][1:4]) / md_rates[md_lag][0]).tolist(),
                            dmc_vac_lag=longest, md_edmd_lag_ns=md_lag)
    validation = DATA / "validation" / f"{args.model}.json"
    if validation.exists():
        pooled = load(validation)["results"]["pooled"]
        summary["gates"] = {k: dict(rms=v["rms_z"], max=v["max_abs_z"]) for k, v in pooled.items()
                            if isinstance(v, dict)}
        summary["gates_passed"] = pooled["passed"]
    (DATA / "spectrum_summary.json").write_text(json.dumps(summary, indent=1))

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.6), layout="constrained")
    ax = axes[0, 0]
    rows = summary["gedmd"]["constant"]
    paper = [r for r in rows if r["basis"].startswith("paper")]
    ladder = [r for r in rows if not r["basis"].startswith("paper")]
    n = [r["functions"] for r in ladder]
    ax.plot(n, [r["md"][0] for r in ladder], "o-", color=MD_COLOR, lw=2, ms=7, label="MD frames, Fourier ladder")
    ax.plot(n, [r["dmc"][0] for r in ladder], "s-", color=DMC_COLOR, lw=2, ms=7, label="DMC walkers, Fourier ladder")
    for r in paper:
        ax.plot([r["functions"]], [r["md"][0]], "o", mfc="none", color=MD_COLOR, ms=9, label="MD frames, paper basis")
        ax.plot([r["functions"]], [r["dmc"][0]], "s", mfc="none", color=DMC_COLOR, ms=9, label="DMC walkers, paper basis")
    ax.axhline(vac_rates[longest][0], color=DMC_COLOR, lw=1.5, ls=":",
               label=f"DMC walkers, time-lagged (lag {longest:g})")
    ax.set_xscale("log")
    style(ax, "A  gEDMD slowest rate against basis size", "basis functions", "rate (model units)")
    ax.legend(fontsize=LEGEND, frameon=False)

    ax = axes[0, 1]
    best = rows[-1]
    modes = np.arange(1, 5)
    ax.plot(modes - 0.08, best["md"], "o", color=MD_COLOR, ms=9, label=f"MD frames ({best['functions']} functions)")
    ax.plot(modes + 0.08, best["dmc"], "s", color=DMC_COLOR, ms=9, label="DMC walkers, same basis")
    rows_s = summary["gedmd"]["state-dependent"]
    ax.plot(modes - 0.08, rows_s[-1]["md"], "o", mfc="none", color=MD_COLOR, ms=9, label="MD frames, s(z) a0")
    ax.plot(modes + 0.08, rows_s[-1]["dmc"], "s", mfc="none", color=DMC_COLOR, ms=9, label="DMC walkers, s(z) a0")
    ax.set_xticks(modes)
    style(ax, "B  gEDMD rates, largest basis (cross-validated)", "mode", "rate (model units)")
    ax.legend(fontsize=LEGEND, frameon=False)

    ax = axes[1, 0]
    lags = sorted(vac_rates)
    for j, marker in zip(range(4), "os^D"):
        ax.plot(lags, [vac_rates[l][j] for l in lags], marker + "-", color=DMC_COLOR, lw=1.5, ms=6,
                alpha=1 - 0.2 * j, label=f"mode {j + 1}")
    ax.set_xscale("log")
    style(ax, "C  DMC walkers: time-lagged rates", "lag (model time)", "implied rate (model units)")
    ax.legend(fontsize=LEGEND, frameon=False)

    ax = axes[1, 1]
    j = np.arange(2, 5)
    ax.plot(j, summary["shape"]["md_edmd"], "o-", color=MD_COLOR, lw=2, ms=8, label=f"MD trajectories, lag {md_lag:g} ns")
    ax.plot(j, summary["shape"]["dmc_vac"], "s-", color=DMC_COLOR, lw=2, ms=8,
            label=f"DMC walkers, lag {longest:g}")
    ax.plot(j, np.array(best["md"][1:]) / best["md"][0], "o--", color=MD_COLOR, lw=1.2, ms=6, mfc="none",
            label="gEDMD, MD frames")
    ax.plot(j, np.array(best["dmc"][1:]) / best["dmc"][0], "s--", color=DMC_COLOR, lw=1.2, ms=6, mfc="none",
            label="gEDMD, DMC walkers")
    ax.set_xticks(j)
    ax.set_xticklabels([f"$k_{m}/k_1$" for m in j])
    style(ax, "D  spectral shape (no time unit needed)", "", "rate ratio")
    ax.legend(fontsize=LEGEND, frameon=False)
    out = HERE / "figures" / "spectrum.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=110)
    print(json.dumps({k: v for k, v in summary.items() if k != "gedmd"}, indent=1))
    for label, rows in summary["gedmd"].items():
        print(label)
        for r in rows:
            print(f"  {r['basis']:16s} {r['functions']:5d}: MD " + " ".join(f"{x:.3f}" for x in r["md"])
                  + " | DMC " + " ".join(f"{x:.3f}" for x in r["dmc"])
                  + f" | DMC/MD mode 1 {r['dmc'][0] / r['md'][0]:.3f}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
