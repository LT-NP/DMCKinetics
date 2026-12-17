"""PCCA+ states of the selected deca-alanine model and the spectrum-structure figure.

    python DecaAlanine/pcca_structures.py [--slow-modes 1 2 3] [--refresh] [--render]

By default the figure uses typical members and a combined spectrum.
Use --select score --spectrum pair for the original layout. The steps for
the maximum-likelihood network ``finetune_a`` are:

1. gEDMD with constant diffusion in the "+ residue 2" basis (257 functions)
   on the pooled DMC snapshots of the four DMC runs initialized from MD (t >= burn-in).
2. PCCA+ on the constant and the slow eigenfunctions ``--slow-modes``
   (default 1 2 3: four groups, as in the paper) of a subsample
   of the walkers. DMC walkers have no atoms, so each group is shown by MD
   frames, as in the paper: the rotation of PCCA+ scores 1,000 evenly spaced
   MD frames and the ten highest scores of each group are rendered. These are
   the group's extreme members, not its typical ones: for the largest group
   (70% of the walkers, 3.6 helical residues on average) they have 1.8.
3. The spectrum panels take the in-sample rates of ``basis_study.py``
   (``data/basis/MODEL.json``, ``MODEL_state.json``, ``md.json``).

Writes ``data/pcca/[TAG_]MODEL/results.npz``, ``data/pcca/[TAG_]MODEL/structures/``
and ``figures/spectrum_structures.pdf`` for the paper. Other layouts use
``figures/spectrum_structures[_TAG][_combined]_MODEL.pdf``, with MODEL the
``--model`` label and TAG such as ``3states_modes12`` for other mode choices.
Unchanged renders are reused. Without the MD trajectories (``data/md``) the saved
renders are used as they are. ``--fast-render`` renders with 16 threads, no
shadows and 1000x1250 pixels into ``structures_fast/`` and
``spectrum_structures[_TAG][_combined]_MODEL_fast.pdf``. ``--drop STATE:SAMPLE`` leaves a selected
frame out of the render (e.g. ``2:0`` for ``state2_sample00``, the best-scoring one).

``--select typical`` shows typical members instead of the highest scores: each
of the 50,000 MD frames joins the group of its largest PCCA+ membership; among
a group's frames with the group's median helix count, the frame with the
smallest summed torsion distance to the others (the medoid; distance
sqrt(sum_i 2 - 2 cos(z_i - z'_i)) over the 16 torsions) and its nine nearest
frames are shown, the medoid solid. Panels are then ordered by the groups'
mean helix count (walkers). Outputs get the tag ``typical``.

``--spectrum combined`` replaces the two spectrum panels by the one-panel
eigenvalue/timescale plot of ``plot_spectrum.py`` (alanine dipeptide style,
DMC rates, ``--modes`` modes).
"""

import argparse
import json
from pathlib import Path
import string
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, StrMethodFormatter
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from DecaAlanine import PAPER_MODEL, PAPER_RUNS
from DecaAlanine import spectrum_style as paper_style
from DecaAlanine.inputs import MD_DIR, ORIGINAL_DIR, RENDER_CONFIG, load_npz
from DecaAlanine.structures import helix_counts, render_groups
from DecaAlanine.basis_study import LADDER, frequencies
from DecaAlanine.gedmd import Accumulator, solve
from DecaAlanine import plot_spectrum
from py_molkin.util.pcca import pcca

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "pcca"
DATASET = ORIGINAL_DIR / "dataset.npz"
BASIS = "+ residue 2"
DEFAULT_SLOW_MODES = [1, 2, 3]
MD_FRAMES, SAMPLES_PER_STATE, PCCA_WALKERS = 1_000, 10, 200_000
CUTOFF = 1e-6  # basis_study.py default
EIGENVALUE_TICKS = [0.5, 0.7, 1.0, 1.5]
TIMESCALE_TICKS = [0.7, 1.0, 1.4, 2.0]


def features(k, angles, device):
    """Non-constant basis functions cos(k.z), sin(k.z), in the Accumulator order."""
    z = torch.as_tensor(angles, dtype=torch.float32, device=device)
    phase = z @ torch.as_tensor(k, dtype=torch.float32, device=device).T
    return torch.cat((torch.cos(phase), torch.sin(phase)), 1).double().cpu().numpy()


def eigenfunctions(k, vectors, mean, angles, device, slow_modes, batch=50_000):
    """Constant and the eigenfunctions ``slow_modes`` (1 = slowest; unit variance) at ``angles``."""
    columns = [mode - 1 for mode in slow_modes]
    modes = np.empty((len(angles), 1 + len(columns)))
    modes[:, 0] = 1.0
    for start in range(0, len(angles), batch):
        rows = slice(start, start + batch)
        modes[rows, 1:] = (features(k, angles[rows], device) - mean) @ vectors[:, columns]
    return modes


def typical_rows(angles, groups, helix, n_states, device, batch=256):
    """Per group: the torsion medoid of the frames with the group's median helix count and its nearest frames."""
    selected = []
    for state in range(n_states):
        rows = np.flatnonzero(groups == state)
        rows = rows[helix[rows] == int(np.median(helix[rows]))]
        z = torch.as_tensor(angles[rows], dtype=torch.float32, device=device)
        total = torch.cat([torch.sqrt((2 - 2 * torch.cos(z[start:start + batch, None] - z[None])).sum(-1)).sum(1)
                           for start in range(0, len(rows), batch)])
        distance = torch.sqrt((2 - 2 * torch.cos(z - z[int(total.argmin())])).sum(-1))
        selected.append(rows[torch.argsort(distance).cpu().numpy()[:SAMPLES_PER_STATE]])  # medoid first
    return np.array(selected)


def compute(runs, burn_in, model, device, seed, slow_modes, out_dir, select="score"):
    n_states = 1 + len(slow_modes)
    dataset = load_npz(DATASET)
    k = frequencies(LADDER[BASIS])
    accumulator = Accumulator(k, dataset["a0"], device=device)
    walkers = []
    for name in runs:
        run = np.load(HERE / "data/runs" / f"{name}.npz")
        for snapshot in run["snapshots"][run["snapshot_times"] >= burn_in - 1e-9]:
            accumulator.add(snapshot)
            walkers.append(snapshot)
    walkers = np.concatenate(walkers)
    rates, rank, vectors, mean = solve(*accumulator.matrices(), cutoff=CUTOFF, n_modes=8, return_vectors=True)
    saved = json.loads((HERE / "data/basis" / f"{model}.json").read_text())["results"][BASIS]["rates"]
    print(f"{len(walkers):,} walkers, {1 + 2 * len(k)} functions (rank {rank}); rates "
          + " ".join(f"{r:.3f}" for r in rates[:4]) + " (basis study: "
          + " ".join(f"{r:.3f}" for r in saved[:4]) + ")", flush=True)

    rng = np.random.default_rng(seed)
    subsample = walkers[rng.choice(len(walkers), PCCA_WALKERS, replace=False)]
    walker_scores, rotation = pcca(eigenfunctions(k, vectors, mean, subsample, device, slow_modes), n_states)
    if select == "typical":
        md_rows = np.arange(len(dataset["z_gedmd"]))
    else:
        md_rows = np.rint(np.linspace(0, len(dataset["z_gedmd"]) - 1, MD_FRAMES)).astype(int)
    md_angles = dataset["z_gedmd"][md_rows]
    md_scores = eigenfunctions(k, vectors, mean, md_angles, device, slow_modes) @ rotation
    walker_helix, md_helix = helix_counts(subsample), helix_counts(md_angles)
    if select == "typical":
        selected = typical_rows(md_angles, md_scores.argmax(1), md_helix, n_states, device)
    else:
        selected = np.argsort(md_scores, axis=0)[::-1][:SAMPLES_PER_STATE].T  # (groups, samples), best first

    walker_groups = walker_scores.argmax(1)
    print("group  walkers  MD frames  walker helix  shown MD helix  shown scores")
    for state, rows in enumerate(selected):
        members = walker_groups == state
        print(f"{state:5d}  {members.mean():7.1%}  {np.mean(md_scores.argmax(1) == state):9.1%}  "
              f"{walker_helix[members].mean():12.2f}  {md_helix[rows].mean():14.2f}  "
              f"{md_scores[rows, state].min():.2f}-{md_scores[rows, state].max():.2f}")

    rates = {}
    for key, label in (("md_constant", "md"), ("dmc_constant", model), ("dmc_state", model + "_state")):
        rates[key] = np.array(json.loads((HERE / "data/basis" / f"{label}.json").read_text())
                              ["results"][BASIS]["rates"][:4])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "results.npz", modes=np.arange(1, 5), **rates,
        mean_helix_counts=md_helix[selected].mean(axis=1),
        walker_fractions=np.bincount(walker_groups, minlength=n_states) / len(walker_groups),
        walker_helix_counts=np.array([walker_helix[walker_groups == s].mean() for s in range(n_states)]),
        selected_rows=selected, selected_run_ids=dataset["run_ids"][md_rows][selected],
        selected_xtc_frames=dataset["xtc_frames"][md_rows][selected],
        selected_angles=md_angles[selected], selected_scores=np.take_along_axis(md_scores, selected.T, 0).T,
        settings=np.array(json.dumps(dict(runs=list(runs), burn_in=burn_in, model=model, basis=BASIS,
                                          cutoff=CUTOFF, seed=seed, n_states=n_states, slow_modes=list(slow_modes),
                                          md_frames=len(md_rows), select=select,
                                          samples_per_state=SAMPLES_PER_STATE,
                                          pcca_walkers=PCCA_WALKERS))),
    )
    print(f"Saved {out_dir / 'results.npz'}", flush=True)


def plot(results, structure_files, figure_file, combined_modes=None, model=None):
    """Draw the spectrum and structure panels with the shared layout.

    With ``combined_modes``, the top row is instead ``plot_spectrum.draw_spectrum`` of ``model``.
    """
    s = paper_style
    images = [Image.open(path).convert("RGB") for path in structure_files]
    n_states = len(images)
    # Least to most helical: by the shown frames (paper), or by the group mean for typical members,
    # whose shown frames all have the group's median helix count and so can tie.
    typical = json.loads(str(results["settings"])).get("select") == "typical"
    key = results["walker_helix_counts"] if typical else results["mean_helix_counts"]
    order = np.argsort(key, kind="stable")
    common_height = int(np.median([image.height for image in images]))
    resized = [image.resize((round(image.width * common_height / image.height), common_height), Image.LANCZOS)
               for image in (images[state] for state in order)]

    plot_width = (s.PLOTS_RIGHT - s.PLOTS_LEFT - s.PLOTS_GAP) / 2
    panel_width = (s.PLOTS_RIGHT - s.PLOTS_LEFT) / n_states
    common_width = max(max(image.width for image in resized),
                       round(common_height * panel_width / s.STRUCTURE_ROW_HEIGHT))
    row_height = panel_width * common_height / common_width
    plots_bottom = row_height + s.XLABEL_SPACE
    fig_height = plots_bottom + s.PLOTS_HEIGHT + s.TITLE_SPACE

    fig = plt.figure(figsize=(s.FIGURE_WIDTH, fig_height))
    structure_axes = [fig.add_axes([(s.PLOTS_LEFT + state * panel_width) / s.FIGURE_WIDTH, 0,
                                    panel_width / s.FIGURE_WIDTH, row_height / fig_height])
                      for state in range(n_states)]
    if combined_modes:
        ax = fig.add_axes([s.PLOTS_LEFT / s.FIGURE_WIDTH, plots_bottom / fig_height,
                           (s.PLOTS_RIGHT - s.PLOTS_LEFT) / s.FIGURE_WIDTH, s.PLOTS_HEIGHT / fig_height])
        plot_spectrum.draw_spectrum(fig, ax, model, BASIS, combined_modes)
    else:
        plot_pair(fig, results, plots_bottom, plot_width, fig_height)
    draw_structures(fig, structure_axes, resized, common_width, common_height)
    fig.savefig(figure_file, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {figure_file}")


def plot_pair(fig, results, plots_bottom, plot_width, fig_height):
    """Separate eigenvalue and timescale panels (paper layout), four modes."""
    s = paper_style
    modes = results["modes"]
    rate_ax, time_ax = (
        fig.add_axes([left / s.FIGURE_WIDTH, plots_bottom / fig_height,
                      plot_width / s.FIGURE_WIDTH, s.PLOTS_HEIGHT / fig_height])
        for left in (s.PLOTS_LEFT, s.PLOTS_LEFT + plot_width + s.PLOTS_GAP)
    )
    for name, label, style, color in s.SPECTRUM_STYLES:
        rate_ax.plot(modes, results[name], style, color=color, label=label)
        time_ax.plot(modes, 1 / results[name], style, color=color, label=label)
    rate_ax.set(xticks=modes, yscale="log", yticks=EIGENVALUE_TICKS)
    time_ax.set(xticks=modes, yscale="log", yticks=TIMESCALE_TICKS)
    for ax, title, ylabel in ((rate_ax, "Eigenvalues", r"$\lambda_i$"),
                              (time_ax, "Relaxation timescales", r"$1/\lambda_i$")):
        ax.set_title(title, fontsize=s.TITLE_SIZE)
        ax.set_xlabel("mode index", fontsize=s.AXIS_LABEL_SIZE)
        ax.set_ylabel(ylabel, fontsize=s.Y_LABEL_SIZE, labelpad=14)
        ax.tick_params(axis="both", which="both", labelsize=s.TICK_LABEL_SIZE)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(alpha=.25, which="both")
    rate_ax.legend(loc="upper left", fontsize=s.LEGEND_SIZE)
    time_ax.legend(loc="upper right", fontsize=s.LEGEND_SIZE)


def draw_structures(fig, structure_axes, resized, common_width, common_height):
    """The renders, centred on white panels of a common size, with panel letters."""
    s = paper_style
    for letter, ax, image in zip(string.ascii_uppercase, structure_axes, resized):
        panel = Image.new("RGB", (common_width, common_height), (255, 255, 255))
        panel.paste(image, ((common_width - image.width) // 2, 0))
        ax.imshow(panel)
        ax.axis("off")
        ax.text(0.0, 1.0, letter, transform=ax.transAxes, ha="left", va="top",
                fontfamily=s.PANEL_LETTER_FONT, fontweight="bold", fontsize=s.PANEL_LETTER_SIZE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=list(PAPER_RUNS))
    parser.add_argument("--burn-in", type=float, default=20.0)
    parser.add_argument("--model", default=PAPER_MODEL, help="basis_study label of the DMC rates.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--slow-modes", type=int, nargs="+", default=DEFAULT_SLOW_MODES,
                        help="Eigenfunctions used by PCCA+ besides the constant (1 = slowest).")
    parser.add_argument("--refresh", action="store_true", help="Recompute the gEDMD and PCCA+ groups.")
    parser.add_argument("--render", action="store_true", help="Render again even when unchanged.")
    parser.add_argument("--fast-render", action="store_true",
                        help="16 threads, no shadows, 1000x1250 pixels; separate folder and figure.")
    parser.add_argument("--select", choices=("score", "typical"), default="typical",
                        help="Frames shown per group: highest PCCA+ scores or typical members (default).")
    parser.add_argument("--spectrum", choices=("pair", "combined"), default="combined",
                        help="Top row: eigenvalue and timescale panels or one combined panel (default).")
    parser.add_argument("--modes", type=int, default=plot_spectrum.DEFAULT_MODES,
                        help="Modes in the combined spectrum panel.")
    parser.add_argument("--drop", nargs="+", default=[], metavar="STATE:SAMPLE",
                        help="Selected frames to leave out of the render, e.g. 2:0.")
    args = parser.parse_args()

    tag = ("" if args.slow_modes == DEFAULT_SLOW_MODES else
           f"{1 + len(args.slow_modes)}states_modes{''.join(map(str, args.slow_modes))}")
    if args.select == "typical":
        tag = (tag + "_" if tag else "") + "typical"
    out_dir = OUT / (tag + "_" + args.model if tag else args.model)
    if args.refresh or not (out_dir / "results.npz").exists():
        compute(args.runs, args.burn_in, args.model, args.device, args.seed, args.slow_modes, out_dir, args.select)
    results = load_npz(out_dir / "results.npz")
    config = {**RENDER_CONFIG, "timeout": 1200}  # helical groups render slowly
    if args.fast_render:
        config.update(cpu_threads=16, shadows=False, size=(1000, 1250))
    drops = [tuple(map(int, item.split(":"))) for item in args.drop]
    kept = [[sample for sample in range(SAMPLES_PER_STATE) if (state, sample) not in drops]
            for state in range(len(results["selected_run_ids"]))]
    selected = {key: [results["selected_" + key][state][rows] for state, rows in enumerate(kept)]
                for key in ("run_ids", "xtc_frames", "angles")}
    render_dir = out_dir / ("structures_fast" if args.fast_render else "structures")
    if (MD_DIR / "structure.gro").exists():
        images = render_groups(
            MD_DIR, render_dir, selected["run_ids"],
            selected["xtc_frames"], selected["angles"], load_npz(DATASET)["atom_quads"],
            force=args.render, **config,
        )
    else:
        images = [render_dir / f"state{state}.png" for state in range(len(kept))]
        missing = [str(image) for image in images if not image.exists()]
        if missing:
            sys.exit(f"No MD trajectories in {MD_DIR} and no saved renders: {', '.join(missing)}")
        print(f"No MD trajectories in {MD_DIR}; using the saved renders in {render_dir}.", flush=True)
    (HERE / "figures").mkdir(exist_ok=True)
    combined = args.spectrum == "combined"
    suffix = (("_" + tag if tag else "") + ("_combined" if combined else "") + "_" + args.model
              + ("_fast" if args.fast_render else ""))
    if tag == "typical" and combined and args.model == PAPER_MODEL and not args.fast_render:
        suffix = ""
    plot(results, images, HERE / "figures" / f"spectrum_structures{suffix}.pdf",
         combined_modes=args.modes if combined else None, model=args.model)


if __name__ == "__main__":
    main()
