"""Eigenvalues and timescales of the deca-alanine model, in the style of the alanine dipeptide figure.

    python DecaAlanine/plot_spectrum.py [--model ftA4] [--basis "+ residue 2"] [--modes 7]

Reads the gEDMD rates of ``basis_study.py`` (nothing is recomputed):
``data/basis/MODEL.json`` and ``MODEL_state.json`` (DMC walkers, constant and
state-dependent diffusion). Rates are the in-sample estimates on the pooled
samples.

The rate and timescale curves cross, so the legends go in the gaps above and
below the crossing; the script checks that no curve passes through a legend.

Writes ``figures/eigenvalues_timescales_combined[_modesN].pdf``; ``_modesN``
appears when ``--modes`` is not the default 7.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

HERE = Path(__file__).resolve().parent
BASIS = HERE / "data" / "basis"
FIGURES = HERE / "figures"

# Style of AlanineDipeptide/plot_figures.py (plot_eigenvalues_timescales_combined).
FIGURE_SIZE = (10.8, 6.0)
TITLE_SIZE = 23.4
AXIS_LABEL_SIZE = 20
TICK_LABEL_SIZE = 15
LEGEND_SIZE = 17
DEFAULT_MODES = 7

SERIES = (  # suffix, label, eigenvalue colour, timescale colour, line style
    ("", "constant diffusion", "tab:green", "tab:blue", "s--"),
    ("_state", "state-dependent diffusion", "tab:green", "tab:blue", "o-"),
)


def load(label, basis):
    return json.loads((BASIS / f"{label}.json").read_text())["results"][basis]


def curve_points(axes, samples=200):
    """Display coordinates densely along every plotted curve."""
    points = []
    for axis in axes:
        for line in axis.get_lines():
            xy = axis.transData.transform(np.column_stack(line.get_data()))
            for start, end in zip(xy[:-1], xy[1:]):
                points.append(start + np.linspace(0, 1, samples)[:, None] * (end - start))
    return np.concatenate(points)


def clear(legends, points, renderer, pad=6.0):
    """True when no curve point (markers included, via ``pad`` pixels) lies inside a legend."""
    for legend in legends:
        box = legend.get_window_extent(renderer)
        inside = ((points[:, 0] > box.x0 - pad) & (points[:, 0] < box.x1 + pad)
                  & (points[:, 1] > box.y0 - pad) & (points[:, 1] < box.y1 + pad))
        if inside.any():
            return False
    return True


def place_legends(fig, ax, ax_time):
    """Eigenvalue legend above the crossing, timescale legend below it, clear of the curves.

    Tries legend centres across the axis with growing vertical margins; the
    margins only add white space above and below the curves.
    """
    renderer = fig.canvas.get_renderer()
    legends = []
    for margin in np.arange(0.05, 0.45, 0.025):
        for axis in (ax, ax_time):
            axis.margins(y=margin)
            axis.autoscale_view()
        fig.canvas.draw()
        points = curve_points((ax, ax_time))
        for x in np.linspace(0.2, 0.8, 49):
            for legend in legends:
                legend.remove()
            legends = []
            for axis, title, loc, y in ((ax, "Eigenvalues", "upper center", 0.99),
                                        (ax_time, "Timescales", "lower center", 0.01)):
                legend = axis.legend(title=title, loc=loc, bbox_to_anchor=(x, y), frameon=False,
                                     fontsize=LEGEND_SIZE, title_fontsize=LEGEND_SIZE)
                plt.setp([legend.get_title(), *legend.get_texts()], alpha=0.75)
                legends.append(legend)
            if clear(legends, points, renderer):
                return
    raise SystemExit("No legend position clear of the curves was found.")


def draw_spectrum(fig, ax, model, basis, n_modes):
    """Eigenvalues (left axis) and timescales (right axis) of both diffusion models on ``ax``."""
    modes = np.arange(1, n_modes + 1)
    ax_time = ax.twinx()
    ax.set_yscale("log")
    ax_time.set_yscale("log")
    for suffix, label, rate_color, time_color, style in SERIES:
        rates = np.array(load(model + suffix, basis)["rates"][:n_modes])
        ax.plot(modes, rates, style, color=rate_color, lw=2, label=label)
        ax_time.plot(modes, 1 / rates, style, color=time_color, lw=1.8, label=label)

    ax.set(title="Eigenvalues and timescales", xlabel=r"Mode index $j$",
           ylabel=r"Generator eigenvalue $\lambda_j$", xticks=modes)
    ax_time.set_ylabel(r"Relaxation time $1/\lambda_j$")
    ax.title.set_size(TITLE_SIZE)
    for axis in (ax, ax_time):
        axis.xaxis.label.set_size(AXIS_LABEL_SIZE)
        axis.yaxis.label.set_size(AXIS_LABEL_SIZE)
        axis.tick_params(axis="both", which="both", labelsize=TICK_LABEL_SIZE)
        # The rates span less than a decade: label 1, 1.5, 2, 3, 5, 7 times powers of ten.
        axis.yaxis.set_major_locator(LogLocator(subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0)))
        axis.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        axis.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, alpha=0.25)
    place_legends(fig, ax, ax_time)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="ftA4")
    parser.add_argument("--basis", default="+ residue 2")
    parser.add_argument("--modes", type=int, default=DEFAULT_MODES)
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
    draw_spectrum(fig, ax, args.model, args.basis, args.modes)
    FIGURES.mkdir(exist_ok=True)
    stem = "eigenvalues_timescales_combined" + (f"_modes{args.modes}" if args.modes != DEFAULT_MODES else "")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIGURES / stem}.pdf (model {args.model}, basis {args.basis!r})")


if __name__ == "__main__":
    main()
