"""MetaD free-energy figure with the reweighted MetaD histogram in the top-left panel.

The top row compares

- left: -kT ln of the histogram of the MetaD frames, reweighted to remove the bias;
- right: the Fourier fit of the MetaD free energy (``energy_fit``), the surface DMC uses.

The bottom row shows the fitted diffusion tensor. Two versions are written:

- ``final``: every frame i is weighted by exp(V_final(s_i)/kT), with V_final the
  final accumulated bias at the frame's (phi, psi) (``COLVAR_REWEIGHT``, column
  ``meta.bias``).
- ``td``: time-dependent (Tiwary-Parrinello) weights
  exp([V(s_i, t_i) - c(t_i)]/kT), where V(s, t) is the bias built from the hills
  deposited before t (``HILLS``) and
  c(t) = kT ln[ int exp(gamma/(gamma-1) V(s,t)/kT) ds / int exp(V(s,t)/((gamma-1) kT)) ds ],
  with gamma the bias factor. The integrals are sums over a 128 x 128 grid.

PLUMED writes well-tempered hill heights multiplied by gamma/(gamma-1). The
script rescales them by a factor fitted so that the summed hills reproduce
PLUMED's own final bias in ``COLVAR_REWEIGHT``, and prints that check.

Output: figures/free_energy_diffusion_reweighted_final_v4.pdf, the ``final``
version in the v4 style of the MD figure (every colorbar horizontal below its
panels, larger text, a_phipsi in viridis over its range). The ``td`` version
is computed and its fit error printed, but not drawn.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import RegularGridInterpolator

DIRECTORY = Path(__file__).resolve().parent
RAW = DIRECTORY / "data/raw"
GAS_CONSTANT_KJ_MOL_K = 8.314462618e-3
ENERGY_CMAP = "magma"
DIAGONAL_CMAP = "viridis"
CROSS_CMAP = "coolwarm"
DIFFUSION_LEVELS = 24
SAVE_DPI = 300
FRAME_SPACING_PS = 0.2  # nstxout = 100 steps of 2 fs
BINS = 50  # histogram bins per angle
GRID = 128  # grid for the c(t) integrals
POINT_CHUNK = 25  # frames per GPU chunk when summing hills
HILL_BLOCK = 100  # hills per block when accumulating the grid bias
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64

# Same style as the MD figure (AlanineDipeptide/plot_figures.py): free energies in
# units of kT (beta F), levels 0-14, and the size, spacing and fonts of its v2,
# with the tensor colorbars below their panels.
FIGURE_SIZE = (17.2, 16.2)
ROW_HEIGHTS = (1.0, 1.0)
ROW_GAP = 0.08
FREE_ENERGY_LEVELS = np.linspace(0.0, 14.0, 29)
HISTOGRAM_TITLE = "Free energy from\nreweighted histogram"
FREE_ENERGY_COLORBAR_LABEL = r"$ F(\phi,\psi)-\min( F)$"
TOP_FONTS = dict(title=28, label=32, tick=24, colorbar_label=26, colorbar_tick=22)
BOTTOM_FONTS = dict(title=33, label=32, tick=24, colorbar_label=26, colorbar_tick=22)

# v4: matches free_energy_diffusion_v4.pdf of AlanineDipeptide/plot_figures.py.
V4_FIGURE_SIZE = (17.2, 19.6)
V4_ROW_HEIGHTS = (1.3, 1.0)
V4_FREE_ENERGY_COLORBAR_LABEL = "Free energy"
V4_TOP_FONTS = dict(title=34, label=32, tick=24, colorbar_label=32, colorbar_tick=26)
V4_BOTTOM_FONTS = dict(title=33, label=32, tick=24, colorbar_label=32, colorbar_tick=26)


def contour_field(ax, phi, psi, values, levels, cmap, *, extend, contour_lines=True):
    """Wrap neighboring cells so contours cover the periodic domain edges."""
    x = np.r_[phi[-1] - 2 * np.pi, phi, phi[0] + 2 * np.pi]
    y = np.r_[psi[-1] - 2 * np.pi, psi, psi[0] + 2 * np.pi]
    field = np.pad(values, 1, mode="wrap")
    filled = ax.contourf(x, y, field, levels=levels, cmap=cmap, extend=extend)
    # Matching edges avoid hairline seams between vector-filled regions.
    filled.set_edgecolor("face")
    filled.set_linewidth(0.1)
    if contour_lines:
        ax.contour(
            x, y, field, levels=levels[::2], colors="white", linewidths=0.3, alpha=0.45
        )
    return filled


def colorbar_extend(levels, *fields):
    """Colorbar arrows only on the sides where some finite value leaves the levels."""
    values = np.concatenate([np.ravel(f) for f in fields])
    values = values[np.isfinite(values)]
    below, above = values.min() < levels[0], values.max() > levels[-1]
    return {(False, False): "neither", (True, False): "min",
            (False, True): "max", (True, True): "both"}[below, above]


def periodic(d):
    return torch.remainder(d + np.pi, 2 * np.pi) - np.pi


def gaussians(points, centres, sigmas, heights):
    """Hill values, shape (len(points), len(centres)); plain Gaussians on the torus."""
    d = periodic(points[:, None, :] - centres[None])
    return heights[None] * torch.exp(-0.5 * ((d / sigmas[None]) ** 2).sum(-1))


def bias_at_frames(points, centres, sigmas, heights, hills_before=None):
    """Bias at each frame; with hills_before, frame j only sees the first hills_before[j] hills."""
    index = torch.arange(len(centres), device=DEVICE)
    out = torch.zeros(len(points), dtype=DTYPE, device=DEVICE)
    for a in range(0, len(points), POINT_CHUNK):
        g = gaussians(points[a : a + POINT_CHUNK], centres, sigmas, heights)
        if hills_before is not None:
            g = g * (index[None] < hills_before[a : a + POINT_CHUNK, None])
        out[a : a + POINT_CHUNK] = g.sum(1)
    return out


def offsets(centres, sigmas, heights, gamma, kT):
    """c after n hills, n = 0 ... len(centres), from the bias on a GRID x GRID mesh."""
    axis = -np.pi + (np.arange(GRID) + 0.5) * 2 * np.pi / GRID
    grid = torch.tensor(
        np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2),
        dtype=DTYPE,
        device=DEVICE,
    )
    c = np.zeros(len(centres) + 1)
    running = torch.zeros(len(grid), dtype=DTYPE, device=DEVICE)
    for a in range(0, len(centres), HILL_BLOCK):
        b = slice(a, a + HILL_BLOCK)
        g = gaussians(grid, centres[b], sigmas[b], heights[b]).T  # (hills, grid)
        cumulative = running[None] + torch.cumsum(g, 0)  # bias after each hill
        numerator = torch.logsumexp(gamma / (gamma - 1) * cumulative / kT, 1)
        denominator = torch.logsumexp(cumulative / ((gamma - 1) * kT), 1)
        c[a + 1 : a + 1 + len(g)] = (kT * (numerator - denominator)).cpu().numpy()
        running = cumulative[-1]
    return c


def reweighted_free_energy(phi, psi, log_weights, kT):
    """-kT ln of the weighted histogram in kJ/mol, indexed [psi, phi]; NaN where empty."""
    edges = np.linspace(-np.pi, np.pi, BINS + 1)
    w = np.exp(log_weights - log_weights.max())
    counts, _, _ = np.histogram2d(phi, psi, bins=edges, weights=w)
    free = np.where(counts > 0, -kT * np.log(np.where(counts > 0, counts, 1.0)), np.nan)
    free -= np.nanmin(free)
    effective = w.sum() ** 2 / (w**2).sum()
    return free.T, 0.5 * (edges[1:] + edges[:-1]), effective


def rms_against_fit(free, centres, data, kT, cutoff_kt=12.0):
    """RMS (in kT) of the histogram free energy against the Fourier fit, bins below the cutoff."""
    axis = data["phi"]
    extended = np.r_[axis, axis[0] + 2 * np.pi]
    fit = np.pad(data["energy_fit"] * kT, ((0, 1), (0, 1)), mode="wrap")  # [psi, phi]
    interpolate = RegularGridInterpolator((extended, extended), fit)
    psi_c, phi_c = np.meshgrid(centres, centres, indexing="ij")
    reference = interpolate(np.column_stack((psi_c.ravel(), phi_c.ravel()))).reshape(
        free.shape
    )
    reference -= reference.min()
    mask = np.isfinite(free) & (reference < cutoff_kt * kT)
    shift = np.mean(free[mask] - reference[mask])
    return np.sqrt(np.mean((free[mask] - reference[mask] - shift) ** 2)) / kT, int(
        mask.sum()
    )


def draw(data, free, centres, title, kT, output, v4=False):
    """Free energies (top) and fitted tensor (bottom); ``v4`` selects the v4 style."""
    top_fonts, bottom_fonts = (V4_TOP_FONTS, V4_BOTTOM_FONTS) if v4 else (TOP_FONTS, BOTTOM_FONTS)
    panels = (
        (centres, centres, free / kT, title),  # kJ/mol -> kT
        (data["phi"], data["psi"], data["energy_fit"], "Free energy from\nFourier fit"),  # already kT
    )
    fig = plt.figure(figsize=V4_FIGURE_SIZE if v4 else FIGURE_SIZE, layout="constrained")
    rows = fig.add_gridspec(2, 1, height_ratios=V4_ROW_HEIGHTS if v4 else ROW_HEIGHTS,
                            hspace=ROW_GAP)
    top = rows[0].subgridspec(1, 2)
    bottom = rows[1].subgridspec(1, 3)
    energy_axes = [fig.add_subplot(top[0, i]) for i in range(2)]
    tensor_axes = [fig.add_subplot(bottom[0, i]) for i in range(3)]
    for ax, (x, y, surface, label) in zip(energy_axes, panels):
        image = contour_field(
            ax,
            x,
            y,
            surface - np.nanmin(surface),
            FREE_ENERGY_LEVELS,
            ENERGY_CMAP,
            extend="max",
        )
        ax.set_title(label, fontsize=top_fonts["title"])
    if v4:
        energy_bar = fig.colorbar(
            image, ax=energy_axes, label=V4_FREE_ENERGY_COLORBAR_LABEL,
            location="bottom", shrink=0.8, aspect=34, pad=0.03,
        )
    else:
        energy_bar = fig.colorbar(
            image, ax=energy_axes, shrink=0.90, label=FREE_ENERGY_COLORBAR_LABEL
        )

    tensor = data["diffusion_fitted"]
    n = tensor.shape[0]
    axis = np.linspace(-np.pi, np.pi, n, endpoint=False) + np.pi / n
    diagonal = np.r_[tensor[..., 0, 0].ravel(), tensor[..., 1, 1].ravel()]
    diagonal_levels = np.linspace(diagonal.min(), diagonal.max(), DIFFUSION_LEVELS)
    if v4:
        # Viridis over the sampled range, like the diagonal components.
        cross_cmap = DIAGONAL_CMAP
        cross_levels = np.linspace(tensor[..., 0, 1].min(), tensor[..., 0, 1].max(),
                                   DIFFUSION_LEVELS)
    else:
        cross_cmap = CROSS_CMAP
        cross_limit = np.max(np.abs(tensor[..., 0, 1]))
        cross_levels = np.linspace(-cross_limit, cross_limit, DIFFUSION_LEVELS + 1)
    # The two diagonal panels share one colorbar, so they share its arrows.
    diagonal_extend = colorbar_extend(diagonal_levels, tensor[..., 0, 0], tensor[..., 1, 1])
    extends = (diagonal_extend, diagonal_extend, colorbar_extend(cross_levels, tensor[..., 0, 1]))
    images = []
    for ax, (i, j), levels, cmap, label, extend in zip(
        tensor_axes,
        ((0, 0), (1, 1), (0, 1)),
        (diagonal_levels, diagonal_levels, cross_levels),
        (DIAGONAL_CMAP, DIAGONAL_CMAP, cross_cmap),
        (
            r"$a_{\phi\phi}(\phi,\psi)$",
            r"$a_{\psi\psi}(\phi,\psi)$",
            r"$a_{\phi\psi}(\phi,\psi)$",
        ),
        extends,
    ):
        images.append(
            contour_field(
                ax,
                axis,
                axis,
                tensor[..., i, j],
                levels,
                cmap,
                extend=extend,
                contour_lines=False,
            )
        )
        ax.set_title(label, fontsize=bottom_fonts["title"])
    # v4: two lines, since at its font size the off-diagonal label is wider than its panel.
    separator = "\n" if v4 else " "
    diagonal_bar = fig.colorbar(
        images[0], ax=tensor_axes[:2], label=f"Diagonal{separator}tensor value",
        location="bottom", shrink=0.8, aspect=34, pad=0.03,
    )
    cross_bar = fig.colorbar(
        images[2], ax=tensor_axes[2], label=f"Off-diagonal{separator}tensor value",
        location="bottom", shrink=0.95, aspect=17, pad=0.03,
    )
    ticks, labels = [-np.pi, 0.0, np.pi], [r"$-\pi$", "0", r"$\pi$"]
    for axes, fonts in (
        (energy_axes, top_fonts),
        (tensor_axes, bottom_fonts),
    ):
        for ax in axes:
            ax.set_rasterization_zorder(2.1)
            ax.set(xlim=(-np.pi, np.pi), ylim=(-np.pi, np.pi), aspect="equal")
            ax.set_xticks(ticks, labels)
            ax.set_yticks(ticks, labels)
            ax.set_xlabel(r"$\phi$", fontsize=fonts["label"])
            ax.set_ylabel(r"$\psi$", fontsize=fonts["label"])
            ax.tick_params(labelsize=fonts["tick"])
    for bar, fonts in (
        (energy_bar, top_fonts),
        (diagonal_bar, bottom_fonts),
        (cross_bar, bottom_fonts),
    ):
        bar.set_label(bar.ax.get_xlabel() or bar.ax.get_ylabel(), fontsize=fonts["colorbar_label"])
        bar.ax.tick_params(labelsize=fonts["colorbar_tick"])
        tk = MaxNLocator(nbins=4).tick_values(bar.vmin, bar.vmax)
        bar.set_ticks(tk[(tk >= bar.vmin) & (tk <= bar.vmax)])
        bar.minorticks_off()
    output.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.compression": 9}):
        fig.savefig(output, dpi=SAVE_DPI)
    plt.close(fig)
    print(f"Saved {output}")


def plot_final(data):
    """Draw the paper histogram without reconstructing the time-dependent bias."""
    if "colvar_phi" in data and "colvar_psi" in data:
        phi, psi, final_bias = data["colvar_phi"], data["colvar_psi"], data["final_bias"]
    else:
        # Older results saved the final bias but omitted the corresponding angles.
        phi, psi, final_bias = np.loadtxt(RAW / "COLVAR_REWEIGHT", comments="#",
                                         usecols=(1, 2, 3), unpack=True)
    kT = GAS_CONSTANT_KJ_MOL_K * json.loads(str(data["config"]))["shared"]["temperature_k"]
    free, centres, _ = reweighted_free_energy(phi, psi, final_bias / kT, kT)
    draw(data, free, centres, HISTOGRAM_TITLE, kT,
         DIRECTORY / "figures/free_energy_diffusion_reweighted_final_v4.pdf", v4=True)


def main():
    colvar = np.loadtxt(
        RAW / "COLVAR_REWEIGHT", comments="#"
    )  # frame, phi, psi, final bias
    hills = np.loadtxt(
        RAW / "HILLS", comments="#"
    )  # time, phi, psi, sigmas, height, gamma
    with np.load(DIRECTORY / "data/results.npz", allow_pickle=False) as saved:
        data = dict(saved)
    kT = (
        GAS_CONSTANT_KJ_MOL_K
        * json.loads(str(data["config"]))["shared"]["temperature_k"]
    )
    phi, psi, final_bias = colvar[:, 1], colvar[:, 2], colvar[:, 3]
    gamma = float(hills[0, 6])
    frame_time = np.arange(len(phi)) * FRAME_SPACING_PS

    as_tensor = lambda a: torch.tensor(a, dtype=DTYPE, device=DEVICE)
    centres, sigmas, heights = (
        as_tensor(hills[:, 1:3]),
        as_tensor(hills[:, 3:5]),
        as_tensor(hills[:, 5]),
    )
    points = as_tensor(np.column_stack((phi, psi)))

    # Height convention: fit the scale so the summed hills give PLUMED's final bias.
    check = slice(0, len(phi), 50)
    summed = bias_at_frames(points[check], centres, sigmas, heights).cpu().numpy()
    scale = float(summed @ final_bias[check] / (summed @ summed))
    residual = scale * summed - final_bias[check]
    print(
        f"hill heights x {scale:.4f} (gamma/(gamma-1) convention gives {(gamma - 1) / gamma:.4f}); "
        f"vs PLUMED final bias: RMS {residual.std():.3f}, max {np.abs(residual).max():.3f} kJ/mol"
    )
    heights = heights * scale

    hills_before = np.searchsorted(hills[:, 0], frame_time, side="left")
    bias_then = (
        bias_at_frames(
            points, centres, sigmas, heights, torch.tensor(hills_before, device=DEVICE)
        )
        .cpu()
        .numpy()
    )
    c = offsets(centres, sigmas, heights, gamma, kT)
    print(f"c(t) at the end of the run: {c[-1]:.2f} kJ/mol")

    versions = {
        "final": (final_bias / kT, HISTOGRAM_TITLE),
        "td": ((bias_then - c[hills_before]) / kT, HISTOGRAM_TITLE),
    }
    for label, (log_weights, title) in versions.items():
        free, centres_1d, effective = reweighted_free_energy(phi, psi, log_weights, kT)
        rms, bins = rms_against_fit(free, centres_1d, data, kT)
        print(
            f"{label}: effective frames {effective:.0f} of {len(phi)}; "
            f"RMS vs Fourier fit {rms:.2f} kT over {bins} bins below 12 kT"
        )
        if label == "final":  # The paper figure.
            draw(
                data,
                free,
                centres_1d,
                title,
                kT,
                DIRECTORY / "figures/free_energy_diffusion_reweighted_final_v4.pdf",
                v4=True,
            )


if __name__ == "__main__":
    main()
