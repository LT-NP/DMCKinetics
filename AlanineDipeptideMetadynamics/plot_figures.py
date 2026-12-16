"""Render the two metadynamics paper figures from saved numerical arrays.

free_energy_diffusion_reweighted_final_v4.pdf comes from
``plot_reweighted_free_energy.py`` (reads data/results.npz, built by
``compute_data.py``). eigenvalues_timescales.pdf comes from the long plain-DMC
run (``long_dmc.py``, data/long_dmc), if present.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Sizes in inches and points. Each figure can override COMMON_FONTS below.
COMMON_FONTS = dict(title=17, label=15, tick=12, legend=12)
FIGURES = {
    'metadynamics_overview': dict(size=(13, 10), fonts={}),
    'fes_convergence': dict(size=(15, 9), fonts={}),
    'free_energy_fit': dict(size=(15, 5), fonts={}),
    'diffusion_fit': dict(size=(15, 9), fonts={}),
    'quantum_potentials': dict(size=(12, 5), fonts={}),
    'dmc_density': dict(size=(15, 5), fonts={}),
    'dmc_reference_energy': dict(size=(8, 4), fonts={}),
    'eigenvalues_timescales_with_fem': dict(
        size=(10.8, 6.0), fonts=dict(title=23.4, label=20, tick=15, legend=17)
    ),
    'eigenvalues_timescales': dict(
        size=(10.8, 6.0), fonts=dict(title=23.4, label=20, tick=15, legend=17)
    ),
}
# Same figures with error bars (standard error over the independent DMC populations).
FIGURES |= {f'{name}_errorbars': FIGURES[name]
            for name in ('eigenvalues_timescales', 'eigenvalues_timescales_with_fem')}
ERRORBAR_STYLE = dict(capsize=4, elinewidth=1.4, capthick=1.4)
FIGURES['eigenvalues_relative_error'] = dict(size=(8.0, 4.5), fonts=dict(title=17, label=15, tick=13, legend=13))
ENERGY_MAX_KBT = 20.0
ENERGY_CMAP = 'magma_r'
DIFFUSION_CMAP = 'viridis'
QUANTUM_CMAP = 'coolwarm'
RESIDUAL_CMAP = 'coolwarm'
QUANTUM_PERCENTILES = (1, 99)
DENSITY_PERCENTILE = 99
LINE_WIDTH = 1.6
TRACE_MAX_POINTS = 5000
SAVE_DPI = 180
# Match ModelSystems/DoubleWell: separate eigenvalue and timescale legends.
SPECTRUM_LEGEND = dict(eigenvalues_y=0.72, timescales_y=0.25, text_alpha=0.75)
SPECTRUM_LEGEND_SPACE = 0.55  # Extra mode-axis span for the two two-entry legends.
SPECTRUM_ANNOTATION_SIZE = 18
SPECTRUM_LINE_WIDTHS = dict(eigenvalues=2.0, timescales=1.8)
NO_FEM_SPECTRUM_SERIES = (
    ('constant', 'constant diffusion', 'tab:green', 'tab:blue', 's--'),
    ('tensor', 'state-dependent diffusion', 'tab:green', 'tab:blue', 'o-'),
)
SPECTRUM_SERIES = (
    ('tensor', r'DMC+gEDMD $a(z)$', 'tab:green', 'tab:red', 'o-'),
    ('constant', r'DMC+gEDMD $a_0$', 'tab:green', 'tab:red', 'v-.'),
)
DIRECTORY = Path(__file__).resolve().parent


def figure(name, rows=1, columns=1):
    return plt.subplots(rows, columns, figsize=FIGURES[name]['size'], layout='constrained')


def save(fig, name):
    fonts = COMMON_FONTS | FIGURES[name]['fonts']
    for ax in fig.axes:  # Includes colorbar axes.
        ax.title.set_fontsize(fonts['title'])
        ax.xaxis.label.set_size(fonts['label'])
        ax.yaxis.label.set_size(fonts['label'])
        ax.tick_params(labelsize=fonts['tick'])
        if ax.get_legend():
            plt.setp(ax.get_legend().get_texts(), fontsize=fonts['legend'])
    output = DIRECTORY / 'figures'
    output.mkdir(exist_ok=True)
    options = dict(bbox_inches='tight') if name == 'eigenvalues_timescales' else {}
    fig.savefig(output / f'{name}.pdf', dpi=SAVE_DPI, **options)
    plt.close(fig)


def field(fig, ax, values, title, *, cmap=ENERGY_CMAP, vmin=None, vmax=None, label=None):
    """Plot a (psi, phi) field using its periodic cell edges."""
    image = ax.imshow(values, origin='lower', extent=(-np.pi, np.pi, -np.pi, np.pi),
                      cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    ax.set(title=title, xlabel=r'$\phi$', ylabel=r'$\psi$')
    ax.set_xticks([-np.pi, 0, np.pi], [r'$-\pi$', '0', r'$\pi$'])
    ax.set_yticks([-np.pi, 0, np.pi], [r'$-\pi$', '0', r'$\pi$'])
    if label:
        fig.colorbar(image, ax=ax, label=label, shrink=0.85)
    return image


def plot_spectrum(data, *, include_fem=False, errors=False):
    """Plot the DMC spectra, optionally with the fitted-tensor FEM and with error bars.

    With ``errors``, each DMC series gets +- one standard error from
    ``data['<key>_rates_se']`` on the eigenvalues and the propagated error
    ``se / lambda^2`` on the timescales.
    """
    name = 'eigenvalues_timescales_with_fem' if include_fem else 'eigenvalues_timescales'
    if errors:
        name += '_errorbars'
    fonts = COMMON_FONTS | FIGURES[name]['fonts']
    fig, ax = figure(name)
    ax_time = ax.twinx()
    ax.set_yscale('symlog', linthresh=1e-5)
    ax_time.set_yscale('log')
    # Omit the stationary mode and retain the first relaxing mode's index j=1.
    modes = np.arange(1, len(data['tensor_rates']))
    series = SPECTRUM_SERIES if include_fem else NO_FEM_SPECTRUM_SERIES
    if include_fem:
        series = (('tensor_fem', 'FEM', 'black', 'black', 's--'),) + series
    for key, label, rate_color, time_color, style in series:
        rates = data[f'{key}_rates'][1:]
        ax.plot(modes, rates, style, color=rate_color,
                lw=SPECTRUM_LINE_WIDTHS['eigenvalues'], label=label)
        positive = rates > 1e-12
        ax_time.plot(modes[positive], 1 / rates[positive], style, color=time_color,
                     lw=SPECTRUM_LINE_WIDTHS['timescales'], label=label)
        if errors and f'{key}_rates_se' in data:
            se = data[f'{key}_rates_se'][1:]
            ax.errorbar(modes, rates, yerr=se, fmt='none', ecolor=rate_color, **ERRORBAR_STYLE)
            ax_time.errorbar(modes[positive], 1 / rates[positive], yerr=se[positive] / rates[positive] ** 2,
                             fmt='none', ecolor=time_color, **ERRORBAR_STYLE)
    ax.set(title='Eigenvalues and timescales', xlabel=r'Mode index $j$',
           ylabel=r'Generator eigenvalue $\lambda_j$', xticks=modes)
    ax_time.set_ylabel(r'Relaxation time $1/\lambda_j$')
    span = modes[-1] - modes[0]
    if include_fem:
        ax.set_xlim(modes[0] - 0.3, modes[-1] + SPECTRUM_LEGEND_SPACE * span)
    ax.grid(True, alpha=0.25)
    for axis, title, position in (
        (ax, 'Eigenvalues', SPECTRUM_LEGEND['eigenvalues_y']),
        (ax_time, 'Timescales', SPECTRUM_LEGEND['timescales_y'] if include_fem else 0.28),
    ):
        legend = axis.legend(title=title, loc='center right',
                             bbox_to_anchor=(0.99, position), frameon=False,
                             fontsize=fonts['legend'], title_fontsize=fonts['legend'])
        plt.setp([legend.get_title(), *legend.get_texts()],
                 alpha=SPECTRUM_LEGEND['text_alpha'])
    beta = json.loads(str(data['config']))['shared']['quantum_beta']
    ax.text(0.17, 0.05, rf'$\beta = {beta:g}$',
            transform=ax.transAxes, va='bottom', fontsize=SPECTRUM_ANNOTATION_SIZE,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='0.85',
                      linewidth=0.8, alpha=0.85))
    save(fig, name)


def plot_all(data, spectrum, no_fem_spectrum):
    """Write the two paper figures: the reweighted free energy (v4) and, if the
    long DMC run exists, the eigenvalue/timescale spectrum."""
    import plot_reweighted_free_energy
    plot_reweighted_free_energy.plot_final(data)

    if spectrum is not None:
        plot_spectrum(no_fem_spectrum)


def plot_relative_error(spectrum):
    """DMC eigenvalue error relative to FEM, per mode, with +- one standard error."""
    name = 'eigenvalues_relative_error'
    fig, ax = figure(name)
    modes = np.arange(1, len(spectrum['tensor_rates']))
    for shift, (key, label, color, marker) in zip((-0.08, 0.08), (
            ('tensor', r'fitted tensor $a(z)$', 'tab:green', 'o'),
            ('constant', r'constant tensor $a_0$', 'tab:blue', 's'))):
        fem = spectrum[f'{key}_fem_rates'][1:]
        rates = spectrum[f'{key}_rates'][1:]
        error = 100 * (rates / fem - 1)
        bar = 100 * spectrum[f'{key}_rates_se'][1:] / fem
        ax.errorbar(modes + shift, error, yerr=bar, fmt=marker, color=color, label=label, **ERRORBAR_STYLE)
    ax.axhline(0, color='k', lw=1)
    ax.set(title='Plain DMC + gEDMD vs FEM', xlabel=r'mode index $j$',
           ylabel=r'$100\,(\lambda_j^{\rm DMC}/\lambda_j^{\rm FEM}-1)$ (%)', xticks=modes)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    save(fig, name)


def long_dmc_spectrum(data):
    """Pooled rates of the long plain-DMC run with this model's FEM and config, or None."""
    path = DIRECTORY / 'data/long_dmc/results.npz'
    if not path.exists():
        print(f'No long DMC run in {path.parent}; run long_dmc.py for the spectrum figures.')
        return None
    with np.load(path, allow_pickle=False) as saved:
        run = dict(saved)
    spectrum = dict(tensor_rates=run['tensor_rates'], constant_rates=run['constant_rates'],
                    tensor_fem_rates=data['tensor_fem_rates'], constant_fem_rates=data['constant_fem_rates'],
                    config=data['config'])
    for key in ('tensor', 'constant'):
        # (windows, populations, modes): average each population over its windows,
        # then take the standard error over the independent populations.
        per_population = run[f'{key}_rates_window_replica'].mean(axis=0)
        spectrum[f'{key}_rates_se'] = per_population.std(axis=0, ddof=1) / np.sqrt(len(per_population))
    return spectrum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-data', action='store_true', help='Rebuild numerical inputs before plotting.')
    args = parser.parse_args()
    path = DIRECTORY / 'data/results.npz'
    if args.refresh_data or not path.exists():
        from compute_data import prepare_data
        path = prepare_data(refresh=args.refresh_data)
    with np.load(path, allow_pickle=False) as saved:
        data = dict(saved)
    spectrum = long_dmc_spectrum(data)
    plot_all(data, spectrum, spectrum)
    print(f"Saved figures to {DIRECTORY / 'figures'}")


if __name__ == '__main__':
    main()
