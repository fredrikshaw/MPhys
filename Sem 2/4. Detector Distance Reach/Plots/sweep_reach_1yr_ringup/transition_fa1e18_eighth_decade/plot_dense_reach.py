"""Plot the self-interacting transition reach and two one-year merger radii."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def merger_reference(comparison):
    sys.path.insert(0,str(comparison))
    sys.path.insert(0,str(comparison.parents[1]))
    # Extend only the rate boundaries, using the same model as merger_reference.csv.
    from DetectorReach import compute_merger_reach_curve
    from merger_reference import read_merger_reference
    radii = read_merger_reference(comparison/'merger_reference.csv')
    for fraction in (1., .001):
        original = sorted((r for r in radii if float(r['f_pbh'])==fraction),
                          key=lambda r: float(r['post_merger_mass_solar']))
        join = float(original[0]['post_merger_mass_solar'])
        mass, distance, _ = compute_merger_reach_curve(
            post_merger_mass_range=(1e-14,join), num_points=18,
            a_star_threshold=.6, spin_model='matched', mass_sigma=.5, fpbh=fraction,
            t_over_t0=1., rate_grid_points=90)
        assert np.all(np.isfinite(distance)) and np.all(distance>0)
        np.testing.assert_allclose(distance[-1],float(original[0]['legacy_radius_kpc']),rtol=1e-9,atol=0.)
        radii.extend(dict(f_pbh=fraction,post_merger_mass_solar=m,legacy_radius_kpc=r)
                     for m,r in zip(mass[:-1],distance[:-1]))
    return radii


def draw_transition_panel(ax, rows, radii, styles, *, mass_limits=None, radius_column='legacy_radius_kpc', bounded_curve=None, event_curves=None):
    from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator, NullFormatter

    coupling, = {r['coupling'] for r in rows}
    assert coupling in ('1e18', 'inf')
    fa_label = r'\infty' if coupling=='inf' else r'10^{18}\,\mathrm{GeV}'
    assert {r['family'] for r in rows} == {'transition'}
    channel, = {r['channel'] for r in rows}
    masses = np.array(sorted({float(r['mass_solar']) for r in rows}))
    assert len(masses) == 129
    if mass_limits is None:
        mass_limits = (masses[0], masses[-1])
    ylim = (1e-26, 1e8)

    ax.set(xscale='log', yscale='log', xlim=mass_limits, ylim=ylim,
           xlabel=r'$M_{\rm PBH}\ [M_\odot]$', ylabel=r'$d_{\rm max}\ [\mathrm{kpc}]$')
    signal = channel.replace('->', r'\to ')
    ax.set_title(rf'${signal}$ transition    ·    $f_a={fa_label}$',
                 loc='left', fontsize=13, pad=7)
    ax.xaxis.set_major_locator(FixedLocator(10.**np.arange(-14,3,2)))
    ax.xaxis.set_minor_locator(FixedLocator(10.**np.arange(-13,2,2)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator(10.**np.arange(-25,6,5)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.grid(True, which='major', color='.86', lw=.6, ls='--')
    ax.set_axisbelow(True)

    # Missing masses split a detector's curve into its distinct eligible intervals.
    for key, (name, color, _, style) in styles.items():
        samples = sorted((r for r in rows if r['detector'] == key),
                         key=lambda r: float(r['mass_solar']))
        assert np.array_equal([float(r['mass_solar']) for r in samples], masses)
        reach = [float(r['distance_kpc']) if r['status'] == 'eligible' else np.nan
                 for r in samples]
        ax.plot(masses, reach, color=color, ls=style, lw=1.5, marker='None', label=name)

    from plot_detector_reaches import draw_event_radii
    if event_curves is None:
        event_curves = []
        for fraction in (1., .001):
            ref = sorted((r for r in radii if float(r['f_pbh']) == fraction),
                         key=lambda r: float(r['post_merger_mass_solar']))
            x = np.array([float(r['post_merger_mass_solar']) for r in ref])
            y = np.array([float(r[radius_column]) for r in ref])
            label = f'{fraction:g}'
            if fraction == 1. and bounded_curve is not None:
                x, y = bounded_curve
                label = r'f_{\max}(m)'
            event_curves.append((x, y, label))
    for x, y, _ in event_curves:
        assert np.all(y > 0) and x[0] <= mass_limits[0] and x[-1] >= mass_limits[1]
    draw_event_radii(ax, event_curves, ylim[1])

    ax.text(.045,.956 if radius_column=='paper_normalized_radius_kpc' else .905,'> 1 event per year', transform=ax.transAxes, fontsize=11,
            ha='left', va='center', color='#272727')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--comparison-dir', type=Path, default=HERE.parent)
    parser.add_argument('--data-dir', type=Path, default=HERE)
    parser.add_argument('--output-dir', type=Path, default=HERE)
    args = parser.parse_args()
    sys.path.insert(0, str(args.comparison_dir.resolve()))
    from plot_detector_reaches import styles, plt

    rows = read_csv(args.data_dir / 'reach.csv')
    radii = merger_reference(args.comparison_dir.resolve())
    plt.rcParams.update({'font.family':'serif', 'mathtext.fontset':'stix', 'text.usetex':False,
                         'axes.labelsize':12, 'xtick.labelsize':9, 'ytick.labelsize':9,
                         'savefig.dpi':200})
    fig, ax = plt.subplots(figsize=(9.5, 7.05))
    fig.subplots_adjust(left=.11, right=.98, top=.935, bottom=.25)
    draw_transition_panel(ax, rows, radii, styles)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.52,.012), ncol=4,
               frameon=False, fontsize=8.5, handlelength=2.45, columnspacing=1.3)
    for ext in ('png','pdf'):
        fig.savefig(args.output_dir / f'reach_transition_fa_1e18_dense.{ext}')
    plt.close(fig)


if __name__=='__main__':
    main()
