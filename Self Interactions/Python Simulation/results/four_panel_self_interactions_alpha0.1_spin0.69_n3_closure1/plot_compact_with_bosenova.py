"""Plot the existing n<=3 comparison and its per-level bosenova stopping thresholds."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext
import numpy as np

HERE = Path(__file__).resolve().parent
OCCUPATION_LIMITS = (1e-64, 1e7)
BAND_COLORS = {2: '#e5e5e5', 3: '#cccccc', 5: '#b2b2b2'}


def bosenova_occupation(n, fa, alpha0, planck_mass):
    """Same occupation normalisation and initial alpha as the solver's terminal event."""
    return (1024 * np.pi / (9 * alpha0**3)) * (n / 2)**4 * (fa / planck_mass)**2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sys.path.insert(0, str(HERE.parents[1]))
    from plot_self_interaction_comparison import PANEL_LABELS, STYLES, load_cases
    from run_self_interaction_comparison import CASES, DEFAULT_OUTPUT, add_comparison_selectors
    from self_interacting_superradiance import M_PL_GEV

    legacy = all((HERE / case / 'run_settings.json').is_file() for case in CASES)
    parser.add_argument('--runs', type=Path, default=HERE if legacy else DEFAULT_OUTPUT,
                        help='Data root containing the four comparison runs')
    add_comparison_selectors(parser)
    parser.add_argument('--output-dir', type=Path, default=HERE)
    args = parser.parse_args()
    runs_dir = args.runs.resolve()
    runs = load_cases(runs_dir, alpha=args.alpha, mass_solar=args.mass_solar,
                      spin=args.spin, target_years=args.target_years)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'serif', 'font.size':11, 'mathtext.fontset':'stix',
                         'text.usetex':False, 'axes.linewidth':.9, 'savefig.dpi':220})
    fig = plt.figure(figsize=(12, 6.4))
    outer = fig.add_gridspec(2, 2, left=.082, right=.98, bottom=.095, top=.982,
                             hspace=.075, wspace=.075)
    ax_first = spin_first = None
    label_candidates = []
    for index, (run, params, t, _) in enumerate(runs):
        inner = outer[index//2,index%2].subgridspec(2, 1, height_ratios=[1,4], hspace=.115)
        spin = fig.add_subplot(inner[0], sharex=spin_first, sharey=spin_first)
        ax = fig.add_subplot(inner[1], sharex=spin, sharey=ax_first)
        if index == 0:
            spin_first, ax_first = spin, ax
        positive = t > 0
        spin.plot(t[positive], run.astar[positive], color='black', lw=1.2)
        spin.axhline(run.astar[-1], color='.35', ls=':', lw=.8)
        spin.text(.98,.92,rf'$\tilde{{a}}_f={run.astar[-1]:.3f}$',transform=spin.transAxes,
                  ha='right', va='top', fontsize=10,
                  bbox={'facecolor':'white','edgecolor':'none','alpha':.85,'pad':.8})
        spin.set(ylim=(-.025,.75),yticks=[0,.35,.69])
        spin.tick_params(axis='x',labelbottom=False)
        if index % 2 == 0:
            spin.set_ylabel(r'$\tilde{a}$',fontsize=12)
            ax.set_ylabel(r'$\epsilon_{n\ell m}$',fontsize=13)
        else:
            spin.tick_params(axis='y',labelleft=False)
            ax.tick_params(axis='y',labelleft=False)
        if index < 2:
            ax.tick_params(axis='x',labelbottom=False)
        else:
            ax.set_xlabel(r'$t\;[\mathrm{yr}]$',fontsize=12)

        fa = params['fa_GeV']
        thresholds = []
        if fa is not None and np.isfinite(fa):
            ns = sorted({n for n, _, _ in run.LEVELS})
            thresholds = [bosenova_occupation(n, fa, params['alpha_0'], M_PL_GEV) for n in ns]
            # The largest n whose threshold is exceeded determines the band shade.
            upper_edges = thresholds[1:] + [OCCUPATION_LIMITS[1]]
            for n, lower, upper in zip(ns, thresholds, upper_edges):
                ax.axhspan(lower, upper, facecolor=BAND_COLORS[n], edgecolor='none', zorder=0)
            label_candidates.append((ax, thresholds[-1]))
        for k,(n,l,m) in enumerate(run.LEVELS):
            color,style = STYLES[f'{n}{l}{m}']
            ax.plot(t[positive],run.eps_all[k,positive],color=color,ls=style,lw=1.6)
        ax.text(.72,.46 if index==3 else .59,PANEL_LABELS[index],transform=ax.transAxes,ha='center',va='center',fontsize=13)
        if index == 0:
            for j,(level,(color,_)) in enumerate(STYLES.items()):
                ax.text(.67,.45-.11*j,rf'$\epsilon_{{{level}}}$',color=color,transform=ax.transAxes,
                        fontsize=14,ha='left',va='center')
        ax.set_yscale('log')
        ax.set_ylim(*OCCUPATION_LIMITS)
        ax.yaxis.set_major_locator(FixedLocator(10.**np.array([-64,-48,-32,-16,0,6])))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        for axis in (spin, ax):
            axis.set_xscale('log')
            axis.set_xlim(min(1e-9,args.target_years/10),args.target_years)
            axis.xaxis.set_major_locator(FixedLocator(10.**np.arange(-9,16,4)))
            axis.xaxis.set_major_formatter(LogFormatterMathtext())
            axis.grid(True,which='major',color='.86',ls='--',lw=.6)
            axis.set_axisbelow(True)
            axis.tick_params(labelsize=10)
        assert len(ax.lines) == len(run.LEVELS)
        assert len(ax.patches) == len(thresholds)

    # Centre the annotation within a uniform shade and keep the narrow bands clear.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    margin = renderer.points_to_pixels(1.15)
    for ax, lower in label_candidates:
        top = ax.get_ylim()[1]
        position = ax.get_yaxis_transform()
        band_bottom = position.transform((.56, lower))[1]
        band_top = position.transform((.56, top))[1]
        label = ax.text(.56, np.sqrt(lower * top), 'Bosenova threshold', transform=position,
                        color='#282828', fontsize=9, ha='center', va='center', zorder=4,
                        bbox={'facecolor': BAND_COLORS[5], 'edgecolor': 'none', 'pad': .2})
        bounds = label.get_window_extent(renderer)
        if bounds.y0 < band_bottom + margin or bounds.y1 > band_top - margin:
            label.remove()
    for ext in ('pdf','png'):
        fig.savefig(args.output_dir / f'self_interaction_comparison_compact_bosenova.{ext}')
    plt.close(fig)


if __name__ == '__main__':
    main()
