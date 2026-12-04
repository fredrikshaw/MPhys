"""Plot the 644 -> 544 strain envelopes from this comparison's saved runs."""
from argparse import ArgumentParser
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data'
# The dark free-field trace stays visible behind coincident finite-coupling peaks.
SERIES = {
    'inf':  (r'$f_a=\infty$', '#293754'),
    '1e18': (r'$10^{18}$ GeV', '#167E7A'),
    '1e14': (r'$10^{14}$ GeV', '#C9693F'),
    '1e10': (r'$10^{10}$ GeV', '#96547F'),
}


def load_curve(data_dir, alpha, case):
    folder = data_dir / f'fixed_fa_{case}GeV' / 'M_1e-6Msun'
    name = f'alpha_{alpha}_fa_{case}GeV_M_1e-6Msun_n8_spin0.69_transition644to544_1kpc_end1e9yr_populations.npz'
    with np.load(folder / name, allow_pickle=False) as run:
        assert run['alpha_0'] == alpha and run['fa_GeV'] == float(case)
        assert run['distance_kpc'] == 1 and run['actual_status'] == 'complete'
        t = run['t_years']
        h = run['h_644_to_544_1kpc']
        eligible = run['both_at_least_one_axion']
    # Keep a break on both sides of each gap; discard redundant ineligible points.
    keep = eligible.copy()
    keep[1:] |= eligible[:-1]
    keep[:-1] |= eligible[1:]
    return t[keep],np.where(eligible[keep],h[keep],np.nan)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    args = parser.parse_args()
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
                         'mathtext.fontset':'stix','font.size':12,'axes.labelsize':13,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
                         'axes.linewidth':.8,'lines.solid_capstyle':'round'})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=.091, right=.983, top=.90, bottom=.25, wspace=.12)
    for ax, alpha in zip(axes, (.3, .75)):
        ax.set(xscale='log', yscale='log', xlim=(1e-7, 1e9), ylim=(1e-50, 1e-25),
               xlabel='time post merger [yr]')
        ax.set_title(rf'$\alpha_0={alpha}$', loc='left', fontsize=16, pad=8)
        for case, (label, color) in SERIES.items():
            t, h = load_curve(args.data_dir, alpha, case)
            width = 3.0 if case == 'inf' else 1.8
            ax.plot(t[1:], h[1:], color=color, linestyle='solid', lw=width, label=label)
        ax.xaxis.set_major_locator(FixedLocator(10.**np.array([-7,-4,-1,2,5,9])))
        ax.yaxis.set_major_locator(FixedLocator(10.**np.arange(-50,-24,5)))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(labelOnlyBase=False))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis='y', color='#d9dde1', lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=3.5, width=.8)
    axes[0].set_ylabel(r'$h_{644\to544}$ at 1 kpc')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=len(SERIES), loc='lower center', bbox_to_anchor=(.53,.008),
               frameon=False, fontsize=11.7, columnspacing=2, handlelength=2.35)
    for suffix in ['png','pdf']:
        fig.savefig(HERE / f'strain_644_to_544_alpha0.3_and_0.75_1kpc.{suffix}',dpi=205)
    plt.close(fig)


if __name__=='__main__':
    main()
