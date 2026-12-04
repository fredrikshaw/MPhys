"""Plot the saved 211 and 322 annihilation strains at 1 kpc, each in its own figure."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
ALPHAS = (.05, .15)
CASES = {
    'inf':  (r'$f_a=\infty$', '#293754'),
    '1e18': (r'$10^{18}$ GeV', '#167E7A'),
    '1e14': (r'$10^{14}$ GeV', '#C9693F'),
    '1e10': (r'$10^{10}$ GeV', '#96547F'),
}
TAG = 'annihilation211_322_1kpc_end1e9yr'


def load_channel(data_dir, alpha, case, state):
    folder = data_dir / f'fixed_fa_{case}GeV' / 'M_1e-6Msun'
    name = f'alpha_{alpha}_fa_{case}GeV_M_1e-6Msun_n8_spin0.69_{TAG}_populations.npz'
    with np.load(folder/name, allow_pickle=False) as run:
        if (run['alpha_0'] != alpha or run['fa_GeV'] != float(case) or run['distance_kpc'] != 1.
                or run['mass_solar'] != 1e-6 or run['initial_spin'] != .69):
            raise ValueError(f'Parameter mismatch in {name}')
        t = run['t_years']
        h = run[f'h_{state}_1kpc']
        show = run[f'eligible_{state}'] & (t > 0)
        end = float(run['actual_end_years'])
        full = run['actual_status'].item() == 'complete'
        if not np.isclose(t[-1], end) or (full and not np.isclose(end, 1e9)):
            raise ValueError(f'Endpoint mismatch in {name}')
    return t, np.where(show,h,np.nan), end, full


def plot_samples(t, h, xlim):
    """Preserve gaps and the extrema of resolved bursts on a logarithmic plotting grid."""
    t, h = t[1:], h[1:]
    if len(t) < 200_000:
        return t, h
    # Eight bins per display pixel retain narrow peaks while limiting PDF path size.
    edges = np.geomspace(*xlim, 8193)
    bins = np.searchsorted(edges, t)
    finite = np.isfinite(h)
    breaks = np.flatnonzero((bins[1:] != bins[:-1]) | (finite[1:] != finite[:-1])) + 1
    keep = []
    for left, right in zip(np.r_[0,breaks], np.r_[breaks,len(t)]):
        if right - left <= 4:
            keep.extend(range(left,right))
        elif not finite[left]:
            keep.extend((left,right-1))
        else:
            segment = h[left:right]
            keep.extend((left, left+int(segment.argmin()), left+int(segment.argmax()), right-1))
    keep = np.unique(keep)
    return t[keep], h[keep]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=HERE.parents[1]/'data')
    args = parser.parse_args()
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
                         'mathtext.fontset':'stix','font.size':12,'axes.labelsize':13,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
                         'axes.linewidth':.8,'lines.solid_capstyle':'round'})
    for orbital, state in [('2p', '211'), ('3d', '322')]:
        fig, axes = plt.subplots(1, 2, figsize=(10.4,4.35), sharex=True, sharey=True)
        fig.subplots_adjust(left=.091,right=.983,top=.90,bottom=.25,wspace=.12)
        for ax, alpha in zip(axes,ALPHAS):
            ax.set(xscale='log', yscale='log', xlim=(1e-8,1e9), ylim=(1e-55,1e-25),
                   xlabel='time post merger [yr]')
            ax.set_title(rf'$\alpha_0={alpha}$',loc='left',fontsize=16,pad=8)
            partial = []
            for case, (label,color) in CASES.items():
                t, h, end, full = load_channel(args.data_dir,alpha,case,state)
                plotted_t, plotted_h = plot_samples(t,h,ax.get_xlim())
                ax.plot(plotted_t,plotted_h,linestyle='solid',color=color,lw=3 if case=='inf' else 1.8,
                        label=label)
                if not full:
                    power = int(np.log10(float(case)))
                    if end >= 1e6:
                        duration = f'{end/1e6:.3g} Myr'
                    elif end < 1/365.25:
                        duration = f'{end*3.156e7/3600:.1f} h'
                    else:
                        duration = f'{end:.3g} yr'
                    partial.append(rf'$f_a=10^{{{power}}}$ GeV resolved to {duration}')
                if not full and np.isfinite(h[-1]) and ax.get_ylim()[0] <= h[-1] <= ax.get_ylim()[1]:
                    # A short vertical cap marks the last directly resolved sample.
                    ax.plot(end,h[-1],marker='|',color=color,ms=8,mew=1.25)
            if partial:
                ax.text(.97,.96,'\n'.join(partial), transform=ax.transAxes, ha='right', va='top',
                        fontsize=9.5,color='#515c69')
            ax.xaxis.set_major_locator(FixedLocator(10.**np.array([-8,-5,-2,1,4,7,9])))
            ax.yaxis.set_major_locator(FixedLocator(10.**np.arange(-55,-24,5)))
            ax.yaxis.set_major_formatter(LogFormatterMathtext(labelOnlyBase=False))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.grid(axis='y',color='#d9dde1',lw=.6)
            ax.set_axisbelow(True)
            ax.tick_params(length=3.5,width=.8)
        axes[0].set_ylabel(rf'{orbital} annihilation strain $h$ at 1 kpc')
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,ncols=len(CASES),loc='lower center',bbox_to_anchor=(.53,.008),
                   frameon=False,fontsize=11.7,columnspacing=2,handlelength=2.35)
        for suffix in ('png','pdf'):
            fig.savefig(HERE/f'strain_annihilation_{orbital}_alpha0.05_and_0.15_1kpc.{suffix}',dpi=205)
        plt.close(fig)


if __name__ == '__main__':
    main()
