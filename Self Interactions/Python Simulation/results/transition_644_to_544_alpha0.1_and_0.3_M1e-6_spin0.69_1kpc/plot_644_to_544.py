"""Plot the 644 -> 544 strain envelopes from this comparison's saved runs."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data'
CASES = ['inf', '1e30', '1e18', '1e14', '1e10']
COLORS = {'inf':'#515761', '1e30':'#515761', '1e18':'#215fa2', '1e14':'#c56220', '1e10':'#087c6b'}
STYLES = {'inf':'-', '1e30':'-', '1e18':'-', '1e14':(0,(4.3,1.6)), '1e10':(0,(1.1,1.5))}
YEAR_MINUTES = 3.156e7/60


def load_curve(alpha, case):
    folder = DATA / f'fixed_fa_{case}GeV' / 'M_1e-6Msun'
    name = f'alpha_{alpha}_fa_{case}GeV_M_1e-6Msun_n8_spin0.69_transition644to544_1kpc_end1e9yr_populations.npz'
    with np.load(folder / name, allow_pickle=False) as run:
        assert run['alpha_0'] == alpha and run['fa_GeV'] == float(case)
        assert run['distance_kpc'] == 1 and run['actual_status'] == 'complete'
        t = run['t_years']
        h = run['h_644_to_544_1kpc']
        eligible = run['both_at_least_one_axion']
    peak = np.argmax(np.where(eligible,h,-np.inf))
    peak_time, peak_strain = t[peak],h[peak]
    # Keep a break on both sides of each gap; discard redundant ineligible points.
    keep = eligible.copy()
    keep[1:] |= eligible[:-1]
    keep[:-1] |= eligible[1:]
    return t[keep],np.where(eligible[keep],h[keep],np.nan),peak_time,peak_strain


def main():
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
                         'mathtext.fontset':'stix','font.size':12,'axes.labelsize':13,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
                         'axes.linewidth':.8,'lines.solid_capstyle':'round'})
    fig,axes = plt.subplots(2,2,figsize=(10.4,7.25),sharey='row',gridspec_kw={'height_ratios':[1.4,1]})
    fig.subplots_adjust(left=.091,right=.983,top=.94,bottom=.145,wspace=.13,hspace=.44)
    for col, alpha in enumerate([.1,.3]):
        overview, close = axes[:,col]
        for case in CASES:
            t,h,t_peak,h_peak = load_curve(alpha,case)
            style = dict(color=COLORS[case],ls=STYLES[case],lw=1.8,dash_capstyle='round')
            overview.plot(t[1:],h[1:],**style)
            if h_peak>10*h[0]:
                overview.plot(t_peak,h_peak,'o',ms=4.5,mec='white',mew=.6,color=COLORS[case],zorder=7)
            if case == '1e18':
                scale = 1 if col==0 else YEAR_MINUTES
                close.plot(t*scale,h,**style)
                close.plot(t_peak*scale,h_peak,'o',ms=5,mec='white',mew=.6,color=COLORS[case],zorder=7)
        overview.set_title(rf'$\alpha_0={alpha}$',loc='left',fontsize=16,pad=8)
        overview.set(xscale='log',xlim=(1e-7,1e9),ylim=(9e-93,3e-27),
                     xlabel='Time since simulation start (yr)')
        overview.xaxis.set_major_locator(FixedLocator(10.**np.array([-7,-4,-1,2,5,9])))
        close.set_ylim(6e-33,1e-27)
        close.set_title(r'$f_a=10^{18}$ GeV burst',loc='left',fontsize=12,pad=6)
        if col==0:
            close.set(xlim=(17.7,20.4),xlabel='Time since simulation start (yr)')
            close.set_xticks([18,18.5,19,19.5,20])
        else:
            close.set(xlim=(58,73),xlabel='Time since simulation start (min)')
            close.set_xticks([58,61,64,67,70,73])
        for ax in (overview,close):
            ax.set_yscale('log')
            ax.yaxis.set_major_formatter(LogFormatterMathtext(labelOnlyBase=False))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.grid(axis='y', color='#d9dde1',lw=.6)
            ax.set_axisbelow(True)
            ax.tick_params(length=3.5,width=.8)
        overview.yaxis.set_major_locator(FixedLocator(10.**np.array([-90,-80,-70,-60,-50,-40,-30])))
        close.yaxis.set_major_locator(FixedLocator(10.**np.array([-32,-31,-30,-29,-28,-27])))
    axes[0,0].text(.025,.96,r'$M_0=10^{-6}\,M_\odot,\quad\tilde a_0=0.69$', transform=axes[0,0].transAxes, va='top', color='#41464a',fontsize=10.5)
    for ax in axes[:,0]:
        ax.set_ylabel(r'$h_{644\to544}$ at 1 kpc')
    legend_names=[('inf',r'$f_a=\infty,\ 10^{30}$ GeV (overlap)'),('1e18',r'$10^{18}$ GeV'),
                  ('1e14',r'$10^{14}$ GeV'),('1e10',r'$10^{10}$ GeV')]
    handles=[Line2D([],[],lw=2.1,color=COLORS[c],ls=STYLES[c],dash_capstyle='round',label=text)
             for c,text in legend_names]
    fig.legend(handles=handles,ncols=4,loc='lower center',bbox_to_anchor=(.53,.008),
               frameon=False,fontsize=11.7,columnspacing=2,handlelength=2.35)
    for suffix in ['png','pdf']:
        fig.savefig(HERE / f'strain_644_to_544_alpha0.1_and_0.3_1kpc.{suffix}',dpi=205)
    plt.close(fig)


if __name__=='__main__':
    main()
