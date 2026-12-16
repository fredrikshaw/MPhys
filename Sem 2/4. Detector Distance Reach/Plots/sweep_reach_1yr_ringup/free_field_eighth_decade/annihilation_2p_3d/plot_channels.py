"""Render just the superradiance reach using the corrected event-rate boundaries."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--comparison-dir',type=Path,default=HERE.parents[1])
    p.add_argument('--data-dir',type=Path,default=HERE)
    args=p.parse_args()
    cmp=args.comparison_dir.resolve()
    sys.path.insert(0,str(cmp))
    from merger_reference import read_merger_reference
    from plot_detector_reaches import styles
    import csv
    def read(path):
        with path.open(newline='') as f:return list(csv.DictReader(f))
    for chosen in ('2p','3d'):
        rows=read(args.data_dir/f'reach_{chosen}.csv')
        family,={r['family'] for r in rows};channel,={r['channel'] for r in rows}
        radii=read_merger_reference(cmp/'transition_fa1e18_eighth_decade/fixed_alpha_free/merger_radii_corrected.csv')
        plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','text.usetex':False,
                             'axes.labelsize':12,'xtick.labelsize':9,'ytick.labelsize':9,'savefig.dpi':210})
        fig,ax=plt.subplots(figsize=(8.3,6.35));fig.subplots_adjust(left=.12,right=.975,top=.82,bottom=.235)
        ax.set(xscale='log',yscale='log',xlim=(1e-14,1e2),ylim=(1e-14,1e6),
               xlabel=r'Remnant PBH mass $M_{\rm PBH}\ [M_\odot]$',ylabel=r'$d_{\rm max}\ [\mathrm{kpc}]$')
        signal=channel.replace('->',r'\to ') if family=='transition' else channel+'+'+channel
        fig.text(.12,.972,rf'{chosen}   ·   ${signal}$ {family}    ·    $f_a=\infty$',ha='left',va='top',fontsize=13)
        for k,(label,col,_,style) in styles.items():
            if k in {'ligo_data','mwb_efr','mwb_dmr','adv_ligo'}:continue
            s=sorted((r for r in rows if r['detector']==k),key=lambda r:float(r['mass_solar']))
            ax.plot([float(r['mass_solar']) for r in s],[float(r['distance_kpc']) if r['status']=='eligible' else np.nan for r in s],color=col,ls=style,lw=1.5,label=label)
        for frac,style in [(1.,'-'),(.001,'--')]:
            s=sorted((r for r in radii if float(r['f_pbh'])==frac),key=lambda r:float(r['post_merger_mass_solar']))
            x=[float(r['post_merger_mass_solar']) for r in s];y=[float(r['paper_normalized_radius_kpc']) for r in s]
            if frac==1.:ax.fill_between(x,y,1e6,color='#dedede',lw=0,zorder=0)
            ax.plot(x,y,color='black',ls=style,lw=1.7,label=rf'$R_{{1\,\mathrm{{yr}}}},\ f_{{\rm PBH}}={frac:g}$')
        ax.text(.045,.956,'> 1 event per year',transform=ax.transAxes,fontsize=11,va='center')
        ax.set_xticks(10.**np.arange(-14,3,2));ax.set_yticks(10.**np.arange(-14,7,2))
        peak = max((r for r in rows if r['status']=='eligible'), key=lambda r:float(r['distance_kpc']))
        alpha_ref = float(peak['alpha'])
        # Archived runs use mu[eV] = 1.3357357305417234e-10 * alpha0 / (M0/Msun).
        product = 1.3357357305417234e-10 * alpha_ref
        low_mass, high_mass = ax.get_xlim()
        # The secondary ticks sit at PBH masses corresponding to exact powers of ten in eV.
        exponents = np.arange(-18, 12, 2)
        positions = product / (10.**exponents)
        inside = (positions >= low_mass) & (positions <= high_mass)
        secondary = ax.secondary_xaxis('top')
        secondary.set_xticks(positions[inside], labels=[rf'$10^{{{e}}}$' for e in exponents[inside]])
        secondary.minorticks_off()
        secondary.set_xlabel(rf'Axion mass $\mu_a$ [eV] at reference $\alpha_0={alpha_ref:.4f}$',fontsize=11,labelpad=5)
        ax.grid(True,which='major',color='.86',lw=.6,ls='--');ax.set_axisbelow(True)
        fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.53,.012),ncol=4,frameon=False,fontsize=8.5,columnspacing=1.1)
        for ext in ('pdf','png'):fig.savefig(HERE/f'free_field_{chosen}_reach.{ext}')
        plt.close(fig)
if __name__=='__main__': main()
