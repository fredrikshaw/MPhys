"""QCD reach with the QCD-line stellar-spin benchmark from Arvanitaki et al. (1411.2263)."""
import argparse
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
MASS_BAND_EV=(6e-13,2e-11)

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=HERE)
    d=p.parse_args().data_dir.resolve()
    sys.path.insert(0,str(d.parent))
    from merger_reference import read_merger_reference
    from plot_detector_reaches import styles
    runs=read(d/'run_index.csv')
    rows=read(d/'reach_qcd.csv')
    refs=read_merger_reference(d.parent/'transition_fa1e18_eighth_decade/fixed_alpha_free/merger_radii_corrected.csv')
    mus={(float(r['mass_solar']),float(r['alpha'])):float(r['mu_eV']) for r in runs}
    masses=np.array(sorted({m for m,a in mus}))
    alphas=np.array(sorted({a for m,a in mus}))
    assert len(mus)==len(masses)*len(alphas)==1290
    # Classify the particle model by its actual mu, whatever the simulated PBH mass.
    low,high=MASS_BAND_EV
    excluded=np.array([[low<mus[m,a]<high for m in masses] for a in alphas])
    selected=np.full(len(masses),np.nan)
    for j,mass in enumerate(masses):
        values={float(r['alpha']) for r in rows if float(r['mass_solar'])==mass and r['alpha']}
        if values: selected[j],=values
    flagged=[j for j,(m,a) in enumerate(zip(masses,selected)) if np.isfinite(a) and low<mus[m,a]<high]
    logm=np.log10(masses); xedges=10.**np.r_[logm[0]-(logm[1]-logm[0])/2,
                         (logm[:-1]+logm[1:])/2,logm[-1]+(logm[-1]-logm[-2])/2]
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','pdf.fonttype':42,'font.size':11})
    fig,(ax,strip)=plt.subplots(2,1,figsize=(7.1,7.2),height_ratios=[5.4,1],sharex=True)
    fig.subplots_adjust(left=.14,right=.975,bottom=.105,top=.93,hspace=.10)
    ax.set(xscale='log',yscale='log',ylim=(1e-14,1e6),xlim=(masses[0],masses[-1]),
           ylabel=r'$d_{\rm max}\ [\mathrm{kpc}]$')
    ax.set_title(r'$866\to766$ transition    ·    QCD axion',loc='left')
    for f,ls in ((1.,'-'),(.001,'--')):
        sub=sorted((r for r in refs if float(r['f_pbh'])==f),key=lambda r:float(r['post_merger_mass_solar']))
        x=[float(r['post_merger_mass_solar']) for r in sub];y=[float(r['paper_normalized_radius_kpc']) for r in sub]
        if f==1:ax.fill_between(x,y,1e6,facecolor='#dedede',edgecolor='none',zorder=0)
        ax.plot(x,y,color='black',ls=ls,lw=1.5)
    ax.text(.035,.955,'> 1 event per year',transform=ax.transAxes,va='center',fontsize=10)
    for j in flagged:
        ax.axvspan(xedges[j],xedges[j+1],facecolor='#d44a4a',alpha=.40,edgecolor='none',zorder=1)
    for k,(_,color,_,style) in styles.items():
        if k in {'ligo_data','mwb_efr','mwb_dmr','adv_ligo'}:continue
        sub=sorted((r for r in rows if r['detector']==k),key=lambda r:float(r['mass_solar']))
        ax.plot(masses,[float(r['distance_kpc']) if r['status']=='eligible' else np.nan for r in sub],
                color=color,ls=style,lw=1.45)
    ax.set_yticks(10.**np.arange(-14,7,2));ax.grid(True,color='.87',ls='--',lw=.55);ax.set_axisbelow(True)
    ax.text(.035,.045,'Reach from directly resolved intervals',transform=ax.transAxes,fontsize=9,color='.32')
    # Show all tested (mass, alpha) cells so mixed exclusions stay distinguishable.
    aedges=np.r_[alphas[0]-(alphas[1]-alphas[0])/2,(alphas[:-1]+alphas[1:])/2,alphas[-1]+(alphas[-1]-alphas[-2])/2]
    from matplotlib.colors import ListedColormap
    strip.pcolormesh(xedges,aedges,excluded.astype(int),cmap=ListedColormap(['white','#e99a9a']),vmin=0,vmax=1,shading='flat')
    strip.step(masses,selected,where='mid',c='#454545',lw=1)
    strip.set(ylim=(aedges[0],aedges[-1]),ylabel=r'$\alpha_0$',xlabel=r'Remnant PBH mass $M_{\rm PBH}\ [M_\odot]$')
    strip.set_yticks([.1,.75,1.5]);strip.set_xticks(10.**np.arange(-14,3,2))
    strip.text(.025,.80,'Red: BHSR exclusion',color='#9f3333',transform=strip.transAxes,fontsize=9)
    strip.text(.025,.54,'Line: selected $\u005calpha_0$',color='#454545',transform=strip.transAxes,fontsize=9)
    for ext in ('png','pdf'):fig.savefig(HERE/f'reach_QCD_bhsr_exclusions.{ext}',dpi=215)
    plt.close(fig)
    print('Excluded grid points',excluded.sum(),'excluded selected masses',masses[flagged])
if __name__=='__main__': main()
