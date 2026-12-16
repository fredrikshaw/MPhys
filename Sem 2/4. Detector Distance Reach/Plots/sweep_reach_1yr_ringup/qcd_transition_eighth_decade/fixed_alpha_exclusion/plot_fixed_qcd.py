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
    p.add_argument('--data-dir',type=Path,default=HERE.parent)
    d=p.parse_args().data_dir.resolve()
    sys.path[:0]=[str(d.parent),str(d.parent.parents[1])]
    from detector_filter import evaluate, band, read_candidates, save_csv
    from merger_reference import read_merger_reference
    from plot_detector_reaches import styles
    import GWDetectors as gw
    from functools import lru_cache
    @lru_cache(maxsize=16000)
    def psd(key,f):
        return float(gw.detector_noise_psd(key,np.array([f]))[0])
    catalogue={k:(gw.ALL_DETECTORS[k],gw.detector_response(k),band(k,gw),psd)
               for k in gw.PLOTTED_DETECTOR_KEYS}
    runs=read(d/'run_index.csv')
    episodes=list(read_candidates(d/'resolved_transition_episodes.csv'))
    refs=read_merger_reference(d.parent/'transition_fa1e18_eighth_decade/fixed_alpha_free/merger_radii_corrected.csv')
    alpha_grid=sorted({float(r['alpha']) for r in runs})
    for target in (.1,.5):
        alpha=min(alpha_grid,key=lambda a: abs(a-target))
        subset=[r for r in runs if float(r['alpha'])==alpha]
        masses=np.array(sorted(float(r['mass_solar']) for r in subset))
        product=np.array([float(r['mu_eV'])*float(r['mass_solar']) for r in subset])
        np.testing.assert_allclose(product,product[0],rtol=1e-12,atol=0)
        bounds=product[0]/np.array(MASS_BAND_EV[::-1])
        rows=[]
        for m in masses:
            opts=[r for r in episodes if r['alpha']==alpha and r['mass_solar']==m]
            batches=[[evaluate(r,k,catalogue) for k in catalogue] for r in opts]
            selected=max(batches,key=lambda b:max((v['distance_kpc'] for v in b if v['status']=='eligible'),default=0.))
            rows.extend(selected)
        tag=f'{alpha:.4f}'.rstrip('0').rstrip('.')
        assert len(masses)==129 and all(r['alpha']==alpha for r in rows)
        save_csv(HERE/f'reach_alpha{tag}.csv',rows)
        render(alpha,tag,masses,bounds,rows,refs,styles)
        print(alpha,bounds)

def render(alpha,tag,masses,bounds,rows,refs,styles):
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','pdf.fonttype':42,'font.size':11})
    fig,ax=plt.subplots(figsize=(6.9,6.65))
    fig.subplots_adjust(left=.14,right=.975,bottom=.105,top=.93,hspace=.10)
    ax.set(xscale='log',yscale='log',ylim=(1e-14,1e6),xlim=(masses[0],masses[-1]),
           ylabel=r'$d_{\rm max}\ [\mathrm{kpc}]$')
    ax.set_title(rf'$866\to766$ transition    ·    QCD axion    ·    $\alpha_0={tag}$',loc='left')
    for f,ls in ((1.,'-'),(.001,'--')):
        sub=sorted((r for r in refs if float(r['f_pbh'])==f),key=lambda r:float(r['post_merger_mass_solar']))
        x=[float(r['post_merger_mass_solar']) for r in sub];y=[float(r['paper_normalized_radius_kpc']) for r in sub]
        if f==1:ax.fill_between(x,y,1e6,facecolor='#dedede',edgecolor='none',zorder=0)
        ax.plot(x,y,color='black',ls=ls,lw=1.5)
    ax.text(.035,.955,'> 1 event per year',transform=ax.transAxes,va='center',fontsize=10)
    ax.axvspan(*bounds,color='#d44a4a',alpha=.32,lw=0,zorder=1)
    ax.text(np.sqrt(np.prod(bounds)),.25,'BHSR exclusion',transform=ax.get_xaxis_transform(),
            rotation=90,ha='center',va='center',color='#833030',fontsize=9)
    for k,(_,color,_,style) in styles.items():
        if k in {'ligo_data','mwb_efr','mwb_dmr','adv_ligo'}:continue
        sub=sorted((r for r in rows if r['detector']==k),key=lambda r:float(r['mass_solar']))
        ax.plot(masses,[float(r['distance_kpc']) if r['status']=='eligible' else np.nan for r in sub],
                color=color,ls=style,lw=1.45)
    ax.set_yticks(10.**np.arange(-14,7,2));ax.grid(True,color='.87',ls='--',lw=.55);ax.set_axisbelow(True)
    ax.text(.035,.045,'Reach from directly resolved intervals',transform=ax.transAxes,fontsize=9,color='.32')
    ax.set_xlabel(r'Remnant PBH mass $M_{\rm PBH}\ [M_\odot]$')
    ax.set_xticks(10.**np.arange(-14,3,2))
    for ext in ('png','pdf'):
        fig.savefig(HERE/f'QCD_fixed_alpha{tag}_exclusion.{ext}',dpi=215)
    plt.close(fig)

if __name__=='__main__': main()
