"""Recompute the fixed-alpha detector reaches from the individual saved transition episodes."""
import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep',type=Path,default=HERE.parent)
    sweep = parser.parse_args().sweep.resolve()
    comparison, detectors = sweep.parent,sweep.parent.parents[1]
    sys.path[:0] = list(map(str,[sweep,comparison,detectors]))
    from detector_filter import evaluate, band, read_candidates, save_csv
    from merger_reference import read_merger_reference
    from plot_detector_reaches import styles
    from plot_dense_reach import draw_transition_panel
    from plot_merger_and_transition_reach import draw_merger_panel, MERGER_MASS_RANGE
    import GWDetectors as gw

    @lru_cache(maxsize=32768)
    def psd(key,frequency):
        return float(gw.detector_noise_psd(key,np.array([frequency]))[0])
    keys = gw.PLOTTED_DETECTOR_KEYS
    catalogue = {k:(gw.ALL_DETECTORS[k],gw.detector_response(k),band(k,gw),psd) for k in keys}
    visible = {k:v for k,v in styles.items() if k not in {'ligo_data','mwb_efr','mwb_dmr','adv_ligo'}}
    episodes = defaultdict(list)
    for r in read_candidates(HERE/'transition_episodes.csv'):
        if r['coupling']=='inf' and r['channel']=='644->544':
            episodes[r['alpha'],r['mass_solar']].append(r)
    alphas = sorted({a for a,m in episodes})
    masses = sorted({m for a,m in episodes})
    assert len(alphas)==2 and len(masses)==129
    sys.path.insert(0,str(detectors.parent/'6. PBH spin and mass distribution'))
    from GalacticMergerRate import rate_density_to_distance_kpc
    from MergerRate import nu_threshold_from_spin_threshold, rate_grid
    cut = nu_threshold_from_spin_threshold(a_star_threshold=.6,model='matched')
    reference = read_merger_reference(comparison/'merger_reference.csv')
    radii = []
    for fraction in (1.,.001):
        anchor = {float(r['post_merger_mass_solar']):float(r['paper_normalized_radius_kpc'])
                  for r in reference if float(r['f_pbh'])==fraction}
        join = min(anchor)
        grid = sorted(set(anchor) | set(np.geomspace(MERGER_MASS_RANGE[0],join,18)[:-1]) | {1e-6})
        for mass in grid:
            mc = .5*mass
            component = np.geomspace(mc*np.exp(-2.5),mc*np.exp(2.5),90)
            m1,m2,rate = rate_grid(component,component,m_c=mc,sigma=.5,fpbh=fraction,
                                   t_over_t0=1.,nu_threshold=cut)
            # Convert p(m) per dm to the two factors of psi(m)=m*p(m) in Huetsi Eq. (2.1).
            density = 1e-18*np.trapezoid(np.trapezoid(rate*m1*m2,x=component,axis=1),x=component)
            uniform_radius = (3/(4*np.pi*density))**(1/3)
            radius = rate_density_to_distance_kpc(density)
            assert np.isfinite(radius) and radius>0
            if mass in anchor:
                np.testing.assert_allclose(radius,anchor[mass],rtol=1e-10,atol=0)
            radii.append(dict(post_merger_mass_solar=mass,f_pbh=fraction,
                              rate_kpc3_yr=density,uniform_radius_kpc=uniform_radius,
                              paper_normalized_radius_kpc=radius))
    save_csv(HERE/'merger_radii_corrected.csv',radii)
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','text.usetex':False,
                         'axes.labelsize':12,'xtick.labelsize':9,'ytick.labelsize':9,'savefig.dpi':210})
    for target in (.1,.5):
        alpha=min(alphas,key=lambda a:abs(a-target))
        rows=[]
        for mass in masses:
            batches=[[evaluate(r,k,catalogue) for k in keys] for r in episodes[alpha,mass]]
            # Use the same episode for all detectors at each mass, as in the sweep.
            selected=max(batches,key=lambda b:max((r['distance_kpc'] for r in b if r['status']=='eligible'),default=0.))
            rows.extend(selected)
        assert len(rows)==129*len(keys) and all(r['alpha']==alpha for r in rows)
        tag=f'{alpha:.3f}'.rstrip('0').rstrip('.')
        save_csv(HERE/f'reach_alpha{tag}.csv',rows)
        fig,(left,right)=plt.subplots(1,2,figsize=(13,5.95),sharex=True,sharey=True)
        fig.subplots_adjust(left=.066,right=.982,top=.932,bottom=.272,wspace=.12)
        draw_transition_panel(left,rows,radii,visible,mass_limits=MERGER_MASS_RANGE,radius_column="paper_normalized_radius_kpc")
        left.set_title(rf'$644\to544$ transition    ·    $f_a=\infty$    ·    $\alpha_0={tag}$',
                       loc='left',fontsize=13,pad=7)
        left.set_xlabel(r'Remnant PBH mass $M_{\rm PBH}\ [M_\odot]$')
        draw_merger_panel(right,gw,styles,detectors)
        right.set_ylabel('')
        if not any(r['status']=='eligible' and r['detector'] in visible
                   and left.get_xlim()[0]<=r['mass_solar']<=left.get_xlim()[1]
                   and left.get_ylim()[0]<=r['distance_kpc']<=left.get_ylim()[1] for r in rows):
            left.text(.50,.27,'All detector reaches are below the plotted range',
                      transform=left.transAxes,ha='center',fontsize=10,color='.3')
        handles,labels=left.get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.52,.009),ncol=4,frameon=False,
                   fontsize=9,handlelength=2.45,columnspacing=2.)
        for ext in ('png','pdf'):
            fig.savefig(HERE/f'reach_alpha{tag}.{ext}')
        plt.close(fig)
        live=[r for r in rows if r['detector'] in visible and r['status']=='eligible' and r['mass_solar']<=1.]
        if not live:
            print(alpha,'no eligible reach'); continue
        best=max(live,key=lambda r:r['distance_kpc'])
        print(alpha,best['mass_solar'],best['distance_kpc'],best['detector_name'])
if __name__=='__main__':
    main()
