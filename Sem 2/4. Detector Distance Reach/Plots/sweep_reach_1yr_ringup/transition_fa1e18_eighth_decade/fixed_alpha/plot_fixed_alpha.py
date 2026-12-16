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
    from plot_detector_reaches import styles
    from plot_dense_reach import draw_transition_panel, read_csv
    from plot_merger_and_transition_reach import draw_merger_panel, MERGER_MASS_RANGE
    import GWDetectors as gw

    @lru_cache(maxsize=32768)
    def psd(key,frequency):
        return float(gw.detector_noise_psd(key,np.array([frequency]))[0])
    keys = gw.PLOTTED_DETECTOR_KEYS
    catalogue = {k:(gw.ALL_DETECTORS[k],gw.detector_response(k),band(k,gw),psd) for k in keys}
    visible = {k:v for k,v in styles.items() if k not in {'ligo_data','mwb_efr','mwb_dmr','adv_ligo'}}
    episodes = defaultdict(list)
    for r in read_candidates(sweep/'transition_episodes.csv'):
        if r['coupling']=='1e18' and r['channel']=='866->766':
            episodes[r['alpha'],r['mass_solar']].append(r)
    alphas = sorted({a for a,m in episodes})
    masses = sorted({m for a,m in episodes})
    assert len(alphas)==10 and len(masses)==129
    radii = read_csv(sweep/'fixed_alpha_free'/'merger_radii_corrected.csv')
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
        draw_transition_panel(left,rows,radii,visible,mass_limits=MERGER_MASS_RANGE,radius_column='paper_normalized_radius_kpc')
        left.set_title(rf'$866\to766$ transition    ·    $f_a=10^{{18}}\,\mathrm{{GeV}}$    ·    $\alpha_0={tag}$',
                       loc='left',fontsize=13,pad=7)
        left.set_xlabel(r'Remnant PBH mass $M_{\rm PBH}\ [M_\odot]$')
        draw_merger_panel(right,gw,styles,detectors)
        right.set_ylabel('')
        handles,labels=left.get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.52,.009),ncol=4,frameon=False,
                   fontsize=9,handlelength=2.45,columnspacing=2.)
        for ext in ('png','pdf'):
            fig.savefig(HERE/f'reach_alpha{tag}.{ext}')
        plt.close(fig)
        live=[r for r in rows if r['detector'] in visible and r['status']=='eligible' and r['mass_solar']<=1.]
        best=max(live,key=lambda r:r['distance_kpc'])
        print(alpha,best['mass_solar'],best['distance_kpc'],best['detector_name'])
if __name__=='__main__':
    main()
