"""Apply the original ring-up, bandwidth, and one-year tests to the denser mass grid."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('detector_dir',type=Path)
    parser.add_argument('--comparison-dir',type=Path,default=HERE.parent)
    parser.add_argument('--output-dir',type=Path,default=HERE)
    a=parser.parse_args()
    sys.path[:0]=[str(a.comparison_dir.resolve()),str(a.detector_dir.resolve())]
    import GWDetectors as gw
    from detector_filter import evaluate,band,read_candidates,save_csv

    @lru_cache(maxsize=32768)
    def psd(key,frequency):
        return float(gw.detector_noise_psd(key,np.array([frequency]))[0])
    keys=gw.PLOTTED_DETECTOR_KEYS
    catalogue={k:(gw.ALL_DETECTORS[k],gw.detector_response(k),band(k,gw),psd) for k in keys}
    candidates=defaultdict(list)
    best={}
    mass_check={}
    for row in read_candidates(a.output_dir/'signal_episodes.csv'):
        assert row['coupling']=='inf'
        channel=row['channel']
        candidates[channel,row['mass_solar']].append(row)
        for key in keys:
            result=evaluate(row,key,catalogue)
            if result['status']=='eligible' and (channel not in best or result['distance_kpc']>best[channel]['distance_kpc']):
                best[channel]=result
            if result['status']=='eligible' and row['mass_solar']==1e-6:
                for subset in (['all','displayed'] if key not in {'ligo_data','mwb_efr','mwb_dmr','adv_ligo'} else ['all']):
                    mk=(subset,row['kind']);
                    if mk not in mass_check or result['distance_kpc']>mass_check[mk]['distance_kpc']:mass_check[mk]=result
    ranking=sorted(best.values(),key=lambda r:(-r['distance_kpc'],r['channel']))
    save_csv(a.output_dir/'at_1e-6Msun.csv',[dict(subset=k[0],**v) for k,v in mass_check.items()])
    save_csv(a.output_dir/'channel_ranking.csv',[dict(rank=i+1,**r) for i,r in enumerate(ranking)])
    for family in ('annihilation','transition'):
        winner=next(r['channel'] for r in ranking if r['family']==family)
        masses=sorted({m for _,m in candidates})
        output=[]
        for mass in masses:
            samples=candidates[winner,mass]
            assert len({x['alpha'] for x in samples})==10
            batches=[[evaluate(row,k,catalogue) for k in keys] for row in samples]
            possible=[(max(v['distance_kpc'] for v in batch if v['status']=='eligible'), batch)
                      for batch in batches if any(v['status']=='eligible' for v in batch)]
            if possible:
                _,batch=max(possible,key=lambda item:(item[0],-item[1][0]['alpha']))
                output.extend(dict(**r,alpha_selection='largest_distance_any_detector',all_alpha_statuses='') for r in batch)
            else:
                for i,key in enumerate(keys):
                    statuses=Counter(batch[i]['status'] for batch in batches)
                    empty=dict.fromkeys(batches[0][i])
                    empty.update(coupling='inf',family=best[winner]['family'],mass_solar=mass,channel=winner,
                                 detector=key,detector_name=catalogue[key][0].name,
                                 status=next(iter(statuses)) if len(statuses)==1 else 'no_eligible_alpha',
                                 alpha_selection='no_eligible_alpha',
                                 all_alpha_statuses='|'.join(f'{k}={v}' for k,v in sorted(statuses.items())))
                    output.append(empty)
        assert len(masses)==129 and len(output)==129*len(keys)
        live=[r for r in output if r['status']=='eligible']
        assert all(0<r['observation_s']<=365.25*86400 and r['ringup_s']<=r['observation_s'] for r in live)
        assert all(np.isclose(r['distance_kpc'],r['strain_1kpc']*np.sqrt(r['observation_s']/r['psd_hz_inv'])) for r in live)
        assert max(r['distance_kpc'] for r in live)==best[winner]['distance_kpc']
        save_csv(a.output_dir/f'reach_{family}.csv',output)
        print(family,best[winner])

if __name__=='__main__':
    main()
