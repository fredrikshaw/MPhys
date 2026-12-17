"""Verify delivered trajectories, produce an index and measure the sweep files."""
import csv
import json
import hashlib
from argparse import ArgumentParser
from pathlib import Path
from collections import Counter

import numpy as np
from pbh_sr.evolution.native_grid import ALPHAS, EXPONENTS, bundle_model, paths, physics, physics_suffix

parser = ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path, help="Run root containing fixed_fa_1e18GeV")
parser.add_argument('manifest', type=Path, help="Input bundle manifest.json")
args = parser.parse_args()
root=args.root.resolve()
name='fa_1e18GeV_alpha_0.1_to_1.5_M_1e-11_to_100Msun_n8_spin0.69_end1e9yr'
out=root/'fixed_fa_1e18GeV'
inputs=json.loads(args.manifest.read_text())
model=bundle_model(inputs)
if model != 'legacy':
    name += '_tr_' + model
name += physics_suffix(**physics(inputs))
rows=[];mass_summary=[];file_bytes=0
for power in EXPONENTS:
    group=[]
    for i,alpha in enumerate(ALPHAS):
        f,p=paths(root,i,power,transition_model=model,**physics(inputs));m=json.loads(p.read_text())
        assert m.get('transition_model','legacy')==model and physics(m)==physics(inputs)
        if 'input_sha256' in m:
            assert m['input_sha256']==inputs['alpha_inputs'][i]['input_sha256']
        assert hashlib.sha256(f.read_bytes()).hexdigest()==m['archive_sha256']
        with np.load(f,allow_pickle=False) as a:
            tau=a['tau'];y=a['ln_eps_all'];q=a['Mtil'];spin=a['astar'];labels=a['LEVELS']
            assert len(tau)==m['saved_samples'] and len(tau)>1 and y.shape==(32,len(tau)) and labels.shape==(32,3)
            assert np.isfinite(y).all() and np.isfinite(q).all() and np.isfinite(spin).all() and tau[0]==0 and np.all(np.diff(tau)>0)
            assert np.allclose(y[:,0],np.log(m['epsilon_seed']),atol=1e-10,rtol=0)
            assert float(a['alpha_0'])==alpha and float(a['mass_solar'])==10.**power
            assert abs(float(a['t_years'][-1])-m['actual_end_years'])<=1e-7*max(1.,m['actual_end_years'])
            if m['status']=='complete':assert np.isclose(a['t_years'][-1],1e9,rtol=2e-12)
        row=dict(mass_solar=10.**power,alpha_0=alpha,fa_GeV=m['fa_GeV'],mu_eV=m['mu_eV'],initial_spin=m['initial_spin'],status=m['status'],
                 target_years=m['requested_end_years'],actual_end_years=m['actual_end_years'],samples=m['saved_samples'],
                 final_spin=m['final_spin'],final_mass_ratio=m['final_mass_ratio'],SI_below_grid_initial=inputs['alpha_inputs'][i]['SI_below_grid_at_start'],
                 SI_above_grid_initial=inputs['alpha_inputs'][i]['SI_above_grid_at_start'],archive=str(f.relative_to(root)),archive_bytes=f.stat().st_size,
                 settings=str(p.relative_to(root)),settings_bytes=p.stat().st_size,sha256=m['archive_sha256'])
        rows.append(row);group.append(row)
    mass_summary.append(dict(mass_solar=10.**power,archives=len(group),samples=sum(x['samples'] for x in group),bytes=sum(x['archive_bytes'] for x in group),status=dict(Counter(x['status'] for x in group))))
index=out/(name+'_manifest.csv')
with index.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=dict(run_count=len(rows),mass_count=len(EXPONENTS),alpha_count=len(ALPHAS),status=dict(Counter(x['status'] for x in rows)),total_samples=sum(x['samples'] for x in rows),population_archives_bytes=sum(x['archive_bytes'] for x in rows),run_settings_bytes=sum(x['settings_bytes'] for x in rows),index_bytes=index.stat().st_size,per_mass=mass_summary)
(out/(name+'_summary.json')).write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
