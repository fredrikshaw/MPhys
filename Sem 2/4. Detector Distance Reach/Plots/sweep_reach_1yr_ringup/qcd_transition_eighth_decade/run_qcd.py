"""Run the QCD-matched detector grid and save the directly resolved populations."""
import argparse,csv,hashlib,json,shutil,subprocess,sys,tempfile
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np

TAG='reach_8perdex_end1e9yr'
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('sim','inputs','solver','data'):p.add_argument(name,type=Path)
    p.add_argument('--jobs',type=int,default=5)
    p.add_argument('--seconds',type=float,default=12)
    p.add_argument('--samples',type=int,default=45000)
    p.add_argument('--order',type=int,default=5)
    p.add_argument('--rtol',type=float,default=3e-9)
    p.add_argument('--retry',action='store_true')
    p.add_argument('--retry-status',nargs='*')
    p.add_argument('--min-end',type=float,default=0.)
    p.add_argument('--max-end',type=float,default=float('inf'))
    p.add_argument('--stride',type=int,default=1)
    args=p.parse_args()
    sys.path.insert(0,str(args.sim.resolve()))
    import self_interacting_superradiance as sim
    from qcd_alpha_scan_n8 import qcd_parameters,qcd_prefix
    from run_storage import artifact
    mf=json.loads((args.inputs/'manifest.json').read_text()); levels=np.array(mf['levels'])
    assert np.array_equal(levels,sim._si_level_list(8,True)) and mf['spin']==.69
    for cfg in mf['alpha_inputs']:
        assert hashlib.sha256((args.inputs/cfg['input_file']).read_bytes()).hexdigest()==cfg['input_sha256']
    def one(k,cfg):
        mass,alpha=10.**(k/8),cfg['alpha']
        prefix=qcd_prefix(args.data,alpha,mass,tag=TAG);prefix.parent.mkdir(parents=True,exist_ok=True)
        meta=artifact(prefix,'run_settings.json');archive=artifact(prefix,'populations.npz')
        old=json.loads(meta.read_text()) if meta.exists() else None
        if old and (not args.retry or old['status'] in ('complete','bosenova_threshold')):return old['status']
        if args.retry and old:
            if args.retry_status and old['status'] not in args.retry_status: return old['status']
            if not (args.min_end <= old['actual_end_years'] < args.max_end): return old['status']
        if shutil.disk_usage(args.data).free<25*2**30:raise RuntimeError('Disk reserve reached')
        mu,physical,eff=qcd_parameters(alpha,mass)
        with tempfile.TemporaryDirectory(dir=args.data.parent) as work:
            ww=Path(work)
            cmd=[str(args.solver.resolve()),str((args.inputs/cfg['input_file']).resolve()),work,
                 repr(alpha),repr(mass),'1e9',repr(float(eff)),str(args.seconds),str(args.rtol),str(10*args.rtol),str(args.samples),str(args.order)]
            with (ww/'log').open('w') as log:
                proc=subprocess.run(cmd,stdout=log,stderr=log,timeout=args.seconds+45)
            report=json.loads((ww/'status.json').read_text())
            state=np.memmap(ww/'trajectory.bin',dtype='<f8',mode='r').reshape(-1,35)
            tau=state[:,0];logs=state[:,1:33].T;q=state[:,-2];spin=state[:,-1]
            t=tau*report['time_unit_years'];end=float(t[-1]);status=report['status'];seed=(mass*sim.M_SUN_PLANCK)**-2
            assert len(t)==report['samples'] and t[0]==0 and np.all(np.diff(t)>0) and np.all(np.isfinite(state))
            assert np.allclose(logs[:,0],np.log(seed),rtol=0,atol=1e-10)
            assert np.all((q>=.9)&(q<=1+1e-7)) and np.all((spin>=0)&(spin<=.690001))
            assert np.all(logs<=np.log((.69+seed*sum(levels[:,2]))/levels[:,2])[:,None]+1e-7)
            if status=='complete': assert np.isclose(end,1e9,rtol=2e-12,atol=0)
            if old and old['actual_end_years']>=end:return old['status']
            summary=dict(coupling_model='qcd',alpha_0=alpha,mass_solar=mass,initial_spin=.69,mu_eV=mu,
                         F_QCD_GeV=physical,fa_GeV=eff,quartic_QCD_coefficient=.346,requested_end_years=1e9,
                         actual_end_years=end,status=status,actual_status=status,epsilon_seed=seed,
                         initial_axions_per_level=1,max_n=8,levels=levels.tolist(),include_truncation_levels=True,
                         include_absorption=True,time_unit_years=report['time_unit_years'],saved_samples=len(t),
                         solver_status=report,solver_exit_code=proc.returncode,solver_order=args.order,
                         rtol=args.rtol,population_log_atol=10*args.rtol,rate_bounds='julia',self_energy_shifts=False,
                         rate_bundle_sha256=cfg['input_sha256'],SI_below_grid_initial=cfg['SI_below_grid_at_start'],
                         SI_above_grid_initial=cfg['SI_above_grid_at_start'],archive_filename=archive.name)
            temp=archive.with_suffix('.tmp')
            with temp.open('wb') as f:np.savez_compressed(f,LEVELS=levels,tau=tau,t_years=t,ln_eps_all=logs,
                     eps_all=np.exp(logs),Mtil=q,astar=spin,alpha=alpha*q,
                     **{key:summary[key] for key in ('coupling_model','alpha_0','mass_solar','initial_spin',
                     'F_QCD_GeV','fa_GeV','mu_eV','epsilon_seed','time_unit_years','actual_end_years','actual_status','requested_end_years')})
            with np.load(temp) as saved:assert np.array_equal(logs,saved['ln_eps_all'])
            temp.replace(archive)
            summary['archive_sha256']=hashlib.sha256(archive.read_bytes()).hexdigest()
            temp=meta.with_suffix('.tmp');temp.write_text(json.dumps(summary,indent=2)+'\n');temp.replace(meta)
            return status
    from collections import Counter
    tasks=[(k,cfg) for k in range(16,-113,-args.stride) for cfg in mf['alpha_inputs']]
    counts=Counter();errors=[]
    with ThreadPoolExecutor(args.jobs) as pool:
        futures={pool.submit(one,k,cfg):(k,cfg['alpha']) for k,cfg in tasks}
        for j,f in enumerate(as_completed(futures),1):
            try: counts[f.result()]+=1
            except Exception as e:errors.append((futures[f],repr(e)));print('ERROR',errors[-1],flush=True)
            if j%100==0 or j==len(tasks):print(j,dict(counts),flush=True)
    if errors: raise RuntimeError(errors)
if __name__=='__main__': main()
