"""Continue an accepted population trajectory using a local-time BDF solver.

The prefix is preserved via copies of the accepted-state chunks. The original
simulation supplies its actual RHS and Jacobian for the resumed integration.
"""
import argparse, json, shutil, time
from pathlib import Path
import numpy as np
from pbh_sr.evolution import self_interacting_superradiance as sim
from pbh_sr.evolution.comparison_gw_quadrature import use_compressed_gw_quadrature
from pbh_sr.evolution.qcd_bounded_numerics import comparison_integrator
from pbh_sr.rates import ParamCalculator as pc
from pbh_sr.evolution.qcd_alpha_scan_n8 import (
    accepted_files, qcd_prefix, reserve_trajectory, trajectory_file, validate_qcd_metadata, write_json,
)
from pbh_sr.storage.run_storage import DATA_ROOT, artifact

def run(source, target=DATA_ROOT, *, tag="bounded"):
    source = Path(source)
    if source.name == "input.json":
        source = source.parent
    elif source.name.endswith("_input.json"):
        source = source.with_name(source.name[:-len("_input.json")])
    meta = json.loads(trajectory_file(source, "input.json").read_text())
    if not meta.get("bose_enhancement", False) or meta.get("spectrum_order", 2) != 4:
        raise ValueError("Start a fresh run or resume with the original physics revision.")
    validate_qcd_metadata(meta)
    levels=list(map(tuple,meta['levels'])); floor=np.log(sim.EPS_FLOOR)
    chunks = accepted_files(source)
    if not chunks:
        raise ValueError(f"No accepted trajectory chunks for {source}")
    with np.load(chunks[-1], allow_pickle=False) as a:
        start=float(a['tau'][-1]);initial=np.r_[a['ln_eps_all'][:,-1],a['Mtil'][-1],a['astar'][-1]]
    end=meta['requested_end_years']/meta['time_unit_years']
    if start >= end or trajectory_file(source, "terminal_state.npz").exists():
        raise ValueError(f"The trajectory at {source} has already ended")
    # Continue the exact 211 loss law of the input, including older flat runs.
    curvature_211 = meta.get("curvature_211", False)
    prefix = qcd_prefix(target, meta["alpha_0"], meta["mass_solar"], meta["initial_spin"], tag,
                        curvature_211=curvature_211)
    meta.update(coupling_model="qcd",curvature_211=curvature_211, continuation_start_tau=start,continuation_source=str(source),coordinate_scaling='diagonal bounded to 1e-2..1e2 for all log occupations; late BDF',floor_regularization=True)
    reserve_trajectory(prefix, meta)
    for i, path in enumerate(chunks):
        dest = artifact(prefix, f"accepted_{i:06d}.npz")
        temporary = dest.with_suffix(".writing")
        shutil.copy2(path, temporary)
        temporary.replace(dest)
    raw=sim.solve_ivp; ts=[];ys=[]; chunk=len(chunks); last=start; last_flush=time.monotonic()
    def flush():
        nonlocal chunk,last_flush
        if not ts:return
        y=np.array(ys).T;p=artifact(prefix, f'accepted_{chunk:06d}.npz');tmp=p.with_suffix('.writing')
        with tmp.open('wb') as f:np.savez_compressed(f,tau=ts,ln_eps_all=np.maximum(y[:-2],floor),Mtil=y[-2],astar=y[-1],LEVELS=levels)
        tmp.replace(p);ts.clear();ys.clear();chunk+=1;last_flush=time.monotonic()
    def observe(t,y):
        nonlocal last
        if t>last:
            last=t;ts.append(t);ys.append(y.copy())
            if len(ts)>=128 or time.monotonic()-last_flush>3:flush()
        return 1.
    class Done(Exception):pass
    def capture(fun,interval,y0,**options):
        base_jac=options['jac']
        def rawstate(y):
            z=y.copy();z[:-2]=np.maximum(z[:-2],np.nextafter(floor,np.inf));return z
        def phys(t,y):
            f=fun(t,rawstate(y));x=y[:-2]-floor;near=(x<1)&(f[:-2]<0);f[:-2][near]*=x[near]
            return f
        def jac(t,y):
            z=rawstate(y);J=base_jac(t,z);f=fun(t,z);x=y[:-2]-floor;J[:,np.flatnonzero(x<=0)]=0
            k=np.flatnonzero((x<1)&(f[:-2]<0));J[k]*=x[k,None];J[k,k]+=f[k]
            return J
        events=[*options['events'],observe];sim.solve_ivp=raw
        with comparison_integrator(sim,late_tau=start,late_rtol=1e-7,late_atol=1e-10,levels=levels,initial_spin=meta['initial_spin'],alpha_0=meta['alpha_0'],epsilon_seed=meta['epsilon_seed'],max_log_change_dex=16):
            sol=sim.solve_ivp(phys,(start,end),initial,method='BDF',jac=jac,events=events,dense_output=False,rtol=1e-9,atol=1e-12)
        flush()
        if sol.status==1:
            meta['physical_stop_tau']=float(sol.t[-1])
            # Exact root for a terminal event can precede an observer callback.
            np.savez(artifact(prefix, 'terminal_state.npz'),tau=sol.t[-1:],ln_eps_all=sol.y[:-2,-1:],Mtil=sol.y[-2,-1:],astar=sol.y[-1,-1:],LEVELS=levels)
        status='physical_stop' if sol.status==1 else 'complete' if sol.success and np.isclose(sol.t[-1],end) else 'solver_partial'
        meta.update(actual_status=status,termination_reason=str(sol.message),actual_end_years=sol.t[-1]*meta['time_unit_years'])
        raise Done
    sim.solve_ivp=capture
    try:
        with use_compressed_gw_quadrature(pc):
            sim.run_dimensionless(a_star_0=meta['initial_spin'],alpha_0=meta['alpha_0'],max_n=8,fa_GeV=meta['fa_GeV'],M_BH_solar=meta['mass_solar'],initial_axions=1,tau_end=end,transition_model=meta.get('transition_model','legacy'),curvature_211=curvature_211)
    except Done:pass
    except Exception as e:
        meta.update(actual_status='solver_partial',termination_reason=str(e),actual_end_years=last*meta['time_unit_years']);raise
    finally:
        flush();write_json(artifact(prefix, 'run_settings.json'),meta);sim.solve_ivp=raw

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Source run's input JSON, file prefix or legacy run folder")
    parser.add_argument("target", type=Path, nargs="?", default=DATA_ROOT, help="Output data root")
    parser.add_argument("--tag", default="bounded", help="Unique continuation label")
    args = parser.parse_args()
    run(args.source, args.target, tag=args.tag)
