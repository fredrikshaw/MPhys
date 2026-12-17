"""Dispatch the free or fixed-coupling grid and archive finite, directly resolved populations."""
import argparse
import hashlib
import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pbh_sr.evolution import self_interacting_superradiance as sim
from pbh_sr.evolution.transition_terms import TransitionNetwork
from pbh_sr.paths import RATES_DATA, RUNS_DIR
from pbh_sr.storage.run_storage import artifact, run_prefix

ALPHAS = np.linspace(0.1, 1.5, 10)
EXPONENTS = range(-11, 3)
SPIN, FIXED_FA, END = .69, 1e18, 1e9
LEVELS = np.asarray(sim._si_level_list(8, True))

def atomic_json(path, obj):
    tmp = path.with_name(path.name + '.writing')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def bundle_model(manifest):
    """Identify a rate bundle, including legacy manifests without a model name."""
    model = manifest.get('transition_model', 'legacy')
    levels = list(map(tuple, manifest['levels']))
    pairs = [p[:2] for p in TransitionNetwork(levels, model).pairs]
    if not np.array_equal(levels, LEVELS) or pairs != list(map(tuple, manifest['transition_pairs'])):
        raise ValueError(f'Input bundle does not match the {model} transition basis')
    return model


def physics(metadata):
    """Missing flags identify earlier spectra, stimulated-only rates or flat 211."""
    return dict(bose_enhancement=bool(metadata.get("bose_enhancement", False)),
                spectrum_order=int(metadata.get("spectrum_order", 2)),
                curvature_211=bool(metadata.get("curvature_211", False)))


def physics_suffix(bose_enhancement=False, spectrum_order=2, curvature_211=False):
    return (("_bose" if bose_enhancement else "")
            + (f"_E{spectrum_order}" if spectrum_order != 2 else "")
            + ("_curv211" if curvature_211 else ""))


def sweep_tag(model, **options):
    """Keep historical sweep names and never reuse their trajectories for new rates."""
    return 'sweep_end1e9yr' + ('' if model == 'legacy' else '_tr_' + model) + physics_suffix(**options)


def paths(root, i, power, *, fa=FIXED_FA, transition_model='legacy', **options):
    prefix = run_prefix(root, alpha=float(ALPHAS[i]), mass_solar=10.**power, fa_gev=fa,
                        model='fixed', max_n=8, spin=SPIN, tag=sweep_tag(transition_model, **options))
    return artifact(prefix, 'populations.npz'), artifact(prefix, 'run_settings.json')

def run_one(i, power, args, fa):
    alpha, mass = float(ALPHAS[i]), 10.**power
    archive, settings = paths(args.output, i, power, fa=fa, transition_model=args.transition_model, **args.physics)
    if archive.exists() and settings.exists():
        m=json.loads(settings.read_text())
        if m.get('transition_model', 'legacy') != args.transition_model or physics(m) != args.physics:
            raise ValueError(f'Transition model mismatch for {archive}')
        if m['status'] in ('complete','physical_stop','bosenova_threshold') or not args.retry:return m
    directory=args.work / (args.transition_model+physics_suffix(**args.physics)) / f'm{power}_a{i:02d}'; directory.mkdir(parents=True,exist_ok=True)
    entry = args.alpha_inputs[i]
    infile = args.inputs / entry['input_file']
    if entry['alpha'] != alpha or hashlib.sha256(infile.read_bytes()).hexdigest() != entry['input_sha256']:
        raise ValueError(f'Input bundle mismatch for {infile}')
    cmd=[str(args.solver),str(infile),str(directory),repr(alpha),repr(mass),repr(END),str(args.seconds)]
    if args.rtol:cmd.extend([str(args.rtol),str(args.rtol*10)])
    if shutil.disk_usage(args.work).free<25*2**30:raise RuntimeError('25 GiB disk reserve reached')
    with (directory/'integration.log').open('w') as log:
        proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    report=json.loads((directory/'status.json').read_text())
    if physics(report) != args.physics:
        raise ValueError("The native binary and rate manifest use different physics")
    raw=directory/'trajectory.bin'
    if raw.stat().st_size % (35*8):raise ValueError('Unfinished binary record')
    a=np.memmap(raw,mode='r',dtype='<f8').reshape(-1,35)
    tau=a[:,0]; logs=np.maximum(a[:,1:33].T,np.log(sim.EPS_FLOOR));q=a[:,33];spin=a[:,34]
    unit=mass*sim.M_SUN_PLANCK*sim.T_PL_S/(alpha*sim.YEAR_S)
    seed=(mass*sim.M_SUN_PLANCK)**-2
    if tau[0]!=0 or not np.all(np.diff(tau)>0) or not np.isfinite(a).all():
        raise ValueError('Non-finite or non-monotone trajectory')
    if not np.allclose(logs[:,0],np.log(seed),atol=1e-10,rtol=0):raise ValueError('Incorrect seed')
    if not np.all((q>0)&(q<=1+1e-8)) or not np.all((spin>=-1e-8)&(spin<=SPIN+1e-8)):raise ValueError('Unphysical accepted BH state')
    if np.any(logs>np.log((SPIN+seed*sum(LEVELS[:,2]))/LEVELS[:,2])[:,None]+1e-7):raise ValueError('Population exceeds available angular momentum')
    t=tau*unit;reached=float(t[-1]); st=report['status']
    if np.isclose(reached,END,rtol=2e-12,atol=0):st='complete'
    elif st=='complete':raise RuntimeError('Solver endpoint mismatch')
    if archive.exists() and settings.exists() and json.loads(settings.read_text())['actual_end_years']>reached:return json.loads(settings.read_text())
    archive.parent.mkdir(parents=True,exist_ok=True);temp=archive.with_suffix('.tmp')
    m=dict(**args.physics, transition_model=args.transition_model, input_sha256=entry['input_sha256'],
           alpha_0=alpha,initial_spin=SPIN,mass_solar=mass,fa_GeV=fa,max_n=8,
           include_truncation_levels=True,initial_axions_per_level=1,epsilon_seed=seed,
           requested_end_years=END,actual_end_years=reached,mu_eV=alpha/(mass*sim.M_SUN_PLANCK)*sim.HBAR_EV_S/sim.T_PL_S,
           time_unit_years=unit,final_spin=float(spin[-1]),final_mass_ratio=float(q[-1]),
           saved_samples=len(t),status=st,actual_status=st,levels=LEVELS.tolist(),
           archive_filename=archive.name,solver_status=report,solver_exit_code=proc.returncode)
    if np.isinf(fa):
        m.update(fa_GeV=None, self_interactions_enabled=False, include_absorption=True)
    with temp.open('wb') as handle:
        np.savez_compressed(handle,fa_GeV=fa,LEVELS=LEVELS,t_years=t,tau=tau,ln_eps_all=logs,
                            eps_all=np.exp(logs),Mtil=q,astar=spin,alpha=alpha*q,
                            **{key:m[key] for key in ('transition_model','bose_enhancement','spectrum_order','curvature_211','input_sha256','alpha_0','mass_solar','mu_eV','initial_spin','epsilon_seed','actual_end_years','requested_end_years','actual_status','time_unit_years')})
    with np.load(temp,allow_pickle=False) as saved:
        if not np.array_equal(saved['ln_eps_all'],logs):raise RuntimeError('Population roundtrip failed')
    temp.replace(archive);m['archive_sha256']=hashlib.sha256(archive.read_bytes()).hexdigest()
    atomic_json(settings,m)
    return m

def main(*, free):
    fa = np.inf if free else FIXED_FA
    method = 'free' if free else 'interacting'
    p = argparse.ArgumentParser(description=f"Run the {method} ten-alpha grid.")
    p.add_argument('--solver', type=Path, required=True, help=f"Built native/{method} solver")
    p.add_argument('--inputs', type=Path, default=RATES_DATA / 'native' / 'inputs')
    p.add_argument('--output', type=Path, default=RUNS_DIR)
    p.add_argument('--work', type=Path, default=RUNS_DIR / 'scratch' / method)
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--seconds',type=float,default=60.);p.add_argument('--retry',action='store_true');p.add_argument('--rtol',type=float)
    p.add_argument('--indices',type=int,nargs='+',default=range(10));p.add_argument('--powers',type=int,nargs='+',default=sorted(EXPONENTS,reverse=True))
    args=p.parse_args();args.work.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.inputs/'manifest.json').read_text())
    args.transition_model = bundle_model(manifest)
    args.physics = physics(manifest)
    args.alpha_inputs = manifest['alpha_inputs']
    if manifest['alphas'] != ALPHAS.tolist():
        p.error("This sweep needs the original 10-point alpha grid; see native/README.md for custom comparisons.")
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs={pool.submit(run_one,i,power,args,fa):(i,power) for power in args.powers for i in args.indices}
        errors=0
        for job in as_completed(jobs):
            try:
                m=job.result();msg=f"{m['status']} {m['actual_end_years']:.6g} yr | {m['saved_samples']} samples"
            except Exception as e:
                errors+=1;msg=f'ERROR {e!r}'
            print(time.strftime('%H:%M:%S'),jobs[job],msg,flush=True)
    if errors:
        raise SystemExit(1)
