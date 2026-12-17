"""Evolve QCD-matched axions on the 32-state m=l basis, saving every accepted sample."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from pbh_sr.evolution import self_interacting_superradiance as sim
from pbh_sr.evolution.comparison_gw_quadrature import use_compressed_gw_quadrature
from pbh_sr.evolution.n8_numerics_precise import comparison_integrator
from pbh_sr.rates import ParamCalculator as pc

from pbh_sr.storage.run_storage import DATA_ROOT, artifact, run_prefix

OUT = DATA_ROOT
ALPHAS=(0.1,0.25,0.5,0.75,1.,1.25)

def write_json(file,data):
    tmp=file.with_suffix('.writing')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(file)

def qcd_parameters(alpha, mass_solar):
    """Return axion mass [eV], physical decay constant and quartic scale [GeV]."""
    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(mass_solar) or mass_solar <= 0:
        raise ValueError("Alpha and PBH mass must be finite and positive")
    mass_planck = mass_solar * sim.M_SUN_PLANCK
    mu_eV = alpha / mass_planck * sim.HBAR_EV_S / sim.T_PL_S
    f_qcd = 5.70e6 / mu_eV
    return mu_eV, f_qcd, f_qcd / np.sqrt(.346)


def validate_qcd_metadata(meta):
    if meta.get("coupling_model", "qcd") != "qcd" or "F_QCD_GeV" not in meta or meta["max_n"] != 8:
        raise ValueError("Expected metadata for an n=8 QCD run")
    _, f_qcd, fa = qcd_parameters(meta["alpha_0"], meta["mass_solar"])
    if not np.allclose((f_qcd, fa), (meta["F_QCD_GeV"], meta["fa_GeV"]), atol=0, rtol=1e-12):
        raise ValueError("Stored coupling disagrees with the QCD relation for the initial mass and alpha")


def qcd_prefix(root, alpha, mass_solar, spin=.69, tag=None, *, curvature_211=True):
    if curvature_211:
        tag = f"{tag}_curv211" if tag else "curv211"
    _, _, fa = qcd_parameters(alpha, mass_solar)
    return run_prefix(root, alpha=alpha, mass_solar=mass_solar, fa_gev=fa,
                      model="qcd", max_n=8, spin=spin, tag=tag)


def trajectory_file(prefix, name):
    # Legacy standalone run folders can still be used as explicit inputs.
    return prefix / name if prefix.is_dir() else artifact(prefix, name)


def accepted_files(prefix):
    marker = trajectory_file(prefix, "accepted_")
    chunks = {}
    for path in marker.parent.glob(marker.name + "[0-9]*.npz"):
        ordinal = path.stem[len(marker.name):]
        if ordinal.isdecimal():
            chunks[int(ordinal)] = path
    if chunks and sorted(chunks) != list(range(len(chunks))):
        raise ValueError(f"Missing accepted trajectory chunks for {prefix}")
    return [chunks[i] for i in range(len(chunks))]


def reserve_trajectory(prefix, meta):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if any(artifact(prefix, name).exists() for name in ("evolution.npz", "run_settings.json", "terminal_state.npz")) or accepted_files(prefix):
        raise FileExistsError(f"Trajectory already exists for {prefix}. Choose another --tag.")
    try:
        with artifact(prefix, "input.json").open("x") as handle:
            json.dump(meta, handle, indent=2)
            handle.write("\n")
    except FileExistsError as exc:
        raise FileExistsError(f"Run already started for {prefix}. Choose another --tag.") from exc


def run(alpha, out=OUT, method='BDF', smooth=False, late_tau=1e25, *,
        mass_solar=1e-6, spin=.69, end_years=1e15, tag=None, transition_model="multipole", curvature_211=True):
    levels=sim._si_level_list(8,True)
    mass=mass_solar
    mass_planck=mass*sim.M_SUN_PLANCK
    mu_eV, fa_phys, fa = qcd_parameters(alpha, mass)
    unit=mass_planck*sim.T_PL_S/(alpha*sim.YEAR_S)
    if not np.isfinite(end_years) or end_years <= 0:
        raise ValueError("The requested end time must be finite and positive")
    prefix=qcd_prefix(out, alpha, mass, spin, tag, curvature_211=curvature_211)
    meta={'coupling_model':'qcd','alpha_0':alpha,'mass_solar':mass,'initial_spin':spin,'F_QCD_GeV':fa_phys,'fa_GeV':fa,'mu_eV':mu_eV,'time_unit_years':unit,'epsilon_seed':1/mass_planck**2,'max_n':8,'levels':levels,'initial_axions_per_level':1,'requested_end_years':end_years,'floor_regularization':smooth,'late_tau':late_tau,'method':method,'rate_bounds':'julia','SI_reference_spin':.95,'source_sha256':hashlib.sha256(Path(sim.__file__).read_bytes()).hexdigest(),'GW_distance_kpc':1.,'quartic_QCD_coefficient':.346}
    meta["transition_model"] = transition_model
    meta["bose_enhancement"] = True
    meta["spectrum_order"] = 4
    meta["curvature_211"] = curvature_211
    reserve_trajectory(prefix, meta)
    raw=sim.solve_ivp
    ts=[]; ys=[]; last=-1.; chunk=0; last_flush=time.monotonic()
    def flush():
        nonlocal chunk,last_flush
        if not ts:return
        values=np.asarray(ys).T
        file=artifact(prefix, f'accepted_{chunk:06d}.npz')
        tmp=file.with_suffix('.writing')
        with tmp.open('wb') as f:
            np.savez_compressed(f,tau=ts,ln_eps_all=np.maximum(values[:-2],np.log(sim.EPS_FLOOR)),Mtil=values[-2],astar=values[-1],LEVELS=levels)
        tmp.replace(file);ts.clear();ys.clear();chunk+=1;last_flush=time.monotonic()
    def record(t,y):
        nonlocal last
        if t>last:
            ts.append(t);ys.append(np.array(y,copy=True));last=t
            if len(ts)>=256 or t==0 or time.monotonic()-last_flush>3:flush()
        return 1.
    try:
        with use_compressed_gw_quadrature(pc), comparison_integrator(sim,late_tau=late_tau,alpha_0=alpha,initial_spin=spin,levels=levels,epsilon_seed=meta['epsilon_seed']) as records:
            integrate=sim.solve_ivp
            def observed(fun,interval,initial,**kw):
                # Regularize only downward drift within one e-fold of the
                # artificial population floor. Recover the raw loss first
                # using the original, immediately interior RHS/Jacobian.
                if smooth:
                    base_fun,base_jac=fun,kw['jac']
                    floor=np.log(sim.EPS_FLOOR)
                    def free_state(y):
                        z=y.copy()
                        z[:-2]=np.maximum(z[:-2],np.nextafter(floor,np.inf))
                        return z
                    def fun(t,y):
                        dy=base_fun(t,free_state(y))
                        x=y[:-2]-floor
                        near=(x<1)&(dy[:-2]<0)
                        dy[:-2][near]*=x[near]
                        return dy
                    def jac(t,y):
                        z=free_state(y)
                        m=base_jac(t,z).copy()
                        drift=base_fun(t,z)[:-2]
                        x=y[:-2]-floor
                        m[:,np.flatnonzero(x<=0)]=0
                        near=np.flatnonzero((x<1)&(drift<0))
                        m[near]*=x[near,None]
                        m[near,near]+=drift[near]
                        return m
                    kw['jac']=jac
                events=kw['events']
                events=list(events) if isinstance(events,(tuple,list)) else [events]
                kw['events']=[*events,record]
                return integrate(fun,interval,initial,**kw)
            sim.solve_ivp=observed
            result=sim.run_dimensionless(a_star_0=spin,alpha_0=alpha,max_n=8,M_BH_solar=mass,initial_axions=1,tau_end=end_years/unit,fa_GeV=fa,include_absorption=True,include_truncation_levels=True,solver_method=method,transition_model=transition_model,curvature_211=curvature_211,rate_bounds='julia',samples_per_decade=150,max_log10_change=.08,max_spin_change=.001,early_step_efolds=.25)
        if result is None:raise RuntimeError('No initially superradiant state')
        flush()
        if result.termination_reason=='completed' and not np.isclose(result.tau[-1]*unit,end_years):raise RuntimeError('Endpoint check failed')
        archive = artifact(prefix, 'evolution.npz')
        temporary = archive.with_name(archive.stem + '_writing.npz')
        sim.save_dimensionless(result, temporary)
        temporary.with_name(temporary.stem + '_rescaling.txt').replace(archive.with_name(archive.stem + '_rescaling.txt'))
        temporary.replace(archive)
        print(f"QCD trajectory saved to {archive}")
        reason=result.termination_reason
        meta.update(termination_reason=reason,actual_end_years=float(result.tau[-1]*unit),final_spin=float(result.astar[-1]),actual_status='complete' if reason=='completed' else 'physical_stop',samples=len(result.tau),archive_filename=archive.name,late_intervals=len(records))
    except Exception as ex:
        flush()
        meta.update(termination_reason=repr(ex),actual_end_years=last*unit if last>=0 else None,actual_status='solver_partial')
        write_json(artifact(prefix, 'run_settings.json'),meta)
        raise
    finally:sim.solve_ivp=raw
    write_json(artifact(prefix, 'run_settings.json'),meta)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alpha',required=True,type=float,choices=ALPHAS)
    parser.add_argument('--transition-model', choices=sim.MODELS, default='multipole')
    parser.add_argument('--flat-211', action='store_true', help='Use the previous flat-space 211 annihilation rate')
    parser.add_argument('--outdir',type=Path,default=OUT)
    parser.add_argument('--method',choices=('BDF','Radau'),default='BDF')
    parser.add_argument('--smooth',action='store_true')
    parser.add_argument('--late-tau',type=float,default=1e25)
    parser.add_argument('--mass-solar', type=float, default=1e-6)
    parser.add_argument('--spin', type=float, default=.69)
    parser.add_argument('--end-years', type=float, default=1e15)
    parser.add_argument('--tag', help='Distinguish runs with the same physical parameters')
    args=parser.parse_args()
    run(args.alpha,args.outdir,args.method,args.smooth,args.late_tau,
        mass_solar=args.mass_solar, spin=args.spin, end_years=args.end_years, tag=args.tag,
        transition_model=args.transition_model, curvature_211=not args.flat_211)


if __name__ == "__main__":
    main()
