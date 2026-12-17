"""Compare first-order horizon-channel fields with the occupied cloud on saved trajectories."""
from pathlib import Path
from argparse import ArgumentParser
import json
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from pbh_sr.response.cloud_response import response
from pbh_sr.paths import RUNS_DIR, RATES_DATA
from pbh_sr.storage.run_storage import artifact, number, run_prefix
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

MPL_GEV=1.22e19
YEAR_MINUTES=3.156e7/60
DEFAULT_OUTPUT = RUNS_DIR / 'forced_field_response'

def evaluate(t,q,a,logs,levels,alpha0,fa,p,j):
    ip,ij=levels.index(p),levels.index(j)
    aa=alpha0*q
    agrid=np.linspace(aa.min(),aa.max(),6)
    sgrid=np.linspace(a.min(),a.max(),11)
    vals=np.array([[response(ag,sp,p,j) for sp in sgrid] for ag in agrid])
    itp=RegularGridInterpolator((agrid,sgrid),vals)
    shape=itp(np.column_stack((aa,a)))
    tot=np.logaddexp.reduce(logs,axis=0)
    scale=aa*alpha0**2*(MPL_GEV/fa)**2/4
    result=shape*scale*np.exp(logs[ip]+.5*(logs[ij]-tot))
    rel_pump=shape*scale*np.exp(.5*(logs[ip]+logs[ij]))
    maximum=int(np.argmax(result))
    check=np.unique(np.r_[maximum, np.linspace(0,len(t)-1,17).astype(int)])
    fine=np.array([response(aa[i],a[i],p,j,points=4400,xmax=300,inner=1e-9,lpad=6) for i in check])
    err=np.max(abs(fine/shape[check]-1))
    assert err<.005,err
    nn,_,_,wp,wj=response(aa[maximum],a[maximum],p,j,profile=True)
    details=dict(pump=list(p),final=list(j),alpha0=alpha0,fa_GeV=fa,maximum=float(result[maximum]),
                 t_max_years=float(t[maximum]),maximum_relative_to_pump=float(rel_pump.max()),
                 peak_interpolated_shape=float(shape[maximum]),peak_fine_shape=float(fine[check==maximum][0]),
                 max_fractional_change_refined_checks=float(err),spin_at_max=float(a[maximum]),
                 q_at_max=float(q[maximum]),omega_drive_over_mu=(2*wp.real-wj.real)/aa[maximum])
    return result,rel_pump,details

def channel_label(n):
    return ''.join(map(str,n))

def main():
    ap=ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--runs', type=Path, default=RUNS_DIR, help="Root of the simulation archives")
    group.add_argument('--sim-dir', type=Path, help="Previous simulation folder with data/ and results/")
    ap.add_argument('--comparison-years', type=float, default=1e15)
    ap.add_argument('--transition-years', type=float, default=1e9)
    ap.add_argument('--flat-211', action='store_true', help='Select archived flat-space 211 runs')
    ap.add_argument('--out', type=Path, default=DEFAULT_OUTPUT)
    args = ap.parse_args()
    out = args.out
    runs = args.sim_dir / 'data' if args.sim_dir else args.runs
    cases=[(.3,1e18,None,(3,2,2),((6,4,4),(5,4,4)))]
    cases+= [(.1,fa,c,(2,1,1),((3,2,2),)) for c,fa in [('fa18',1e18),('fa16',1e16),('fa10',1e10)]]
    allinfo=[];run_data={}
    curvature_211 = None
    for alpha,fa,case,p,targets in cases:
        if case is not None and args.sim_dir:
            f = args.sim_dir / 'results/four_panel_self_interactions_alpha0.1_spin0.69_n3_closure1' / case / 'evolution.npz'
        else:
            tag = (f"transition644to544_1kpc_end{number(args.transition_years)}yr" if case is None
                   else f"comparison_end{number(args.comparison_years)}yr")
            suffixes = ["_bose_E4", ""] if case is None else [""]
            if not args.flat_211 and not args.sim_dir:
                suffixes.insert(0, suffixes[0] + "_curv211")
            for suffix in suffixes:
                prefix = run_prefix(runs, alpha=alpha, mass_solar=1e-6, spin=.69,
                                    fa_gev=fa, max_n=8 if case is None else 3, tag=tag + suffix)
                f = artifact(prefix, "populations.npz" if case is None else "evolution.npz")
                if f.is_file():
                    break
        if not f.is_file():
            ap.error(f"Missing cloud history {f}. See scripts/simulations/METHODS.txt.")
        with np.load(f,allow_pickle=False) as ar:
            curved = bool(ar.get("curvature_211", False))
            if curvature_211 is None:
                curvature_211 = curved
                if curved:
                    out = out / "curv211"
                out.mkdir(exist_ok=True, parents=True)
            if curved != curvature_211 or (curved and args.flat_211):
                ap.error("Select matching 211 annihilation models for all histories")
            levels=[tuple(map(int,x)) for x in ar['LEVELS']]
            logs,q,a=ar['ln_eps_all'],ar['Mtil'],ar['astar']
            if case is None:
                t=ar['t_years']; h=ar['h_644_to_544_1kpc']; gwpeak=int(np.argmax(h))
            else:
                t=ar['tau']*1e-6*(1.989e30/2.176e-8)*5.391e-44/(alpha*3.156e7)
        for j in targets:
            rat,pump,info=evaluate(t,q,a,logs,levels,alpha,fa,p,j)
            if case is None:
                info['t_GW_peak_years']=float(t[gwpeak]);info['ratio_at_GW_peak']=float(rat[gwpeak])
            allinfo.append(info); print(info,flush=True)
            name=case if case else channel_label(j)
            run_data[name]=(t,rat)
            peak=int(np.argmax(rat))
            # Spatial snapshot: driven positive-frequency multipoles divided by the
            # reference b^{-3/2} sqrt(sum N/(2mu)); arbitrary channel phase set to zero.
            snapshot=response(alpha*q[peak],a[peak],p,j,points=4400,xmax=300,inner=1e-9,lpad=6,spatial=True)
            source_scale=(alpha*q[peak])*alpha**2*(MPL_GEV/fa)**2/4*np.exp(
                logs[levels.index(p),peak] + .5*(logs[levels.index(j),peak]-np.logaddexp.reduce(logs[:,peak])))
            snapshot['cloud_normalized_driven_radial']=snapshot['driven_radial_modes']*source_scale
            snapshot['t_years']=t[peak];snapshot['alpha']=alpha*q[peak];snapshot['spin']=a[peak]
            direct=np.sqrt(np.sum(abs(snapshot['cloud_normalized_driven_radial'])**2*snapshot['quadrature_weights_x2_dx']))
            np.testing.assert_allclose(direct,rat[peak],rtol=.005,atol=0)
            np.savez_compressed(out/f'spatial_{name}_at_maximum.npz',**snapshot)
            np.savez_compressed(out/f'response_{name}.npz',t_years=t,field_to_cloud=rat,
                                field_to_pump=pump,alpha0=alpha,fa_GeV=fa,pump=p,final=j)
    # Check the leading ingoing flux against the legacy one-multipole table at its reference spin.
    for p,j,al in [((2,1,1),(3,2,2),.1),((3,2,2),(5,4,4),.3),((3,2,2),(6,4,4),.3)]:
        path=RATES_DATA/'self_interactions/rates'/('_'.join(channel_label(i) for i in (p,p,j))+'_BH_LvrHc_.dat')
        arr=np.loadtxt(path);table=float(np.exp(np.interp(np.log(al),np.log(arr[:,0]),np.log(arr[:,1]))))
        _,flux=response(al,.95,p,j,points=4400,xmax=300,inner=1e-9,lpad=6,return_flux=True)
        for info in allinfo:
            if info['pump']==list(p) and info['final']==list(j):
                info['Kerr_to_tabulated_horizon_rate_ratio_at_reference_spin']=float(flux[0]/table)
    (out/'field_response_summary.json').write_text(json.dumps(allinfo,indent=2)+'\n')
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','pdf.fonttype':42,
                         'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    colors={'644':'#205e91','544':'#ac5133','fa18':'#205e91','fa16':'#ac5133','fa10':'#008679'}
    fig,axes=plt.subplots(1,2,figsize=(11,4.1),sharey=True,layout='constrained')
    for ax in axes:
        ax.set_yscale('log');ax.set_ylim(1e-12,4);ax.axhline(1,color='.32',lw=.85,ls=':')
        ax.tick_params(direction='in')
        ax.set_yticks(10.**np.arange(-12,1,2))
    for key in ('644','544'):
        t,rat=run_data[key]
        for k,ax in enumerate(axes):
            scale=YEAR_MINUTES if k else 1.
            ax.plot(t[1:]*scale,rat[1:],color=colors[key],lw=1.7,
                    label=rf'$322+322\to {key}+\mathrm{{BH}}$')
    axes[0].set(xscale='log',xlim=(1e-7,1e9),xlabel='Time since simulation start [yr]',
                ylabel=r'$\Vert\delta\phi_{\rm channel}\Vert/\Vert\phi^{(0)}_{\rm cloud}\Vert$')
    axes[0].set_title('Full evolution',loc='left')
    axes[1].set(xlim=(40,105),xlabel='Time since simulation start [min]')
    axes[1].set_title('Early transition burst',loc='left')
    axes[1].axvline(allinfo[0]['t_GW_peak_years']*YEAR_MINUTES,ls='--',color='.4',lw=.9)
    axes[1].text(allinfo[0]['t_GW_peak_years']*YEAR_MINUTES+1.1,.03,'GW peak',color='.35',fontsize=9)
    axes[0].legend(loc='lower right',frameon=False,fontsize=10)
    for ext in ('pdf','png'):fig.savefig(out/f'driven_field_burst_alpha0.3.{ext}',dpi=210)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.8,4.2),layout='constrained')
    for key in ('fa18','fa16','fa10'):
        t,rat=run_data[key]
        ax.plot(t[1:],rat[1:],color=colors[key],lw=1.6,label=rf'$f_a=10^{{{key[2:]}}}\,\mathrm{{GeV}}$')
    ax.set(xscale='log',yscale='log',xlim=(1e-9,1e15),ylim=(1e-12,4),
           xlabel='Time since simulation start [yr]',
           ylabel=r'$\Vert\delta\phi_{\rm channel}\Vert/\Vert\phi^{(0)}_{\rm cloud}\Vert$')
    ax.set_title(r'$211+211\to322+\mathrm{BH}$, $\alpha_0=0.1$',loc='left')
    ax.axhline(1,ls=':',lw=.85,color='.32');ax.legend(frameon=False)
    for ext in ('pdf','png'):fig.savefig(out/f'driven_field_populations_alpha0.1.{ext}',dpi=210)
    plt.close(fig)

if __name__=='__main__': main()
