"""Detector reach for the directly resolved QCD 866 -> 766 transition.
Use one common alpha and episode per mass. Partial windows give only demonstrated reach.
"""
from argparse import ArgumentParser
from collections import defaultdict,Counter
from functools import lru_cache
from pathlib import Path
import csv,json,hashlib,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
def main():
    p=ArgumentParser(description=__doc__)
    for name in ('sim','comparison','inputs','data'):p.add_argument(name,type=Path)
    p.add_argument('--output',type=Path,default=HERE)
    a=p.parse_args();cmp=a.comparison.resolve();sweep=cmp/'transition_fa1e18_eighth_decade';det=cmp.parents[1]
    sys.path[:0]=list(map(str,[a.sim.resolve(),sweep,cmp,det]))
    import self_interacting_superradiance as sim
    import GWDetectors as gw
    from qcd_alpha_scan_n8 import qcd_prefix,qcd_parameters
    from run_storage import artifact
    from measure_signal_peaks import read_tables,peak_indices,peak_window
    from detector_filter import evaluate,band,save_csv
    from merger_reference import read_merger_reference
    from plot_detector_reaches import styles
    from plot_merger_and_transition_reach import draw_merger_panel,MERGER_MASS_RANGE
    from run_qcd import TAG

    mf=json.loads((a.inputs/'manifest.json').read_text()); rows=[];index=[];counts=defaultdict(Counter)
    for cfg in mf['alpha_inputs']:
        alpha=cfg['alpha']; levels,procs,lo,hi=read_tables(a.inputs,mf,cfg)
        i,j=levels.index((8,6,6)),levels.index((7,6,6))
        coeff=next(c for l,r,c in procs if (l,r)==(i,j))
        for k in range(-112,17):
            mass=10.**(k/8);pref=qcd_prefix(a.data,alpha,mass,tag=TAG)
            archive=artifact(pref,'populations.npz');m=json.loads(artifact(pref,'run_settings.json').read_text())
            with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==m['archive_sha256']
            mu,physical,eff=qcd_parameters(alpha,mass)
            with np.load(archive,allow_pickle=False) as z:
                assert z['alpha_0']==alpha and z['mass_solar']==mass and z['initial_spin']==.69
                assert np.array_equal(z['LEVELS'],levels) and np.allclose([mu,physical,eff],[z['mu_eV'],z['F_QCD_GeV'],z['fa_GeV']],atol=0,rtol=1e-13)
                q,t,logs=z['Mtil'],z['t_years'],z['ln_eps_all'][[i,j]]
                seed=np.log(z['epsilon_seed']);status=z['actual_status'].item()
            assert np.isclose(t[-1],m['actual_end_years'],rtol=1e-12,atol=0)
            counts[mass][status]+=1
            index.append(dict(mass_solar=mass,alpha=alpha,mu_eV=mu,F_QCD_GeV=physical,quartic_scale_GeV=eff,
                              status=status,end_years=t[-1],max_bosenova_ratio=m['solver_status']['max_bosenova_ratio'],
                              archive=str(archive.relative_to(a.data)),samples=len(t),bytes=archive.stat().st_size,sha256=m['archive_sha256']))
            w=(alpha*q)**2/2*(1/7**2-1/8**2)
            rate=np.polynomial.chebyshev.chebval(2*(q-lo)/(hi-lo)-1,coeff)
            assert np.all(rate>0)
            h=mass*sim.M_SUN_PLANCK/sim.KPC_PLANCK*np.exp(.5*logs.sum(axis=0))*np.sqrt(8*rate/w)
            elig=np.min(logs,axis=0)>=seed+np.log1p(-1e-12)
            strongest=int(np.argmax(np.where(elig,h,-np.inf)))
            exact=sim.dimensionless_transition_rate(8,6,7,6,alpha,q[strongest])
            np.testing.assert_allclose(rate[strongest],exact,rtol=1e-8,atol=0)
            for rank,z in enumerate(peak_indices(h,elig,True),start=1):
                seed_only=max(logs[:,z])<=seed+np.log1p(1e-12)
                if rank>1 and seed_only:continue
                z,left,right,lc,rc,num=peak_window(t,h,elig,z)
                rows.append(dict(coupling='qcd',kind='transition',channel='866->766',mass_solar=mass,alpha=alpha,
                   F_QCD_GeV=physical,h_peak_1kpc=h[z],f_peak_hz=w[z]*mu/(2*np.pi*sim.HBAR_EV_S),
                   t_peak_yr=t[z],duration_yr=right-left,left_censored=int(lc),right_censored=int(rc),
                   seed_only=int(seed_only),peak_at_last=int(z==len(t)-1),samples_above_half=num,episode_rank=rank,
                   integration_status=status,end_years=t[-1]))
    assert len(index)==1290 and all(sum(d.values())==10 for d in counts.values())
    save_csv(a.output/'run_index.csv',index);save_csv(a.output/'resolved_transition_episodes.csv',rows)
    @lru_cache(maxsize=65536)
    def psd(key,f):return float(gw.detector_noise_psd(key,np.array([f]))[0])
    keys=gw.PLOTTED_DETECTOR_KEYS
    catalog={k:(gw.ALL_DETECTORS[k],gw.detector_response(k),band(k,gw),psd) for k in keys}
    bymass=defaultdict(list)
    for row in rows:bymass[row['mass_solar']].append(row)
    reach=[]
    for mass,sources in sorted(bymass.items()):
        batches=[[evaluate(r,k,catalog) for k in keys] for r in sources]
        scores=[max((r['distance_kpc'] for r in b if r['status']=='eligible'),default=0) for b in batches]
        selected=int(np.argmax(scores))
        for n,r in enumerate(batches[selected]):
            r=dict(r,mass_has_partial=int(any(s not in ('complete','bosenova_threshold') for s in counts[mass])),
                   F_QCD_GeV=sources[selected]['F_QCD_GeV'],integration_status=sources[selected]['integration_status'])
            if scores[selected]==0:
                r.update(alpha=None,F_QCD_GeV=None,integration_status=None,status='no_eligible_in_resolved_window')
                for field in ('strain_1kpc','frequency_hz','peak_years','width_years','ringup_s','observation_s',
                              'width_censored','left_censored','right_censored','peak_at_last','ringup_component','ringup_origin','psd_hz_inv'):r[field]=None
            reach.append(r)
    save_csv(a.output/'reach_qcd.csv',reach)
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','text.usetex':False,'axes.labelsize':12,'xtick.labelsize':9,'ytick.labelsize':9,'savefig.dpi':210})
    fig,(l,r)=plt.subplots(1,2,figsize=(13,5.95),sharex=True,sharey=True)
    fig.subplots_adjust(left=.066,right=.982,top=.932,bottom=.272,wspace=.12)
    l.set(xscale='log',yscale='log',xlim=MERGER_MASS_RANGE,ylim=(1e-14,1e6),xlabel=r'Remnant PBH mass $M_{\rm PBH}\ [M_\odot]$',ylabel=r'$d_{\rm max}\ [\mathrm{kpc}]$')
    omitted={'ligo_data','mwb_efr','mwb_dmr','adv_ligo'}
    for k,(label,col,_,ls) in styles.items():
        if k not in omitted:
            vals=[z for z in reach if z['detector']==k]
            l.plot([z['mass_solar'] for z in vals],[z['distance_kpc'] if z['status']=='eligible' else np.nan for z in vals],color=col,ls=ls,lw=1.5,label=label)
    refs=read_merger_reference(sweep/'fixed_alpha_free/merger_radii_corrected.csv')
    for f,ls in ((1.,'-'),(.001,'--')):
        rr=sorted((v for v in refs if float(v['f_pbh'])==f),key=lambda v:float(v['post_merger_mass_solar']))
        x=[float(v['post_merger_mass_solar']) for v in rr];y=[float(v['paper_normalized_radius_kpc']) for v in rr]
        if f==1.:l.fill_between(x,y,1e6,color='#dedede',lw=0,zorder=0)
        l.plot(x,y,color='black',ls=ls,lw=1.7,label=rf'$R_{{1\,\mathrm{{yr}}}},\ f_{{\rm PBH}}={f:g}$')
    l.set_title(r'$866\to766$ transition    ·    QCD axion',loc='left',fontsize=13)
    l.text(.045,.956,'> 1 event per year',transform=l.transAxes,fontsize=11,va='center')
    l.grid(True,which='major',color='.86',lw=.6,ls='--');l.set_axisbelow(True)
    draw_merger_panel(r,gw,styles,det,limits=(1e-14,1e6));r.set_ylabel('')
    r.set_xticks(10.**np.arange(-14,1,2));r.set_yticks(10.**np.arange(-14,7,2));r.set_ylim(1e-14,1e6)
    if any(z['mass_has_partial'] for z in reach):
        l.text(.04,.055,'Reach from directly resolved intervals',transform=l.transAxes,fontsize=9,color='.3',
               bbox={'facecolor':'white','edgecolor':'none','alpha':.85})
    fig.legend(*l.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.52,.009),ncol=4,frameon=False,fontsize=9,handlelength=2.45,columnspacing=2.)
    for ext in ('png','pdf'):fig.savefig(a.output/f'reach_binary_mergers_and_transition_QCD.{ext}')
    plt.close(fig)
    print(Counter(z['status'] for z in index))
if __name__=='__main__':main()
