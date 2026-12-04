"""Plot the individual GW channel with the largest eligible peak in each saved run."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullFormatter
import numpy as np
from numpy.polynomial import Chebyshev

HERE = Path(__file__).resolve().parent
MASS, SPIN = 1e-6, .69
SERIES = {'inf': '#293754', '1e18': '#167E7A', '1e14': '#C9693F', '1e10': '#96547F'}


def rate_curves(sim, levels, alpha):
    """Interpolate the same smooth mass-dependent GW kernels used by the sweep."""
    ann = [(i,i) for i,(n,l,_) in enumerate(levels) if sim._check_ann_available(n,l)]
    trans = [(i,j) for i,(n,l,_) in enumerate(levels) for j,(nj,lj,_) in enumerate(levels)
             if n>nj and sim._check_tr_available(n,l,nj,lj)]
    assert (len(ann),len(trans)) == (28,56)
    curves = {}
    for i,j in ann+trans:
        ni,li,_ = levels[i]
        nj,lj,_ = levels[j]
        def sample(q):
            if i == j:
                return np.array([sim.dimensionless_annihilation_rate(ni,li,alpha,v) for v in q])
            return np.array([sim.dimensionless_transition_rate(ni,li,nj,lj,alpha,v) for v in q])
        fit = Chebyshev.interpolate(sample,16,domain=[.9,1.])
        checks = np.linspace(.9,1.,21)
        np.testing.assert_allclose(fit(checks),sample(checks),rtol=1e-8,atol=0)
        curves[i,j]=fit
    return curves


def strongest(sim, alpha, curves, levels, path):
    with np.load(path, allow_pickle=False) as run:
        assert run['actual_status'] == 'complete' and run['distance_kpc'] == 1.
        assert run['alpha_0'] == alpha and run['mass_solar'] == MASS and run['initial_spin'] == SPIN
        assert float(run['fa_GeV']) == float(path.parent.parent.name.removeprefix('fixed_fa_').removesuffix('GeV'))
        assert np.array_equal(run['LEVELS'],levels)
        logs, q, t = run['ln_eps_all'], run['Mtil'], run['t_years']
        eligible = logs >= np.log(run['epsilon_seed']) + np.log1p(-1e-12)
        reference = run['h_644_to_544_1kpc']
    assert t[0]==0 and np.all(np.diff(t)>0) and np.isclose(t[-1],1e9)
    assert q.min()>=.9 and q.max()<=1.+1e-10
    scale = MASS*sim.M_SUN_PLANCK/sim.KPC_PLANCK
    alpha2=(alpha*q)**2
    best_value=-np.inf
    for (i,j),fit in curves.items():
        ni,li,_=levels[i]
        nj,lj,_=levels[j]
        w=2*(1-alpha2/(2*ni**2)) if i==j else alpha2/2*(1/nj**2-1/ni**2)
        rate=fit(q)
        assert np.all(rate>0) and np.all(w>0)
        h=scale*np.exp((logs[i]+logs[j])/2)*np.sqrt(8*rate/w)
        if (levels[i],levels[j]) == ((6,4,4),(5,4,4)):
            np.testing.assert_allclose(h,reference,rtol=1e-8,atol=0)
        mask=eligible[i]&eligible[j]
        peak=int(np.argmax(np.where(mask,h,-np.inf)))
        if h[peak]>best_value:
            best_value=h[peak]
            direct=(sim.dimensionless_annihilation_rate(ni,li,alpha,q[peak]) if i==j
                    else sim.dimensionless_transition_rate(ni,li,nj,lj,alpha,q[peak]))
            np.testing.assert_allclose(rate[peak],direct,atol=0,rtol=1e-8)
            best=(i,j,peak,np.where(mask,h,np.nan))
    return t,best


def state_name(state):
    return ''.join(str(k) for k in state)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--simulation-dir',type=Path,default=HERE.parents[1])
    project=p.parse_args().simulation_dir.resolve()
    sys.path.insert(0,str(project))
    import self_interacting_superradiance as sim
    import ParamCalculator as pc
    from comparison_gw_quadrature import use_compressed_gw_quadrature
    levels=[tuple(s) for s in sim._si_level_list(8,True)]
    plt.rcParams.update({'font.family':'serif','font.size':11,'mathtext.fontset':'stix',
                         'text.usetex':False,'axes.linewidth':.9,'savefig.dpi':220,
                         'lines.solid_capstyle':'round','pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.35),sharex=True,sharey=True)
    fig.subplots_adjust(left=.086,right=.973,bottom=.153,top=.963,wspace=.13)
    for panel,(ax,alpha) in enumerate(zip(axes,(.3,.75))):
        ax.set(xscale='log',yscale='log',xlim=(1e-7,1e9),ylim=(1e-50,1e-25))
        ax.set_xlabel('time post merger [yr]',fontsize=12)
        with use_compressed_gw_quadrature(pc):
            curves=rate_curves(sim,levels,alpha)
        winners=[]
        for case,color in SERIES.items():
            folder=project/'data'/f'fixed_fa_{case}GeV'/'M_1e-6Msun'
            archive=folder/f'alpha_{alpha}_fa_{case}GeV_M_1e-6Msun_n8_spin0.69_transition644to544_1kpc_end1e9yr_populations.npz'
            t,(i,j,k,h)=strongest(sim,alpha,curves,levels,archive)
            winners.append((i,j))
            ax.plot(t[1:],h[1:],color=color,ls='-',lw=3. if case=='inf' else 1.8)
            name=state_name(levels[i])+(' annihilation' if i==j else ' -> '+state_name(levels[j]))
            print(f'alpha={alpha} fa={case}: {name}, h={h[k]:.10e}, t={t[k]:.10e} yr')
        ax.text(.95,.92,rf'$\alpha_0={alpha}$',transform=ax.transAxes,ha='right',va='center',fontsize=14)
        if len(set(winners)) == 1 and panel == 1:
            i,j=winners[0]
            proc=(rf'{state_name(levels[i])}\,\mathrm{{ann.}}' if i==j else
                  rf'{state_name(levels[i])}\to{state_name(levels[j])}')
            ax.text(.95,.80,rf'${proc}$ for all $f_a$',transform=ax.transAxes,ha='right',va='center',fontsize=11)
        else:
            for row,((case,color),(i,j)) in enumerate(zip(SERIES.items(),winners)):
                scale=r'\infty' if case=='inf' else r'10^{'+case.split('e')[1]+r'}\,\mathrm{GeV}'
                proc=(rf'{state_name(levels[i])}\,\mathrm{{ann.}}' if i==j else
                      rf'{state_name(levels[i])}\to{state_name(levels[j])}')
                y=.846-.060*row
                ax.text(.55,y,rf'$f_a={scale}$',transform=ax.transAxes,color=color,fontsize=11.5,va='center')
                ax.text(.805,y,rf'${proc}$',transform=ax.transAxes,color=color,fontsize=11.5,va='center')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(False,which='both')
        for axis,labeled,low,high in [(ax.xaxis,[-7,-4,-1,2,5,9],-7,9),
                                     (ax.yaxis,list(range(-50,-24,5)),-50,-25)]:
            axis.set_major_locator(FixedLocator(10.**np.array(labeled)))
            axis.set_major_formatter(LogFormatterMathtext(labelOnlyBase=False))
            axis.set_minor_locator(FixedLocator(10.**np.array([v for v in range(low,high+1) if v not in labeled])))
            axis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis='both',which='major',direction='in',length=5,width=.85,labelsize=10,pad=4)
        ax.tick_params(axis='both',which='minor',direction='in',length=2.6,width=.65)
    axes[0].set_ylabel('GW strain $h$ at 1 kpc',fontsize=13)
    for ext in ('png','pdf'):
        fig.savefig(HERE/f'dominant_gw_strain_alpha0.3_and_0.75_1kpc.{ext}')
    plt.close(fig)


if __name__=='__main__':
    main()
