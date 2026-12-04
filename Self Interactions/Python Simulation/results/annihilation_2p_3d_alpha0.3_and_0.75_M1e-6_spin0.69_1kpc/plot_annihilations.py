"""Recompute 2p and 3d annihilation strain envelopes at 1 kpc from the saved populations."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
MASS_SOLAR, SPIN, DISTANCE_KPC = 1e-6, .69, 1.
ALPHAS = (.3, .75)
SERIES = [
    (np.inf, r'$f_a=\infty$', '#293754'),
    (1e18, r'$10^{18}$ GeV', '#167E7A'),
    (1e14, r'$10^{14}$ GeV', '#C9693F'),
    (1e10, r'$10^{10}$ GeV', '#96547F'),
]


def annihilation_strain(sim, alpha0, q, log_eps, n, kernel, quadrature):
    """Evaluate the simulation's differential power kernel at the evolving BH mass."""
    theta, weights = quadrature
    power = np.empty_like(q)
    for start in range(0, q.size, 512):
        window = slice(start, start + 512)
        rg = q[window, None]
        differential = kernel(alpha0 * rg, theta, G_N=1., r_g=rg)
        power[window] = np.sum(differential * weights, axis=1)
    omega = 2 * (1 - (alpha0 * q)**2 / (2 * n**2))  # GW angular frequency in units of mu
    rate = power / (2 * alpha0**2 * omega)
    distance_factor = MASS_SOLAR * sim.M_SUN_PLANCK / (DISTANCE_KPC * sim.KPC_PLANCK)
    strain = distance_factor * np.exp(log_eps) * np.sqrt(8 * rate / omega)
    # Independent check against the original scalar rate evaluation.
    for i in {0, int(np.argmax(strain)), len(q)-1}:
        direct = sim.dimensionless_annihilation_rate(n, n-1, alpha0, q[i])
        np.testing.assert_allclose(rate[i], direct, rtol=1e-10, atol=0.)
    return strain


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--simulation-dir', type=Path, default=HERE.parents[1])
    args = parser.parse_args()
    sim_dir = args.simulation_dir.resolve()
    sys.path.insert(0, str(sim_dir))
    import self_interacting_superradiance as sim
    from comparison_gw_quadrature import compressed_angular_quadrature
    from ConvertedFunctions import ann_2p, ann_3d
    from run_storage import run_prefix, artifact

    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
                         'mathtext.fontset':'stix','font.size':12,'axes.labelsize':13,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
                         'axes.linewidth':.8,'lines.solid_capstyle':'round'})
    channels = [('2p', (2,1,1), ann_2p), ('3d', (3,2,2), ann_3d)]
    quadrature = compressed_angular_quadrature()
    for orbital, state, kernel in channels:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.35), sharex=True, sharey=True)
        fig.subplots_adjust(left=.091,right=.983,top=.90,bottom=.25,wspace=.12)
        for ax, alpha0 in zip(axes, ALPHAS):
            ax.set(xscale='log', yscale='log', xlim=(1e-7,1e9), ylim=(1e-50,1e-25),
                   xlabel='time post merger [yr]')
            ax.set_title(rf'$\alpha_0={alpha0}$',loc='left',fontsize=16,pad=8)
            populated = False
            for fa, label, color in SERIES:
                prefix = run_prefix(sim_dir/'data', alpha=alpha0, mass_solar=MASS_SOLAR, fa_gev=fa,
                                    max_n=8, spin=SPIN, tag='transition644to544_1kpc_end1e9yr')
                with np.load(artifact(prefix,'populations.npz'),allow_pickle=False) as run:
                    assert run['actual_status'] == 'complete' and np.isclose(run['actual_end_years'], 1e9)
                    assert run['alpha_0'] == alpha0 and run['mass_solar'] == MASS_SOLAR
                    assert run['initial_spin'] == SPIN and run['fa_GeV'] == fa
                    levels = [tuple(row) for row in run['LEVELS']]
                    logs = run['ln_eps_all'][levels.index(state)]
                    t, q = run['t_years'], run['Mtil']
                    log_seed = np.log(float(run['epsilon_seed']))
                h = annihilation_strain(sim, alpha0, q, logs, state[0], kernel, quadrature)
                eligible = logs >= log_seed + np.log1p(-1e-12)
                populated |= np.any(eligible & (t > 0))
                ax.plot(t[1:], np.where(eligible[1:], h[1:], np.nan), linestyle='solid',
                        lw=3. if np.isinf(fa) else 1.8, color=color, label=label)
                peak = np.argmax(np.where(eligible, h, -np.inf))
                print(f'{orbital}  alpha={alpha0}  fa={fa:g}  h_peak={h[peak]:.8e}  '
                      f't_peak={t[peak]:.8g} yr  seed_only={not np.any(eligible & (t > 0))}')
            if not populated:
                ax.text(.5,.53,'No growth above the one-axion seed',transform=ax.transAxes,
                        ha='center',va='center',fontsize=12,color='#515c69',
                        bbox={'facecolor':'white','edgecolor':'none','pad':3.5})
            ax.xaxis.set_major_locator(FixedLocator(10.**np.array([-7,-4,-1,2,5,9])))
            ax.yaxis.set_major_locator(FixedLocator(10.**np.arange(-50,-24,5)))
            ax.yaxis.set_major_formatter(LogFormatterMathtext(labelOnlyBase=False))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.grid(axis='y',color='#d9dde1',lw=.6)
            ax.set_axisbelow(True)
            ax.tick_params(length=3.5,width=.8)
        axes[0].set_ylabel(rf'{orbital} annihilation strain $h$ at 1 kpc')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,ncols=len(SERIES),loc='lower center',bbox_to_anchor=(.53,.008),
                   frameon=False,fontsize=11.7,columnspacing=2,handlelength=2.35)
        for suffix in ['png','pdf']:
            fig.savefig(HERE/f'strain_annihilation_{orbital}_alpha0.3_and_0.75_1kpc.{suffix}',dpi=205)
        plt.close(fig)


if __name__ == '__main__':
    main()
