"""Build per-alpha rate bundles for the fixed-coupling native sweep.

Usage: python3 rates/native/generate_inputs.py [destination]
The first two rows of each rate bundle use a 1-solar-mass reference. Pass
the run's mass to the solver for the correct seed and units.
"""
from argparse import ArgumentParser
from pathlib import Path
from io import StringIO
import hashlib
import json
from pbh_sr.paths import RATES_DATA
from pbh_sr.rates import multipoles

import numpy as np
from numpy.polynomial.chebyshev import chebfit, chebval

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('outdir', type=Path, nargs='?', default=RATES_DATA / 'native' / 'inputs')
    parser.add_argument('--transition-model', choices=multipoles.MODELS, default='multipole')
    parser.add_argument('--historical', action='store_true',
                        help='Export the previous stimulated-only tables for archive analysis')
    parser.add_argument('--flat-211', action='store_true',
                        help='Reproduce the previous flat-space 211 rates for a controlled comparison')
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument('--reach-grid', action='store_true',
                      help='Prepare input0 to input119 for the publication reach scans')
    grid.add_argument('--alphas', nargs='+', type=float, default=None,
                        help='Generate these initial alpha values in order (default: original 10-point sweep)')
    args = parser.parse_args()
    curvature = not (args.historical or args.flat_211)
    version = 0 if args.historical else (5 if curvature else 4)
    from pbh_sr.evolution import self_interacting_superradiance as sim
    from pbh_sr.rates import ParamCalculator as pc
    from pbh_sr.evolution.comparison_gw_quadrature import use_compressed_gw_quadrature
    out = args.outdir
    out.mkdir(exist_ok=True, parents=True)
    levels = sim._si_level_list(8, True)
    spin = .69
    fa = 1e18
    alphas = np.asarray(args.alphas) if args.alphas is not None else np.linspace(.1, 1.5, 10)
    if args.reach_grid:
        alphas = np.arange(1, 121) / 100.
    if not np.isfinite(alphas).all() or np.any(alphas <= 0) or np.unique(alphas).size != alphas.size:
        parser.error('alphas must be positive, finite and distinct')
    exponents = range(-11, 3)
    si = sim.SelfInteractionRates(levels, 8, fa)
    manifest_path = sim.SI_DATA_DIR / 'channels_nmax_8.json'
    meta = {
        'curvature_211': curvature, 'bundle_version': version,
        'power_coefficient_211': pc.C_211_SCHWARZSCHILD if curvature else None,
        'bose_enhancement': not args.historical, 'spectrum_order': 2 if args.historical else 4, 'fit_spectrum_order': 2,
        'alphas': alphas.tolist(), 'mass_exponents': list(exponents),
        'masses_solar': [10.**exponent for exponent in exponents],
        'fa_GeV': fa, 'spin': spin, 'levels': levels,
        'M_SUN_PLANCK': sim.M_SUN_PLANCK, 'T_PL_S': sim.T_PL_S, 'YEAR_S': sim.YEAR_S,
        'rate_bounds': 'julia', 'SI_reference_spin': .95,
        'n_self_interaction_channels': si.n_channels,
        'n_horizon_channels': int(np.sum(si.is_horizon)),
        'SI_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'reference_headers_mass_solar': 1.,
        'SI_coverage_note': 'Under-grid rates extrapolated as power laws from first two positive points; channels above their grid are zero.',
        'alpha_inputs': []
    }
    # Fit positive Bohr rates once. Apply the instantaneous fine-structure
    # factors analytically in the solver, including zeroes and reversals.
    def leading_ann(n, l, alpha0, q):
        omega = pc.calc_omega_ann(q, alpha0*q, n)
        level = f"{n}{'spdfghik'[l]}"
        return float(pc.calc_annihilation_rate(level, alpha=alpha0*q, omega=omega,
                                               G_N=1., r_g=q, curvature_211=curvature))/alpha0

    body = StringIO()
    for i, (indices,horizon,last) in enumerate(zip(si.indices,si.is_horizon,si.last)):
        print(*indices, int(horizon), last+1, file=body)
        for cell in range(last+1):
            print(si.grid[i,cell], si.log_value[i,cell], si.slope[i,cell], file=body)
    tab_text = body.getvalue()
    ql, qh = (.74 if args.reach_grid else .9), 1.
    # 0.9 is below the initial irreducible mass / M0 (about 0.928); solver
    # must report a failure if accepted physical states leave the fit domain.
    with use_compressed_gw_quadrature(pc):
        pairs = [(i,j) for i,(n,l,_) in enumerate(levels)
                 for j,(n2,l2,_) in enumerate(levels)
                 if n>n2 and multipoles.available(n,l,n2,l2,args.transition_model)]
        active = [sim._check_ann_available(n,l) for n,l,_ in levels]
        if sum(active)!=28 or not pairs or len(levels)!=32:
            raise RuntimeError('Unsupported level and rate basis')
        meta.update(annihilation_indices=np.flatnonzero(active).tolist(),
                    transition_pairs=pairs, transition_model=args.transition_model,
                    transition_table_sha256=hashlib.sha256(multipoles.TABLE.read_bytes()).hexdigest())
        print(f"Transition model {args.transition_model}, {len(pairs)} pairs", flush=True)
        for i,alpha in enumerate(alphas):
            def gw(q):
                ann = [leading_ann(n,l,alpha,q) if yes else 0.
                       for (n,l,_),yes in zip(levels,active)]
                tr = [multipoles.leading_rate(*levels[a][:2], *levels[b][:2], alpha, q, args.transition_model)
                      for a,b in pairs]
                return np.array(ann+tr)

            testx = np.linspace(-1.,1.,129)
            true_rates = np.array([gw(ql+(x+1)*(qh-ql)/2) for x in testx]).T
            positive = np.array(active+[True]*len(pairs))
            if np.any(true_rates[positive] <= 0):
                raise ValueError('Zero GW coefficient in the enabled basis')
            for degree in (16,24,32,48,64):
                nodes = np.cos(np.pi*(np.arange(degree+1)+.5)/(degree+1))
                sampled = np.array([gw(ql+(x+1)*(qh-ql)/2) for x in nodes])
                # Rescale per channel to preserve accuracy across orders of magnitude.
                scales = np.max(sampled,axis=0)
                scales[~positive]=1.
                fit = chebfit(nodes,sampled/scales,degree)*scales
                test_rates = chebval(testx,fit)
                if not np.isfinite(test_rates).all():
                    raise FloatingPointError('Non-finite GW fit')
                rel = np.abs(test_rates[positive]/true_rates[positive]-1)
                if np.max(rel)<1.e-8 and np.all(test_rates[~positive]==0):
                    break
            else:
                raise ArithmeticError(f'Failed to fit GW coefficients at alpha={alpha}, err={np.max(rel):g}')
            dest = out / (f'input{i}' if args.reach_grid else f'alpha_{i:02d}.txt')
            tmp = dest.with_suffix('.tmp')
            with tmp.open('w') as f:
                def emit(*args):
                    print(*args,file=f)
                emit(1., spin, float(version), sim.M_SUN_PLANCK*sim.T_PL_S/(alpha*sim.YEAR_S), fa)
                emit(*[np.log(sim.resolve_initial_seed(M_BH_solar=1.)[0])]*len(levels))
                emit(len(levels),len(pairs),si.n_channels,degree,ql,qh)
                for n,l,m in levels:
                    emit(n,l,m,sim._sr_C(n,l))
                for a,b in pairs:
                    emit(a,b)
                for coefficients in fit.T:
                    emit(*coefficients)
                if not args.historical:
                    emit(*(multipoles.octupole_weight(*levels[a][:2], *levels[b][:2],
                                                       args.transition_model) for a,b in pairs))
                f.write(tab_text)
            tmp.replace(dest)
            below = np.log(alpha)<si.grid[:,0]
            above = np.log(alpha)>si.grid[si.row,si.last]
            count = [int(sum(below)), int(sum(above))]
            meta['alpha_inputs'].append(dict(
                index=i,alpha=float(alpha),input_file=dest.name,
                input_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                q_min=ql, q_max=qh, GW_chebyshev_degree=degree,
                GW_max_rel_error_at_129_validation_nodes=float(np.max(rel)),
                GW_smallest_positive_validated=float(true_rates[positive].min()),
                SI_below_grid_at_start=count[0], SI_above_grid_at_start=count[1],
                SI_inside_grid_at_start=int(si.n_channels-sum(count)),
                initially_superradiant_indices=[k for k,(n,l,m) in enumerate(levels)
                                               if (m*spin/(2*sim.rhat_plus(spin))-alpha
                                                   if args.historical else
                                                   sim.sr_margin(alpha,spin,m,n=n,l=l))>0]))
            print(f'{i} {alpha:.12g} {dest.name} degree {degree}, max GW error {np.max(rel):g}, SI below / above grid {count}', flush=True)
    tmp = out / 'manifest.tmp'
    tmp.write_text(json.dumps(meta,indent=2)+'\n')
    tmp.replace(out/'manifest.json')

if __name__ == '__main__':
    main()
