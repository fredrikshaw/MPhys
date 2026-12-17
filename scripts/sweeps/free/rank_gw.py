import csv
import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from pbh_sr.evolution import self_interacting_superradiance as sim
from pbh_sr.evolution.native_grid import bundle_model, sweep_tag, physics
from pbh_sr.storage.run_storage import number


def rank_all(root, out_path, inputs):
    meta = json.loads((inputs/'manifest.json').read_text())
    model = bundle_model(meta)
    best = {}
    checked = set()
    for config in meta['alpha_inputs']:
        alpha = config['alpha']
        path = inputs/config['input_file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == config['input_sha256']
        with path.open() as stream:
            next(stream)
            next(stream)
            n, p, _, _, lo, hi = map(float, next(stream).split())
            n, p = int(n), int(p)
            levels = [tuple(map(int, next(stream).split()[:3])) for _ in range(n)]
            pairs = [tuple(map(int, next(stream).split())) for _ in range(p)]
            coefs = np.array([list(map(float, next(stream).split())) for _ in range(n+p)])
        assert len(meta['annihilation_indices']) == 28 and len(pairs) == p
        assert [list(pair) for pair in pairs] == meta['transition_pairs']
        for archive in sorted(root.glob(f'M_*/alpha_{number(alpha)}_*_{sweep_tag(model, **physics(meta))}_populations.npz')):
            with np.load(archive, allow_pickle=False) as arr:
                assert str(arr.get('transition_model', 'legacy')) == model and physics(arr)==physics(meta)
                assert str(arr.get('input_sha256', config['input_sha256'])) == config['input_sha256']
                assert float(arr['alpha_0']) == alpha and np.isinf(arr['fa_GeV'])
                assert np.array_equal(arr['LEVELS'], levels)
                logs, q, t = arr['ln_eps_all'], arr['Mtil'], arr['t_years']
                seed, mass, mu = map(float, (arr['epsilon_seed'], arr['mass_solar'], arr['mu_eV']))
            assert (alpha,mass) not in checked
            checked.add((alpha,mass))
            x = 2*(q-lo)/(hi-lo)-1
            assert abs(x).max()<1+1e-10
            a2 = (alpha*q)**2
            good = logs >= np.log(seed)+np.log1p(-1e-12)
            scale = mass*sim.M_SUN_PLANCK/sim.KPC_PLANCK
            one = (mass*sim.M_SUN_PLANCK)**-2 if physics(meta)["bose_enhancement"] else 0.
            for k,(i,j) in enumerate([(i,i) for i in range(n)]+pairs):
                tr = i != j
                if not tr and i not in meta['annihilation_indices']:
                    continue
                ni,li,mi = levels[i]
                nj,lj,mj = levels[j]
                w = a2/2*(1/nj**2-1/ni**2) if tr else 2*(1-a2/(2*ni**2))
                rates = np.polynomial.chebyshev.chebval(x, coefs[k])
                assert rates.min()>0 and w.min()>0
                source = np.exp(logs[i]) * (np.exp(logs[j]) + (one if tr else 0.))
                h = np.where(good[i]&good[j], scale*np.sqrt(source)*np.sqrt(8*rates/w), -1)
                z = h.argmax()
                key = mass,tr
                if key in best and best[key]['h_peak']>=h[z]:
                    continue
                direct = (sim.dimensionless_transition_rate(ni,li,nj,lj,alpha,q[z],model=model) if tr
                          else sim.dimensionless_annihilation_rate(ni,li,alpha,q[z]))
                h_direct = scale*np.sqrt(source[z])*np.sqrt(8*direct/w[z])
                chan = ''.join(map(str,levels[i]))
                if tr:
                    chan += '->' + ''.join(map(str,levels[j]))
                best[key] = dict(mass_solar=mass, type='transition' if tr else 'annihilation', channel=chan,
                                 alpha_0=alpha,h_peak=h[z],t_peak_years=t[z],
                                 f_peak_Hz=w[z]*mu/(2*np.pi*sim.HBAR_EV_S),
                                 rel_error_direct=abs(h_direct/h[z]-1),source_distance_kpc=1,
                                 t_end_years=t[-1])
    assert len(checked)==140, len(checked)
    assert len(best)==28
    print(f"maximum relative difference to direct rates {max(r['rel_error_direct'] for r in best.values()):.3g}")
    assert max(r['rel_error_direct'] for r in best.values()) < 1e-8
    rows=[best[key] for key in sorted(best)]
    with out_path.open('w') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for mass in sorted({key[0] for key in best}):
        a,t=(best[mass,k] for k in (False,True))
        print(f"{mass:.0e} | {a['channel']} | {a['alpha_0']:.4f} | {a['h_peak']:.4e} | {t['channel']} | {t['alpha_0']:.4f} | {t['h_peak']:.4e}")


if __name__=='__main__':
    parser = ArgumentParser(description="Rank the 140 free-field runs at 1 kpc.")
    parser.add_argument('root', type=Path, help="Run root or its fixed_fa_infGeV subdirectory")
    parser.add_argument('output', type=Path, help="Output CSV")
    parser.add_argument('inputs', type=Path, help="Generated input bundles")
    args = parser.parse_args()
    root = args.root / 'fixed_fa_infGeV'
    rank_all(root if root.is_dir() else args.root, args.output, args.inputs)
