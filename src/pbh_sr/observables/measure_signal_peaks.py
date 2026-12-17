"""Measure GW peaks in the two stored n<=8 mass and alpha sweeps.

python -m pbh_sr.observables.measure_signal_peaks signal_peaks.csv
Supply --rate-inputs DIR to reuse the sweep generator's existing verified tables.
Without that option the tables are regenerated in a temporary folder.
Use --episodes to include distinct half-amplitude-separated secondary bursts.
"""
from argparse import ArgumentParser
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path
from pbh_sr.evolution.native_grid import bundle_model, sweep_tag, physics
from pbh_sr.rates import spectrum, multipoles
from pbh_sr.rates.multipoles import MODELS
from pbh_sr.evolution.transition_terms import transition_strain
from pbh_sr.paths import PROJECT_ROOT, RUNS_DIR
from pbh_sr.storage.run_storage import run_prefix, artifact
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from numpy.polynomial.chebyshev import chebval
from scipy.signal import find_peaks


def read_tables(folder, manifest, entry):
    bundle_model(manifest)
    path = folder / entry['input_file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry['input_sha256']:
        raise ValueError(f'Rate bundle checksum mismatch for {path}')
    with path.open() as handle:
        next(handle)
        next(handle)
        count, pair_count, _, degree, q_lo, q_hi = map(float, next(handle).split())
        count, pair_count = int(count), int(pair_count)
        levels = [tuple(map(int, next(handle).split()[:3])) for _ in range(count)]
        pairs = [tuple(map(int, next(handle).split())) for _ in range(pair_count)]
        coefficients = np.asarray([list(map(float, next(handle).split()))
                                   for _ in range(count + pair_count)])
    enabled = manifest['annihilation_indices']
    if (levels != list(map(tuple, manifest['levels'])) or
            pairs != list(map(tuple, manifest['transition_pairs'])) or
            len(enabled) != 28 or len(set(enabled)) != 28 or
            coefficients.shape != (count + pair_count, int(degree) + 1)):
        raise ValueError(f'Unexpected GW process basis in {path}')
    processes = [(i, i, coefficients[i]) for i in enabled]
    processes += [(i, j, coefficients[count + k]) for k, (i, j) in enumerate(pairs)]
    return levels, processes, q_lo, q_hi


def crossing(time, strain, index, outside, half):
    """Linear time interpolation to the half-strain crossing."""
    fraction = (half - strain[index]) / (strain[outside] - strain[index])
    return float(time[index] + fraction * (time[outside] - time[index]))


def peak_indices(strain, eligible, all_episodes):
    """Strongest peak and optionally half-height-separated secondary peaks.

    A sample below the N >= 1 cutoff disconnects adjacent time intervals. Padding
    lets endpoint peaks compete using only their observed half-width.
    """
    values = np.where(eligible, strain, -1.0)
    strongest = int(np.argmax(values))
    yield strongest
    if not all_episodes:
        return
    padded = np.pad(values, 1, constant_values=-1.0)
    indices, _ = find_peaks(padded, prominence=(np.maximum(padded, 0) / 2, None))
    chosen = [strongest]
    for i in sorted(indices - 1, key=lambda i: -values[i]):
        if i == strongest or not eligible[i]:
            continue
        # Prominence treats distinct peaks of exactly equal height as peers.
        # Merge equal-height maxima in the same half-height component too.
        if any(np.all(values[min(i, j):max(i, j)+1] >= values[i] / 2) for j in chosen):
            continue
        chosen.append(i)
        yield int(i)


def peak_window(time, strain, eligible, peak):
    """Contiguous FWHM around the selected sampled peak.

    At the edge of the history or an N>=1 interval, only the duration directly
    established by the archived samples is used.
    """
    if not eligible[peak]:
        raise ValueError('No eligible sample, including the initial one-axion seed')
    half = strain[peak] / 2
    below = (strain < half) | ~eligible
    below_left = np.flatnonzero(below[:peak])
    below_right = np.flatnonzero(below[peak + 1:])
    first = int(below_left[-1] + 1) if below_left.size else 0
    last = int(peak + below_right[0]) if below_right.size else len(time) - 1
    left_censored = first == 0 or not eligible[first - 1]
    right_censored = last == len(time) - 1 or not eligible[last + 1]
    left = float(time[first]) if left_censored else crossing(time, strain, first, first - 1, half)
    right = float(time[last]) if right_censored else crossing(time, strain, last, last + 1, half)
    return peak, left, right, left_censored, right_censored, last - first + 1


def archive_peaks(path, coupling, alpha, table, sim, all_episodes=False, *,
                  transition_model='legacy', input_sha256=None, options=None):
    levels, processes, q_lo, q_hi = table
    with np.load(path, allow_pickle=False) as archive:
        if str(archive.get('transition_model', 'legacy')) != transition_model:
            raise ValueError(f'Transition model mismatch for {path}')
        if input_sha256 is not None and 'input_sha256' in archive and str(archive['input_sha256']) != input_sha256:
            raise ValueError(f'Population and rate bundle hashes differ for {path}')
        if (float(archive['alpha_0']) != alpha or float(archive['fa_GeV']) != float(coupling) or
                not np.array_equal(levels, archive['LEVELS']) or
                str(archive['actual_status']) != 'complete' or
                float(archive['initial_spin']) != .69):
            raise ValueError(f'Unexpected parameters/status in {path}')
        archived = physics(archive)
        if options is not None and archived != options:
            raise ValueError(f'Physics mismatch for {path}')
        mass = float(archive['mass_solar'])
        time, mass_ratio, logs = (archive[key] for key in ('t_years', 'Mtil', 'ln_eps_all'))
        seed = float(archive['epsilon_seed'])
        f_unit = float(archive['mu_eV']) / (2 * np.pi * sim.HBAR_EV_S)
    x = 2 * (mass_ratio - q_lo) / (q_hi - q_lo) - 1
    if (not np.all(np.isfinite(logs)) or not np.all(np.abs(x) <= 1 + 1.e-10) or
            time[0] != 0 or np.any(np.diff(time) <= 0) or not np.isclose(time[-1], 1e9)):
        raise ValueError(f'Invalid saved grid in {path}')
    one = (mass*sim.M_SUN_PLANCK)**-2 if archived["bose_enhancement"] else 0.
    seed_log = np.log(seed)
    eligible = logs >= seed_log + np.log1p(-1e-12)
    scale = mass * sim.M_SUN_PLANCK / sim.KPC_PLANCK
    instant = alpha*mass_ratio
    order = archived["spectrum_order"]
    label = [''.join(map(str, state)) for state in levels]
    for i, j, coefficients in processes:
        ni, li, _ = levels[i]
        nj, lj, _ = levels[j]
        rate = chebval(x, coefficients)
        if np.any(rate <= 0) or not np.all(np.isfinite(rate)):
            raise ValueError(f'Invalid base rate in {path}')
        if i == j:
            omega = 2*spectrum.energy(ni, li, instant, order)
            kind, channel = 'annihilation', label[i]
            if order == 4:
                rate *= spectrum.energy(ni, li, instant, 2) / (omega/2.)
        else:
            omega = abs(spectrum.gap(ni, li, nj, lj, instant, order))
            kind = 'transition'
            if order == 4:
                rate *= multipoles.phase_correction(ni, li, nj, lj, instant, transition_model)
        if np.any(omega < 0) or not np.all(np.isfinite(omega)):
            raise ValueError(f'Invalid line frequency in {path}')
        h = scale * transition_strain(np.exp(logs[i]), np.exp(logs[j]), rate, omega, one if i != j else 0.)
        both_eligible = eligible[i] & eligible[j]
        for rank, peak in enumerate(peak_indices(h, both_eligible, all_episodes), start=1):
            seed_limit = seed_log + np.log1p(1e-12)
            seed_only = max(logs[i, peak], logs[j, peak]) <= seed_limit
            if rank > 1 and seed_only:
                continue
            peak, left, right, censor_l, censor_r, count = peak_window(time, h, both_eligible, peak)
            if i != j:
                channel = f"{label[j]}->{label[i]}" if rate[peak] < 0 else f"{label[i]}->{label[j]}"
            row = dict(coupling=coupling, mass_solar=mass, alpha=alpha, kind=kind, channel=channel,
                       h_peak_1kpc=float(h[peak]), f_peak_hz=float(omega[peak] * f_unit),
                       t_peak_yr=float(time[peak]), duration_yr=float(right - left),
                       t_half_left_yr=left, t_half_right_yr=right,
                       left_censored=int(censor_l), right_censored=int(censor_r),
                       seed_only=int(seed_only), peak_at_last=int(peak == len(time) - 1),
                       samples_above_half=count)
            if all_episodes:
                row.update(episode_rank=rank, both_grown=int(min(logs[i, peak], logs[j, peak]) > seed_limit))
            yield row


def measure(runs_dir, rate_inputs, output, all_episodes=False):
    from pbh_sr.evolution import self_interacting_superradiance as sim

    manifest = json.loads((rate_inputs / 'manifest.json').read_text())
    model = bundle_model(manifest)
    rows = []
    seen = set()
    for entry in manifest['alpha_inputs']:
        alpha = entry['alpha']
        table = read_tables(rate_inputs, manifest, entry)
        for coupling in ('1e18', 'inf'):
            for mass in manifest['masses_solar']:
                prefix = run_prefix(runs_dir, alpha=alpha, mass_solar=mass, fa_gev=float(coupling),
                                    model='fixed', max_n=8, spin=.69, tag=sweep_tag(model, **physics(manifest)))
                path = artifact(prefix, 'populations.npz')
                batch = list(archive_peaks(path, coupling, alpha, table, sim, all_episodes,
                                           transition_model=model, input_sha256=entry['input_sha256'], options=physics(manifest)))
                key = coupling, alpha, batch[0]['mass_solar']
                if key in seen or len({(r['kind'], r['channel']) for r in batch}) != len(table[1]):
                    raise ValueError(f'Duplicate archive or incomplete process set in {path}')
                seen.add(key)
                rows.extend(batch)
    expected = {(c, a, m) for c in ('1e18','inf') for a in manifest['alphas']
                for m in manifest['masses_solar']}
    if len(expected) != 280 or seen != expected:
        raise ValueError(f'Archive inventory mismatch: missing {expected-seen}, unexpected {seen-expected}')
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} emission peaks in {len(seen)} datasets')
    for coupling in ('1e18','inf'):
        for kind in ('annihilation','transition'):
            group = [r for r in rows if r['coupling'] == coupling and r['kind'] == kind]
            live = [r for r in group if not r['seed_only']]
            print(coupling, kind, len(group), 'total,',len(live), 'non-seed,',
                  sum(r['left_censored'] or r['right_censored'] for r in live),'non-seed lower bounds')


def regeneration_options(root, model=None, historical=False, flat_211=False):
    """Prefer the newest available sweep without changing an old archive's rates."""
    names = [p.name for p in root.glob('fixed_fa_*GeV/M_*/*_sweep_end1e9yr*_populations.npz')]
    models = (model,) if model else MODELS
    # Historical tables are always flat. An explicit --flat-211 alone selects
    # the previous fourth-order spectrum with Bose enhancement.
    variants = [(True, True, []), (True, False, ['--flat-211']), (False, False, ['--historical'])]
    if historical:
        variants = variants[2:]
    elif flat_211:
        variants = variants[1:2]
    for bose, curved, flags in variants:
        for candidate in models:
            tag = sweep_tag(candidate, bose_enhancement=bose,
                            spectrum_order=4 if bose else 2, curvature_211=curved)
            if any(name.endswith(f'_{tag}_populations.npz') for name in names):
                return candidate, flags
    return models[0], variants[0][2]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--runs-dir', type=Path, default=RUNS_DIR)
    parser.add_argument('output_csv', type=Path)
    parser.add_argument('--transition-model', choices=MODELS,
                        help='GW model for regenerated bundles. Defaults to multipole for new runs and legacy for older archives.')
    parser.add_argument('--rate-inputs', type=Path, help='Directory holding manifest.json and alpha_*.txt')
    parser.add_argument('--historical', action='store_true',
                        help='Regenerate pre-Bose rate tables for the original sweep archives')
    parser.add_argument('--flat-211', action='store_true',
                        help='Select fourth-order sweeps with the previous flat-space 211 rate')
    parser.add_argument('--episodes', action='store_true',
                        help='Also measure separate secondary peaks with at least one level above its seed')
    args = parser.parse_args()
    context = nullcontext(args.rate_inputs) if args.rate_inputs else TemporaryDirectory()
    with context as folder:
        folder = Path(folder)
        if not args.rate_inputs:
            generator = PROJECT_ROOT / 'rates' / 'native' / 'generate_inputs.py'
            model, flags = regeneration_options(args.runs_dir, args.transition_model,
                                                args.historical, args.flat_211)
            subprocess.run([sys.executable, str(generator), str(folder),
                            '--transition-model', model, *flags], check=True)
        else:
            manifest = json.loads((folder / 'manifest.json').read_text())
            if args.transition_model and args.transition_model != bundle_model(manifest):
                parser.error('--transition-model disagrees with --rate-inputs')
            if args.flat_211 and physics(manifest)['curvature_211']:
                parser.error('--flat-211 disagrees with --rate-inputs')
            if args.historical and physics(manifest) != physics({}):
                parser.error('--historical disagrees with --rate-inputs')
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        measure(args.runs_dir, folder, args.output_csv, args.episodes)


if __name__ == '__main__':
    main()
