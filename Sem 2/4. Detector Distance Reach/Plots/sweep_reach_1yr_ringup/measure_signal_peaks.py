"""Measure GW peaks in the two stored n<=8 mass and alpha sweeps.

python measure_signal_peaks.py "/path/to/Python Simulation" signal_peaks.csv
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
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from numpy.polynomial.chebyshev import chebval
from scipy.signal import find_peaks


def read_tables(folder, manifest, entry):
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
            len(enabled) != 28 or pair_count != 56 or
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


def archive_peaks(path, coupling, alpha, table, sim, all_episodes=False):
    levels, processes, q_lo, q_hi = table
    with np.load(path, allow_pickle=False) as archive:
        if (float(archive['alpha_0']) != alpha or float(archive['fa_GeV']) != float(coupling) or
                not np.array_equal(levels, archive['LEVELS']) or
                str(archive['actual_status']) != 'complete' or
                float(archive['initial_spin']) != .69):
            raise ValueError(f'Unexpected parameters/status in {path}')
        mass = float(archive['mass_solar'])
        time, mass_ratio, logs = (archive[key] for key in ('t_years', 'Mtil', 'ln_eps_all'))
        seed = float(archive['epsilon_seed'])
        f_unit = float(archive['mu_eV']) / (2 * np.pi * sim.HBAR_EV_S)
    x = 2 * (mass_ratio - q_lo) / (q_hi - q_lo) - 1
    if (not np.all(np.isfinite(logs)) or not np.all(np.abs(x) <= 1 + 1.e-10) or
            time[0] != 0 or np.any(np.diff(time) <= 0) or not np.isclose(time[-1], 1e9)):
        raise ValueError(f'Invalid saved grid in {path}')
    seed_log = np.log(seed)
    eligible = logs >= seed_log + np.log1p(-1e-12)
    scale = mass * sim.M_SUN_PLANCK / sim.KPC_PLANCK
    alpha_sq = (alpha * mass_ratio)**2
    label = [''.join(map(str, state)) for state in levels]
    for i, j, coefficients in processes:
        ni, nj = levels[i][0], levels[j][0]
        if i == j:
            omega = 2 * (1 - alpha_sq / (2 * ni**2))
            kind, channel = 'annihilation', label[i]
        else:
            omega = (alpha_sq / 2) * (1 / nj**2 - 1 / ni**2)
            kind, channel = 'transition', f'{label[i]}->{label[j]}'
        rate = chebval(x, coefficients)
        if not np.all(rate > 0) or not np.all(omega > 0):
            raise ValueError(f'Invalid rate or frequency for {channel} in {path}')
        h = scale * np.exp(0.5 * (logs[i] + logs[j])) * np.sqrt(8 * rate / omega)
        both_eligible = eligible[i] & eligible[j]
        for rank, peak in enumerate(peak_indices(h, both_eligible, all_episodes), start=1):
            seed_limit = seed_log + np.log1p(1e-12)
            seed_only = max(logs[i, peak], logs[j, peak]) <= seed_limit
            if rank > 1 and seed_only:
                continue
            peak, left, right, censor_l, censor_r, count = peak_window(time, h, both_eligible, peak)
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


def measure(simulation_dir, rate_inputs, output, all_episodes=False):
    sys.path.insert(0, str(simulation_dir.resolve()))
    import self_interacting_superradiance as sim

    manifest = json.loads((rate_inputs / 'manifest.json').read_text())
    rows = []
    seen = set()
    for entry in manifest['alpha_inputs']:
        alpha = entry['alpha']
        table = read_tables(rate_inputs, manifest, entry)
        for coupling in ('1e18', 'inf'):
            sweep = simulation_dir / 'data' / f'fixed_fa_{coupling}GeV'
            for path in sorted(sweep.glob(f'M_*/alpha_{alpha}_*n8_spin0.69_sweep_end1e9yr_populations.npz')):
                batch = list(archive_peaks(path, coupling, alpha, table, sim, all_episodes))
                key = coupling, alpha, batch[0]['mass_solar']
                if key in seen or len({(r['kind'], r['channel']) for r in batch}) != 84:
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


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('simulation_dir', type=Path)
    parser.add_argument('output_csv', type=Path)
    parser.add_argument('--rate-inputs', type=Path, help='Directory holding manifest.json and alpha_*.txt')
    parser.add_argument('--episodes', action='store_true',
                        help='Also measure separate secondary peaks with at least one level above its seed')
    args = parser.parse_args()
    context = nullcontext(args.rate_inputs) if args.rate_inputs else TemporaryDirectory()
    with context as folder:
        folder = Path(folder)
        if not args.rate_inputs:
            generator = (args.simulation_dir / 'sweep_methods' / 'fixed_fa_1e18_alpha_0.1_to_1.5' /
                         'generate_inputs.py')
            subprocess.run([sys.executable, str(generator), str(args.simulation_dir), str(folder)], check=True)
        measure(args.simulation_dir, folder, args.output_csv, args.episodes)


if __name__ == '__main__':
    main()
