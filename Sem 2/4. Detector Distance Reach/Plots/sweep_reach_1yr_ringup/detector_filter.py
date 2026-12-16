"""Calculate one-year, peak-strain/FWHM reach for the stored PBH mass sweep.

Usage: python detector_filter.py DETECTOR_DIRECTORY signal_peaks.csv OUTPUT_DIR

Replicates the 14 curves, bands and SNR=1 normalization in DetectorReach.py.
Adds the requested hard veto: min(above-half duration, one year) must equal or
exceed one amplitude e-fold of the detector's representative component. This
is an analysis selection, including for the mechanical Weber benchmarks used
conservatively across their full bands. Additional *applicable* resonant poles
are tested near resonance (as in DetectorResponse.check_steady_state), and
readout low-pass poles are always tested. Propagation windows and the free-band
levitated-mass damping time are not exponential signal ring-up times. The local
response registry specifies which times are hypothetical component benchmarks.

For censored widths only the observed above-half span contributes. If this
cannot establish passage of the ring-up test, leave the candidate unresolved.
Ranking uses the largest demonstrated peak/FWHM reach, not an extrapolation:
one channel per coupling/family, then a single common alpha per mass among
the ten simulated inputs for that channel. A gap means no eligible signal.
"""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import math
from pathlib import Path
import sys

import numpy as np

YEAR_S = 365.25 * 86400
RHO_STAR = 1.0


def read_candidates(path):
    fields = {'mass_solar', 'alpha', 'h_peak_1kpc', 'f_peak_hz', 't_peak_yr', 'duration_yr'}
    flags = {'left_censored', 'right_censored', 'seed_only', 'peak_at_last', 'samples_above_half'}
    with path.open(newline='') as handle:
        for row in csv.DictReader(handle):
            for key in fields:
                row[key] = float(row[key])
            for key in flags:
                row[key] = int(row[key])
            yield row


def save_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def band(key, gw):
    """Configured bands in DetectorReach.run_sweep and native noise validity."""
    if key in ('mwb_efr', 'mwb_dmr'):
        return 1e2, 1e8
    if key == 'adv_ligo':
        return gw.IFO_DETECTORS[key].f_FSR, 1e11
    if key == 'ligo_data':
        return 10, 1000
    return gw.ALL_DETECTORS[key].frequency_band


def governing_component(profile, frequency, span_s):
    """Return slowest applicable exponential amplitude time, including benchmark."""
    primary = profile.component(profile.representative_component)
    applicable = [primary]
    for component in profile.components:
        if component is primary:
            continue
        if component.kind == 'lowpass':
            applicable.append(component)
        elif component.kind == 'oscillator':
            # As in the registry, the resonant component can matter over the
            # larger of its near-resonance interval and the signal bandwidth.
            near_band = max(5 * component.power_linewidth_hz, 1 / span_s)
            if abs(frequency - component.gw_resonance_hz(frequency)) <= near_band:
                applicable.append(component)
    return max(applicable, key=lambda item: item.amplitude_time_s)


def evaluate(row, key, catalogue):
    det, profile, (low, high), psd_at = catalogue[key]
    width = row['duration_yr']
    censored = bool(row['left_censored'] or row['right_censored'])
    span = min(width, 1.) * YEAR_S
    frequency, strain = row['f_peak_hz'], row['h_peak_1kpc']
    result = dict(coupling=row['coupling'], family=row['kind'], mass_solar=row['mass_solar'],
                  alpha=row['alpha'], channel=row['channel'], detector=key, detector_name=det.name,
                  frequency_hz=frequency, strain_1kpc=strain, peak_years=row['t_peak_yr'],
                  width_years=width, width_censored=int(censored), left_censored=row['left_censored'],
                  right_censored=row['right_censored'], peak_at_last=row['peak_at_last'],
                  observation_s=span, ringup_s=None, ringup_component='', ringup_origin='',
                  model_assumptions=int(profile.has_hypothetical_parameters),
                  psd_hz_inv=None, status='', distance_kpc=None, duration_limited_bound=None)
    if row['seed_only']:
        result['status'] = 'seed_only'
    elif not (math.isfinite(frequency) and low <= frequency <= high):
        result['status'] = 'outside_band'
    elif not (math.isfinite(strain) and strain > 0):
        result['status'] = 'invalid_strain'
    elif not math.isfinite(width) or width < 0:
        result['status'] = 'unknown_duration'
    elif span == 0:
        result['status'] = 'unresolved_width' if censored else 'below_ringup'
    else:
        component = governing_component(profile, frequency, span)
        tau = component.amplitude_time_s
        result.update(ringup_s=tau, ringup_component=component.name, ringup_origin=component.origin)
        psd = psd_at(key, frequency)
        if not (math.isfinite(psd) and psd > 0):
            result['status'] = 'no_valid_psd'
            return result
        result['psd_hz_inv'] = psd
        if span < tau:
            result['status'] = 'unresolved_width' if censored and span < YEAR_S else 'below_ringup'
        else:
            result['distance_kpc'] = strain * math.sqrt(span) / math.sqrt(psd) / RHO_STAR
            result['duration_limited_bound'] = int(censored and span < YEAR_S)
            result['status'] = 'eligible'
    return result


def evaluate_sweep(candidates, gw, output):
    @lru_cache(maxsize=32768)
    def psd_at(key, frequency):
        # Each source uses the spectrum at its own peak frequency.
        return float(gw.detector_noise_psd(key, np.array([frequency]))[0])

    keys = gw.PLOTTED_DETECTOR_KEYS
    catalogue = {key: (gw.ALL_DETECTORS[key], gw.detector_response(key), band(key, gw), psd_at)
                 for key in keys}
    counts = Counter()
    best = {}
    by_source = defaultdict(list)
    by_mass = defaultdict(list)
    for row in candidates:
        group = row['coupling'], row['kind']
        by_source[(*group, row['channel'], row['mass_solar'])].append(row)
        by_mass[group].append(row['mass_solar'])
        for key in keys:
            result = evaluate(row, key, catalogue)
            counts[(*group, key, result['status'])] += 1
            if result['status'] == 'eligible':
                channel_key = (*group, row['channel'])
                if channel_key not in best or result['distance_kpc'] > best[channel_key]['distance_kpc']:
                    best[channel_key] = result

    ranking = []
    reach, selected = [], []
    for group in sorted(by_mass):
        records = [r for key, r in best.items() if key[:2] == group]
        records.sort(key=lambda r: (-r['distance_kpc'], r['channel']))
        if not records:
            raise ValueError(f'No eligible signal anywhere for {group}')
        winner = records[0]
        selected.append(winner)
        ranking.extend(dict(rank=rank, **r) for rank, r in enumerate(records, 1))
        for mass in sorted(set(by_mass[group])):
            source = by_source[(*group, winner['channel'], mass)]
            options = [[evaluate(row, key, catalogue) for key in keys] for row in source]
            # Deterministic, same alpha for every curve at this mass.
            qualified = [(max(r['distance_kpc'] for r in batch if r['status'] == 'eligible'), batch)
                         for batch in options if any(r['status'] == 'eligible' for r in batch)]
            if qualified:
                _, batch = max(qualified, key=lambda pair: (pair[0], -pair[1][0]['alpha']))
                for r in batch:
                    reach.append(dict(**r, alpha_selection='largest_distance_any_detector', all_alpha_statuses=''))
            else:
                # No alpha is selected if none gives a positive eligible reach:
                # retain every curve/mass gap and competing exclusion categories.
                for i, key in enumerate(keys):
                    totals = Counter(batch[i]['status'] for batch in options)
                    blank = dict.fromkeys(options[0][i])
                    blank.update(coupling=group[0], family=group[1], channel=winner['channel'],
                                 mass_solar=mass, detector=key, detector_name=catalogue[key][0].name,
                                 status=next(iter(totals)) if len(totals) == 1 else 'no_eligible_alpha')
                    reach.append(dict(**blank, alpha_selection='no_eligible_alpha',
                                      all_alpha_statuses='|'.join(f'{s}={n}' for s,n in sorted(totals.items()))))

    count_rows = [dict(coupling=c, family=f, detector=k, status=s, count=n)
                  for (c, f, k, s), n in sorted(counts.items())]
    save_csv(output / 'reach.csv', reach)
    save_csv(output / 'channel_ranking.csv', ranking)
    save_csv(output / 'filter_counts.csv', count_rows)
    assert len(reach) == len(by_mass) * 14 * len(keys)
    for winner in selected:
        selected_reach = [r for r in reach if r['status']=='eligible'
                          and (r['coupling'], r['family']) == (winner['coupling'],winner['family'])]
        assert max(r['distance_kpc'] for r in selected_reach) == winner['distance_kpc']
        print(winner['coupling'], winner['family'], winner['channel'],
              winner['detector'], winner['mass_solar'], winner['alpha'], winner['distance_kpc'],
              f"eligible plotted points = {len(selected_reach)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('detector_directory', type=Path)
    parser.add_argument('candidate_csv', type=Path)
    parser.add_argument('output_directory', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.detector_directory.resolve()))
    import GWDetectors as gw
    args.output_directory.mkdir(parents=True, exist_ok=True)
    evaluate_sweep(read_candidates(args.candidate_csv), gw, args.output_directory)


if __name__ == '__main__':
    main()
