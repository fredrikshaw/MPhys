"""Rank directly simulated channels for the SNR 8 publication figures."""
import csv
from collections import defaultdict
import math
from typing import NamedTuple

import numpy as np

from pbh_sr.detectors import GWDetectors as gw
from pbh_sr.detectors.detector_filter import YEAR_S, RHO_STAR, band, evaluate, governing_component
from pbh_sr.plotting.plot_detector_reaches import styles


SNR = 8.0


class Signal(NamedTuple):
    """One peak from the native scan. fa, ia, k encode log10(fa/GeV), 100 alpha, 8 log10(M/Msun)."""
    fa: float
    ia: int
    k: int
    channel: str
    h: float
    f: float
    width: float
    peak: float
    lc: int
    rc: int
    last: int
    count: int
    status: str
    end: float

    def resolved(self):
        # A one-sided lower bound is usable only when the one-year cap is established.
        return (self.h > 0 and self.width > 0 and self.peak > 0 and not self.last
                and not (self.lc and self.rc) and (not (self.lc or self.rc) or self.width >= 1)
                and all(map(math.isfinite, (self.h, self.f, self.width, self.peak))))

    def as_peak(self):
        return dict(coupling="inf" if math.isinf(self.fa) else f"1e{self.fa}",
                    mass_solar=10.**(self.k/8), alpha=self.ia/100,
                    kind="transition" if "->" in self.channel else "annihilation",
                    channel=self.channel, h_peak_1kpc=self.h, f_peak_hz=self.f,
                    t_peak_yr=self.peak, duration_yr=self.width, left_censored=self.lc,
                    right_censored=self.rc, seed_only=0, peak_at_last=self.last,
                    samples_above_half=self.count, run_status=self.status, end_yr=self.end)


def read_signals(paths, *, free, include_burst_peaks=False):
    """Read direct peaks. Burst stops are opt-in for the free scan.

    Numerical failures never qualify as free-field burst stops. In either
    mode, Signal.resolved still checks both peak time and half-height width.
    Later CSVs supersede earlier peaks for a given parameter set and channel.
    """
    latest = {}
    for path in paths:
        with path.open(newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, None)
            if not header:  # an idle worker can produce an empty file
                continue
            if tuple(header) != Signal._fields:
                raise ValueError(f"Expected native peak columns {Signal._fields} in {path}")
            for fields in reader:
                try:
                    fa = math.inf if fields[0] == "inf" else int(fields[0])
                    r = Signal(fa, int(fields[1]), int(fields[2]), fields[3], *map(float, fields[4:8]),
                               *map(int, fields[8:12]), fields[12], float(fields[13]))
                except (IndexError, TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid peak at {path}:{reader.line_num}") from exc
                if len(fields) != len(header) or math.isinf(fa) != free:
                    raise ValueError(f"Unexpected columns or coupling at {path}:{reader.line_num}")
                burst = r.status in {"repeated_bursts", "persistent_burst_train",
                                     "multilevel_rebounds", "resolved_oscillations"}
                if free and r.status != "complete" and not (include_burst_peaks and burst):
                    continue
                latest[fa, r.ia, r.k, r.channel] = r
    by_mass = defaultdict(list)
    for r in latest.values():
        rows = by_mass[r.k]
        if r.resolved():
            rows.append(r)
    if not by_mass:
        raise ValueError("No usable runs found in the supplied peak files")
    return by_mass


def catalogue():
    """Use only the detectors in the published channel comparison."""
    def psd(key, frequency):
        return float(gw.detector_noise_psd(key, np.array([frequency]))[0])

    return {key: (gw.ALL_DETECTORS[key], gw.detector_response(key), band(key, gw), psd)
            for key in styles if key not in {"adv_ligo", "ligo_data", "mwb_efr", "mwb_dmr"}}


def detector_results(rows, detectors):
    """Order by reach, using each source's own peak frequency and actual half-width."""
    frequency = np.array([r.f for r in rows])
    span = np.array([min(r.width, 1.)*YEAR_S for r in rows])
    strain = np.array([r.h for r in rows])
    for key, (_, profile, (low, high), _) in detectors.items():
        inside = np.flatnonzero((frequency >= low) & (frequency <= high))
        indices = np.array([i for i in inside if span[i] >=
                            governing_component(profile, frequency[i], span[i]).amplitude_time_s], int)
        if not indices.size:
            yield key, []
            continue
        noise = gw.detector_noise_psd(key, frequency[indices])
        reach = strain[indices]*np.sqrt(span[indices]/noise)/SNR
        yield key, sorted((d, rows[i]) for d, i in zip(reach, indices) if d > 0 and np.isfinite(d))


def edge_fields(pair, key, detectors, free, sources):
    """Keep the original two CSV schemas and check both extrema against the scalar filter."""
    fields = dict(kpc=None)
    if not free:
        fields["fa_GeV"] = None
    fields.update(alpha=None, h_peak=None, frequency_hz=None, duration_yr=None, peak_yr=None)
    if free:
        fields.update(observation_s=None, ringup_s=None, censored=None)
    else:
        fields.update(status="", end_yr=None)
    if pair:
        distance, r = pair
        peak = r.as_peak()
        check = evaluate(peak, key, detectors)
        if check["status"] != "eligible" or not math.isclose(
                check["distance_kpc"]*RHO_STAR/SNR, distance, rel_tol=1e-10):
            raise ValueError(f"Inconsistent detector response for {key} and {r}")
        sources[r.k, r.ia, r.fa, r.channel] = peak
        fields.update(kpc=distance, alpha=r.ia/100, h_peak=r.h, frequency_hz=r.f,
                      duration_yr=r.width, peak_yr=r.peak)
        if free:
            fields.update(observation_s=check["observation_s"], ringup_s=check["ringup_s"],
                          censored=check["width_censored"])
        else:
            fields.update(fa_GeV=10.**r.fa, status=r.status, end_yr=r.end)
    return fields


def rank(by_mass, *, free, reference):
    """Maximise reach over channels, then minimise over eligible parameters of that channel."""
    detectors = catalogue()
    edges, summary, sources = [], [], {}
    prior = {}
    if not free:
        with reference.open(newline="") as stream:
            for row in csv.DictReader(stream):
                k = round(8*math.log10(float(row["mass_solar"])))
                if row["max_kpc"]:
                    prior[k, row["detector"]] = float(row["max_kpc"])
    for k, rows in sorted(by_mass.items()):
        mass = 10.**(k/8)
        winners, previous = [], []
        for key, candidates in detector_results(rows, detectors):
            channel = candidates[-1][1].channel if candidates else ""
            active = [pair for pair in candidates if pair[1].channel == channel]
            record = dict(mass_solar=mass, detector=key, channel=channel,
                          eligible_channels=len({r.channel for _, r in candidates}))
            record["eligible_alphas" if free else "eligible_pairs"] = len(active)
            if active:
                winners.append((active[-1][0], key, active[-1][1]))
            for name, index in (("min", 0), ("max", -1)):
                fields = edge_fields(active[index] if active else None, key, detectors, free, sources)
                record.update({f"{name}_{field}": value for field, value in fields.items()})
            if not free:
                ref = prior.get((k, key))
                if ref:
                    previous.append((ref, key))
                record.update(previous_422_max_kpc=ref,
                              reach_ratio=record["max_kpc"]/ref if active and ref else None)
            edges.append(record)
        best, detector, r = max(winners, default=(None, "", None))
        result = dict(mass_solar=mass, detector=detector, channel=r.channel if r else "", max_kpc=best)
        if free:
            result.update(alpha=r.ia/100 if r else None, fa_GeV="inf", frequency_hz=r.f if r else None,
                          h_peak_1kpc=r.h if r else None, duration_yr=r.width if r else None)
        else:
            ref, key = max(previous, default=(None, ""))
            result.update(fa_GeV=10.**r.fa if r else None, alpha=r.ia/100 if r else None,
                          run_status=r.status if r else "", previous_detector=key,
                          previous_422_max_kpc=ref, reach_ratio=best/ref if best and ref else None)
        summary.append(result)
    return edges, summary, list(sources.values())
