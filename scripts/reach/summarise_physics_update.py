"""Rank a physics-update scan, preserving censoring and per-cell coverage.

Use an existing peak scan directory. Complete runs and explicitly marked
partial windows are never treated as interchangeable. Numerical failures
are omitted from both the measured and completed-only comparison.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from pbh_sr.detectors.channel_reach import read_signals, rank
from pbh_sr.detectors.detector_filter import save_csv
from pbh_sr.paths import DATA_DIR

BURSTS = {"persistent_burst_train", "repeated_bursts", "multilevel_rebounds", "resolved_oscillations"}
LIMITS = {"stiff_progress_limit", "wall_time_limit", "step_budget", "sample_budget"}


def read_coverage(folder):
    records = {}
    for path in sorted(folder.glob("*.jobs")):
        logfile = path.with_suffix(".log")
        jobs = path.read_text().splitlines()
        statuses = logfile.read_text().splitlines()
        for job, line in zip(jobs, statuses, strict=True):
            ia, fa, k, _, seconds = job.split()
            f, a, m, status, end, samples, ratio = line.split()
            key = (int(fa), int(ia), int(k))
            if (f, a, m) != (fa, ia, k) or key in records:
                raise ValueError(f"Invalid job mapping {key} in {path}")
            records[key] = dict(mass_solar=10.**(int(k)/8), alpha=int(ia)/100,
                                fa_GeV=10.**int(fa) if int(fa) else "inf", status=status,
                                end_years_rounded=float(end), samples=int(samples),
                                wall_limit_s=float(seconds), max_bosenova_ratio=float(ratio))
    if not records:
        raise ValueError("No jobs found")
    return records


def summarise(folder, dest):
    settings = json.loads((folder/"scan.json").read_text())
    free = settings["case"] == "free"
    history = read_coverage(folder)
    if settings.get("spectrum_order") != 4 or settings.get("bose_enhancement") is not True:
        raise ValueError("Expected a fourth-order Bose-enhanced scan")
    if len(history) != settings["cells"]:
        raise ValueError("Incomplete scan")
    if any(r["max_bosenova_ratio"] > 1.00001 and r["status"] != "bosenova_threshold"
           for r in history.values()):
        raise ValueError("Unexpected crossing of the bosenova threshold. Inspect the integration logs.")
    # Same selection as the corresponding previous case. The previous
    # interacting scan admitted resolved peaks before progress/time stops.
    statuses = BURSTS | {"complete"}
    if not free:
        statuses |= LIMITS
    signals = read_signals(sorted(folder.glob("*.csv")), free=free, include_burst_peaks=True)
    measured = {k: [] for _, _, k in history}
    complete = {k: [] for k in measured}
    for k, rows in signals.items():
        for r in rows:
            cell = history[(0 if free else r.fa, r.ia, k)]
            if r.status != cell["status"]:
                raise ValueError("Inconsistent peak and trajectory status")
            if r.status in statuses:
                measured[k].append(r)
            if r.status == "complete" and math.isclose(r.end, 1.e9, rel_tol=1.e-8):
                complete[k].append(r)
    dest.mkdir(exist_ok=True, parents=True)
    save_csv(dest/"coverage.csv", [history[k] for k in sorted(history)])
    settings["statuses"] = dict(Counter(v["status"] for v in history.values()))
    settings["max_bosenova_ratio"] = max(v["max_bosenova_ratio"] for v in history.values())
    (dest/"coverage.json").write_text(json.dumps(settings, indent=2)+"\n")
    selections = [(measured, dest), (complete, dest/"complete")]
    if not free:
        # Leave the principal scan untouched. These initial-alpha cuts
        # avoid the sharp upper edge of the two lowest scattering tables.
        # They do not guarantee support for every one of the 2,934 rates.
        limited = {k: [r for r in group if 4 <= r.ia <= 35]
                   for k, group in measured.items()}
        selections.append((limited, dest/"alpha_004_to_035"))
    for dataset, target in selections:
        edges, best, sources = rank(dataset, free=free, reference=DATA_DIR/"reference/reach/fixed_channel/band_edges.csv")
        target.mkdir(exist_ok=True, parents=True)
        save_csv(target/"band_edges.csv", edges)
        save_csv(target/"best_reach_by_mass.csv", best)
        if sources:
            save_csv(target/"edge_sources.csv", sources)
        print(target, settings["statuses"], max((r["max_kpc"] or 0.) for r in best))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summarise(args.scan, args.output_dir)
