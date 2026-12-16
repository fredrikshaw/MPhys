"""Audit coverage and re-rank the interacting scan on matched completed evolutions.

Pass a new directory containing one CSV/log per worker and the original,
ordered peak CSVs. The full ranker is unchanged. This diagnostic restricts
each side to parameters completed through the requested endpoint on both
sides, and computes a separate envelope for each sampled coupling.
"""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
import math
from pathlib import Path

from pbh_sr.detectors.channel_reach import catalogue, detector_results, read_signals
from pbh_sr.detectors.detector_filter import save_csv
from pbh_sr.paths import RUNS_DIR, DATA_DIR

CONFIG = Path(__file__).resolve().parents[2] / "configs/reach"


def complete(status, end):
    return status == "complete" and math.isclose(end, 1.e9, rel_tol=1.e-8)


def latest_status(files):
    """The older scan repeated selected cells. Read the last record per cell."""
    states = {}
    for path in files:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = int(row["fa"]), int(row["ia"]), int(row["k"])
                states[key] = row["status"], float(row["end"])
    return states


def coverage(folder):
    """Logs cover even simulations that emitted no eligible peak."""
    with (CONFIG / "interacting.csv").open() as f:
        requested = {(int(r["fa"]), int(r["ia"]), int(r["k"])) for r in csv.DictReader(f)}
    history = {}
    for path in sorted(folder.glob("*.log")):
        for line in path.read_text().splitlines():
            fa, ia, k, status, end, count, ratio = line.split()
            key = int(fa), int(ia), int(k)
            if key in history:
                raise ValueError(f"Duplicate cell {key} in {path}")
            history[key] = (status, float(end), int(count), float(ratio))
    if set(history) != requested:
        raise ValueError("The solver logs do not cover exactly the historical grid")
    return history


def envelope(data, detectors, keys, restrict=None):
    """Per-mass or per-decay-constant detector envelope, with gaps retained."""
    best = {}
    for k in keys:
        rows = data.get(k, [])
        if restrict is not None:
            rows = [r for r in rows if (r.fa, r.ia, k) in restrict and complete(r.status, r.end)]
        for detector, signals in detector_results(rows, detectors):
            for distance, r in signals:
                for code in (None, r.fa):
                    if (k, code) not in best or distance > best[k, code][0]:
                        best[k, code] = (float(distance), detector, r)
    return best


def contrast(k, fa, base, revised):
    result = dict(mass_solar=10.**(k/8), selected_fa_GeV=10.**fa if fa else "all")
    for tag, data in [("old", base), ("new", revised)]:
        d, instrument, signal = data.get((k, fa), (None, "", None))
        result.update({tag+"_kpc": d, tag+"_detector": instrument,
                       tag+"_channel": signal.channel if signal else "",
                       tag+"_alpha": signal.ia/100 if signal else None,
                       tag+"_fa_GeV": 10.**signal.fa if signal else None,
                       tag+"_status": signal.status if signal else ""})
    both = result["old_kpc"] and result["new_kpc"]
    result["ratio"] = result["new_kpc"]/result["old_kpc"] if both else None
    return result


def neighbour_check(directory, baseline, output):
    """Compare the neighbours' strongest direct peaks to the corresponding old grid."""
    data = read_signals(sorted(directory.glob("*.csv")), free=False)
    # Use the same filter and compare only with that model's archived best.
    with baseline.open() as stream:
        original = {round(8*math.log10(float(r["mass_solar"]))): r for r in csv.DictReader(stream)}
    candidates = envelope(data, catalogue(), sorted(data))
    records = []
    for k in sorted(data):
        prev = original[k]
        distance = float(prev["max_kpc"] or 0.)
        extra, detector, r = candidates.get((k, None), (0., "", None))
        records.append(dict(mass_solar=10.**(k/8), prior_kpc=distance or None,
                            prior_channel=prev["channel"], prior_alpha=prev["alpha"],
                            extra_kpc=extra or None, extra_detector=detector,
                            extra_channel=r.channel if r else "", extra_alpha=r.ia/100 if r else None,
                            extra_fa_GeV=10.**r.fa if r else None, extra_status=r.status if r else "",
                            expanded_kpc=max(distance, extra) or None,
                            gain=max(distance, extra)/distance if distance else None))
    save_csv(output/"neighbours.csv", records)
    return dict(masses_tested=len(records), improved=sum(r["extra_kpc"] is not None and
                r["extra_kpc"] > (r["prior_kpc"] or 0) for r in records),
                largest=max(records, key=lambda r:r["gain"] or 0, default=None))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scan", required=True, type=Path)
    parser.add_argument("--previous", type=Path, default=RUNS_DIR/"original_reach_peaks"/"interacting")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--neighbours", type=Path,
                        help="Optional directory of new points from --neighbour-of")
    parser.add_argument("--baseline", type=Path,
                        help="best_reach_by_mass.csv from the selected model before refinement")
    args = parser.parse_args()
    previous = sorted(args.previous.glob("*.csv"))
    files = sorted(args.scan.glob("*.csv"))
    history = coverage(args.scan)
    old = latest_status(previous)
    if set(old) != set(history):
        raise ValueError("Previous and current cell selections differ")
    common = {key for key, (s, end, *_) in history.items()
              if complete(s, end) and complete(*old[key])}
    old_rows = read_signals(previous, free=False)
    new_rows = read_signals(files, free=False)
    instruments = catalogue()
    masses = sorted({k for fa, ia, k in history})
    decades = sorted({fa for fa, ia, k in history})
    args.output.mkdir(exist_ok=True, parents=True)
    cells = []
    for (fa, ia, k), (s, end, n, ratio) in sorted(history.items()):
        key = fa, ia, k
        cells.append(dict(mass_solar=10.**(k/8), fa_GeV=10.**fa, alpha=ia/100,
                          old_status=old[key][0], old_end_yr=old[key][1],
                          status=s, end_yr_rounded=end, samples=n,
                          max_bosenova_ratio=ratio, both_complete=int(key in common)))
    save_csv(args.output/"coverage.csv", cells)
    info = dict(cells=len(cells), statuses=dict(Counter(r["status"] for r in cells)),
                common_complete=len(common), peak_bosenova=max(cells, key=lambda r:r["max_bosenova_ratio"]))
    for name, restrict in (("measured", None), ("matched_complete", common)):
        before = envelope(old_rows, instruments, masses, restrict)
        after = envelope(new_rows, instruments, masses, restrict)
        rows = [contrast(k, fa, before, after) for fa in [None, *decades] for k in masses]
        save_csv(args.output/(name+".csv"), rows)
        paired = [r for r in rows if r["selected_fa_GeV"] == "all" and r["ratio"]]
        info[name] = dict(paired_masses=len(paired), improved=sum(r["ratio"] > 1 for r in paired),
                          old_peak=max(paired, key=lambda r:r["old_kpc"], default=None),
                          new_peak=max(paired, key=lambda r:r["new_kpc"], default=None))
    if args.neighbours:
        model = json.loads((args.scan/"scan.json").read_text())["transition_model"]
        source = args.baseline or DATA_DIR/"reference"/"reach"/("interacting-"+model)/"best_reach_by_mass.csv"
        info["neighbours"] = neighbour_check(args.neighbours, source, args.output)
    (args.output/"checks.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    print(args.scan.name, info["statuses"], "matched complete", len(common))


if __name__ == "__main__":
    main()
