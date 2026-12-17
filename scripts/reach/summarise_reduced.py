"""Rank the interacting reach runs and audit the dependence on rate coverage.

Reads native job streams in mass-sized chunks to keep memory independent of
the full scan size. The catalogue, ring-up and connected half-height filters
are shared with summarise_physics_update.py.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from pbh_sr.detectors.channel_reach import rank, read_signals
from pbh_sr.detectors.detector_filter import save_csv
from pbh_sr.paths import DATA_DIR
if __package__:
    from .summarise_physics_update import BURSTS, LIMITS
else:
    from summarise_physics_update import BURSTS, LIMITS


REFERENCE = DATA_DIR / "reference/reach"
BITS = {"sensitive": 1, "broad": 2, "stationary": 4, "mixed_threshold": 8,
        "closed": 16, "outside": 32}
INCLUDE = BURSTS | LIMITS | {"complete", "rate_unavailable"}


def streams(path, *, flagged=False, subset=None):
    """Return one record per simulation. Match the logs to the actual input jobs."""
    rows = {}
    for jobs in sorted(path.glob("*.jobs")):
        log = jobs.with_suffix(".log").read_text().splitlines()
        queue = jobs.read_text().splitlines()
        flags = (jobs.with_suffix(".csv.flags").read_text().splitlines() if flagged
                 else [None] * len(log))
        if subset is None and (len(log) != len(queue) or len(log) != len(flags)):
            raise ValueError(f"Incomplete run {jobs}")
        for job, result, flag in zip(queue, log, flags):
            a, fa, k, _, limit = job.split()
            key = int(fa), int(a), int(k)
            if subset is not None and key not in subset:
                continue
            f, i, m, status, end, count, threshold = result.split()
            if (fa, a, k) != (f, i, m) or key in rows:
                raise ValueError(f"Invalid output {key}")
            if flagged and flag.split()[:3] != [fa, a, k]:
                raise ValueError(f"Incorrect escape flag {key}")
            quality = int(flag.split()[3]) if flagged else 0
            rows[key] = dict(mass_solar=10.**(int(k)/8), alpha=int(a)/100,
                             fa_GeV=10.**int(fa), status=status, end_years_rounded=float(end),
                             samples=int(count), wall_limit_s=float(limit),
                             max_bosenova_ratio=float(threshold), flag=quality,
                             **{name:int(bool(quality & bit)) for name, bit in BITS.items()})
    if subset is not None and rows.keys() != set(subset):
        raise ValueError(f"Missing {len(set(subset)-rows.keys())} matched runs")
    return rows


def partition(folder, dest, keys):
    """Separate by PBH mass, without retaining a whole scan in RAM."""
    with ExitStack() as stack:
        files = {}
        for jobs in sorted(folder.glob("*.jobs")):
            src=jobs.with_suffix(".csv")
            with src.open() as source:
                header = next(source)
                for line in source:
                    f, ia, k, _ = line.split(",", 3)
                    key = int(f), int(ia), int(k)
                    if key not in keys:
                        continue
                    if k not in files:
                        files[k] = stack.enter_context((dest/k).open("w"))
                        files[k].write(header)
                    files[k].write(line)


def coverage(out, settings, table):
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out/"coverage.csv", [table[k] for k in sorted(table)])
    stats = dict(settings, cells=len(table),
                 statuses=dict(Counter(r["status"] for r in table.values())),
                 flag_counts={b:sum(r[b] for r in table.values()) for b in BITS},
                 max_bosenova_ratio=max(r["max_bosenova_ratio"] for r in table.values()))
    (out/"coverage.json").write_text(json.dumps(stats, indent=2)+"\n")


def rank_scan(folder, out, rows, selections):
    """Rank each filtered set independently, retaining its own upper and lower edges."""
    results = {tag: ([], [], []) for tag in selections}
    with TemporaryDirectory() as td:
        tmp = Path(td)
        partition(folder, tmp, rows)
        for k in sorted({key[2] for key in rows}):
            part = tmp/str(k)
            signals = read_signals([part], free=False, include_burst_peaks=True).get(k, []) if part.exists() else []
            groups = defaultdict(list)
            for signal in signals:
                key = signal.fa, signal.ia, signal.k
                if signal.status != rows[key]["status"]:
                    raise ValueError(f"Native state and peak disagree at {key}")
                if signal.status in INCLUDE:
                    for tag, keys in selections.items():
                        if key in keys:
                            groups[tag].append(signal)
            for tag, parts in results.items():
                edges, best, sources = rank({k:groups[tag]}, free=False,
                                            reference=REFERENCE/"fixed_channel/band_edges.csv")
                for best_row in best:
                    if best_row["channel"]:
                        key = round(math.log10(best_row["fa_GeV"])),round(100*best_row["alpha"]),k
                        best_row["flag"] = rows[key]["flag"]
                    else:
                        best_row["flag"] = ""
                for dest, values in zip(parts, (edges, best, sources)):
                    dest.extend(values)
    for tag, (edges,best,sources) in results.items():
        dest = out/tag
        dest.mkdir(exist_ok=True, parents=True)
        save_csv(dest/"band_edges.csv",edges)
        save_csv(dest/"best_reach_by_mass.csv",best)
        if sources:
            save_csv(dest/"edge_sources.csv",sources)
        print(tag,len(selections[tag]),max((v["max_kpc"] or 0 for v in best), default=0),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrected", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Full-basis reference after the time-limit checks")
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--matched-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    opt=parser.parse_args()
    old=streams(opt.control)
    settings=json.loads((opt.corrected/"scan.json").read_text())
    other=json.loads((opt.control/"scan.json").read_text())
    if (not settings["escape_sha256"] or other["escape_sha256"] or
        any(settings[k]!=other[k] for k in ("n_levels","case","n_transitions","input_manifest_sha256","omitted"))):
        raise ValueError("Need two scans on the same basis with and without the escape table")
    new=streams(opt.corrected,flagged=True,subset=old if opt.matched_only else None)
    if not old.keys() <= new.keys() or len(old) != other["cells"]:
        raise ValueError("Missing control points")
    if not opt.matched_only and len(new)!=settings["cells"]:
        raise ValueError("Missing corrected grid points")
    out=opt.output
    common={k for k in old if old[k]["status"]==new[k]["status"]=="complete"}
    def observable(r):
        return r["status"] in INCLUDE and not r["outside"]
    measured={k for k in new if observable(new[k])}
    selected={"matched":measured & old.keys(), "paired_new":common}
    if not opt.matched_only:
        selected.update(interacting=measured,
                        complete={k for k in measured if new[k]["status"]=="complete"},
                        no_fallback={k for k in measured if not new[k]["stationary"]},
                        screened={k for k in measured if not new[k]["flag"] & 15})
    if set(new) != set(old) and settings.get("grid")=="all_pairs":
        expected={(fa,ia,k) for fa in range(13,17) for ia in range(1,121) for k in range(-112,1)}
        if set(new)!=expected:
            raise ValueError("Missing or unexpected Cartesian grid combination")
    coverage(out/"control",other,old)
    coverage(out/("matched" if opt.matched_only else "interacting"),settings,new)
    if opt.reference:
        ref=streams(opt.reference)
        config=json.loads((opt.reference/"scan.json").read_text())
        if ref.keys()!=old.keys() or config["input_manifest_sha256"]!=other["input_manifest_sha256"]:
            raise ValueError("Inconsistent original scan")
        coverage(out/"reference",config,ref)
        rank_scan(opt.reference,out,ref,{"reference":set(ref)})
    rank_scan(opt.control,out,old,{"control":set(old),"paired_old":common})
    rank_scan(opt.corrected,out,new,selected)


if __name__=="__main__":
    main()
