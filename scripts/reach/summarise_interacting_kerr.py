"""Compare signed Kerr SR with the previous interacting reach scan.

Full and matched tables are separate. The reference and current sweep must
use identical input bundles, scattering coefficients and observation rules.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from pbh_sr.paths import DATA_DIR
if __package__:
    from .summarise_reduced import INCLUDE, coverage, rank_scan, streams
else:
    from summarise_reduced import INCLUDE, coverage, rank_scan, streams

PREVIOUS = DATA_DIR / "reference/reach/reduced_escape"
SAME = ("case", "input_manifest_sha256", "escape_sha256", "escape_fallback",
        "n_levels", "n_transitions", "omitted", "stop_repeated", "stop_oscillations")


def keys_from_coverage(path):
    with path.open() as f:
        return {(round(math.log10(float(r["fa_GeV"]))), round(100*float(r["alpha"])),
                 round(8*math.log10(float(r["mass_solar"])))):r["status"] for r in csv.DictReader(f)}


def compare_settings(baseline, settings, required):
    if settings.get("sr_model") != required or any(settings[k] != baseline[k] for k in SAME):
        raise ValueError("Check the rate model, basis, stopping rules and input hashes")
    if required == "kerr" and not settings.get("sr_sha256"):
        raise ValueError("Missing Kerr table digest")


def audit(folder, settings):
    table=streams(folder,flagged=True)
    if len(table)!=settings["cells"]:
        raise ValueError("Incomplete parameter scan")
    for key,r in table.items():
        if r["status"]=="interrupted":
            raise ValueError(f"Interrupted cell {key}")
        if r["status"]=="complete" and not math.isclose(r["end_years_rounded"],1.e9,rel_tol=1.e-6):
            raise ValueError(f"Premature endpoint {key}")
        if r["max_bosenova_ratio"]>1.0001 and r["status"]!="bosenova_threshold":
            raise ValueError(f"Unflagged threshold crossing at {key}")
    return table


def threshold_report(folder, rows):
    with (folder/"threshold_summary.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(("fa_GeV","runs","threshold_stops","alpha_min","alpha_max","min_mass_solar","max_mass_solar"))
        for fa in (13,14,15,16):
            group=[r for (p,_,_),r in rows.items() if p==fa]
            stopped=[r for r in group if r["status"]=="bosenova_threshold"]
            writer.writerow([10.**fa,len(group),len(stopped)]+[
                op((r[key] for r in stopped),default=None)
                for key in ("alpha","mass_solar") for op in (min,max)])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kerr",type=Path,required=True)
    p.add_argument("--number",type=Path,help="Optional matched or full analytic-number control")
    p.add_argument("--reference-raw",type=Path,help="Optional native reference streams for the common complete subset")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    ref=json.loads((PREVIOUS/"interacting/coverage.json").read_text())
    old=keys_from_coverage(PREVIOUS/"interacting/coverage.csv")
    matched=set(keys_from_coverage(PREVIOUS/"matched/coverage.csv"))
    meta=json.loads((args.kerr/"scan.json").read_text())
    compare_settings(ref,meta,"kerr")
    rows=audit(args.kerr,meta)
    if set(rows)!=set(old) or len(rows)!=54240 or len(matched)!=3217:
        raise ValueError("The parameter combinations differ from the previous scan")
    out=args.output
    coverage(out/"kerr",meta,rows)
    threshold_report(out/"kerr",rows)
    usable={k for k,r in rows.items() if r["status"] in INCLUDE and not r["outside"]}
    completed={k for k in usable if rows[k]["status"]=="complete"}
    sets={"kerr":usable,"kerr/complete":completed,"kerr/matched":usable & matched,
          "kerr/no_fallback":{k for k in usable if not rows[k]["stationary"]},
          "kerr/screened":{k for k in usable if (rows[k]["flag"]&15)==0}}
    # All bosenova stops are excluded throughout. Quantify which original
    # maxima remain eligible on common parameter triples separately.
    if args.reference_raw:
        prior=json.loads((args.reference_raw/"scan.json").read_text())
        if prior.get("sr_model","analytic")!="analytic" or any(prior[k]!=ref[k] for k in SAME):
            raise ValueError("Unexpected analytic reference model")
        tab=audit(args.reference_raw,prior)
        if set(tab)!=set(old):
            raise ValueError("Reference cells differ from the original scan")
        for key,r in tab.items():
            if old[key]!=r["status"] and old[key]!="wall_time_limit":
                raise ValueError("Only timed-out reference points may be retried")
        common={k for k in completed if tab[k]["status"]=="complete"}
        coverage(out/"previous",prior,tab)
        prior_usable={k for k,r in tab.items() if r["status"] in INCLUDE and not r["outside"]}
        sets["kerr/common_complete"]=common
        shared={k for k in usable if k in prior_usable}
        sets["kerr/common_eligible"]=shared
        rank_scan(args.reference_raw,out,tab,{"previous":prior_usable,"previous/matched":prior_usable & matched,
                                         "previous/common_complete":common,"previous/common_eligible":shared})
    if args.number:
        cfg=json.loads((args.number/"scan.json").read_text())
        compare_settings(ref,cfg,"analytic-number")
        number=audit(args.number,cfg)
        if set(number)!=matched and set(number)!=set(old):
            raise ValueError("Check the normalization grid")
        coverage(out/"number",cfg,number)
        threshold_report(out/"number",number)
        eligible={k for k,r in number.items() if r["status"] in INCLUDE and not r["outside"]}
        rank_scan(args.number,out,number,{"number":eligible})
    rank_scan(args.kerr,out,rows,sets)
    print(dict(Counter(r["status"] for r in rows.values())))


if __name__=="__main__":
    main()
