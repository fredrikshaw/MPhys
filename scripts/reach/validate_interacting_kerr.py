"""Validate the preferred interacting sources and retry short wall-time stops."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pbh_sr.detectors.detector_filter import save_csv
from pbh_sr.paths import RATES_DATA
if __package__:
    from .retry_reduced import read, sr_environment, confirm_model, PHYSICAL
    from .summarise_reduced import coverage, streams, rank_scan, INCLUDE
else:
    from retry_reduced import read, sr_environment, confirm_model, PHYSICAL
    from summarise_reduced import coverage, streams, rank_scan, INCLUDE

ROOT = RATES_DATA / "self_interactions/escape_grid/extended.csv"


def sources(files, *, allow_coverage=False):
    selected = {}
    for path in files:
        with path.open() as f:
            for r in csv.DictReader(f):
                if r.get("max_kpc") or (allow_coverage and r.get("status") in PHYSICAL):
                    key = (str(round(math.log10(float(r["fa_GeV"])))),
                           str(round(100*float(r["alpha"]))),
                           str(round(8*math.log10(float(r["mass_solar"])))))
                    selected[key]=r
    return selected


def retry(args):
    """Allow the same longer time for all selected wall-time stops."""
    cfg,table = read(args.scan)
    if cfg.get("case")!="interacting":
        raise ValueError("Expected an interacting run")
    if hashlib.sha256(args.grid.read_bytes()).hexdigest()!=cfg.get("escape_sha256"):
        raise ValueError("Scattering grid changed")
    if hashlib.sha256((args.inputs/"manifest.json").read_bytes()).hexdigest()!=cfg["input_manifest_sha256"]:
        raise ValueError("Rate bundle manifest changed")
    env=sr_environment(cfg,args.kerr_table)
    env.update(PBH_EXPECT_LEVELS=str(cfg["n_levels"]),PBH_ESCAPE_GRID=str(args.grid.resolve()),
               PBH_ESCAPE_FALLBACK=cfg["escape_fallback"])
    binary="peaks-interacting-oscillations"+("-reduced" if cfg["reduced"] else "")
    exe=(args.bin_dir/binary).resolve()
    keys=sources(args.winners,allow_coverage=True) if args.winners else table.keys()
    jobs=[]
    for key in sorted(keys):
        if key not in table:
            continue
        job,log,_=table[key]
        if log.split()[3]!="wall_time_limit":
            continue
        a,f,k,all_lines,limit=job.split()
        jobs.append(f"{a} {f} {k} {all_lines} {max(args.seconds,2*float(limit))}\n")
    out=args.output.resolve()
    out.mkdir(exist_ok=False,parents=True)
    cfg.update(cells=len(jobs),retry=True,executable_sha256={binary:hashlib.sha256(exe.read_bytes()).hexdigest()})
    (out/"scan.json").write_text(json.dumps(cfg,indent=2)+"\n")
    n=min(args.workers,len(jobs))
    def work(i):
        stem=out/f"retry{i}"
        text="".join(jobs[i::n])
        stem.with_suffix(".jobs").write_text(text)
        with stem.with_suffix(".log").open("w") as log:
            subprocess.run([exe,stem.with_suffix(".csv")],input=text,text=True,cwd=args.inputs,
                           stdout=log,env=env,check=True)
        confirm_model(stem,env)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work,range(n)))
    read(out)
    print("Retries",len(jobs))


def validate(args):
    """Re-rank all eligible signals within each fixed source triple."""
    src=sources([args.winners])
    cfg=json.loads((args.scan/"scan.json").read_text())
    state=streams(args.scan,flagged=True)
    if set(tuple(map(int,k)) for k in src)!=state.keys() or len({k[2] for k in src})!=len(src):
        raise ValueError("Expected one validation triple per winning mass")
    keep={k for k,v in state.items() if v["status"] in INCLUDE and not v["outside"]}
    coverage(args.output,cfg,state)
    rank_scan(args.scan,args.output,state,{"":keep})
    with (args.output/"best_reach_by_mass.csv").open() as f:
        checked={round(8*math.log10(float(r["mass_solar"]))):r for r in csv.DictReader(f)}
    report=[]
    for k,row in sorted(src.items(),key=lambda t:int(t[0][2])):
        v=checked[int(k[2])]
        tested=state[tuple(map(int,k))]
        value=float(v["max_kpc"]) if v["max_kpc"] else None
        report.append(dict(mass_solar=row["mass_solar"],alpha=row["alpha"],fa_GeV=row["fa_GeV"],
                           kerr_kpc=row["max_kpc"],check_kpc=value,kerr_channel=row["channel"],
                           check_channel=v["channel"],kerr_detector=row["detector"],check_detector=v["detector"],
                           kerr_status=row["run_status"],check_status=tested["status"],
                           change_pct=100*(value/float(row["max_kpc"])-1) if value else None))
    save_csv(args.output/"comparisons.csv",report)
    valid=[abs(r["change_pct"]) for r in report if r["change_pct"] is not None]
    print("Compared",len(valid),"of",len(report),"maximum absolute percent",max(valid,default=None))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    check=sub.add_parser("check")
    check.add_argument("--winners",type=Path,required=True)
    rerun=sub.add_parser("retry")
    rerun.add_argument("--winners",type=Path,nargs="+",help="Best sources or coverage files for comparison. Supply neither to retry all wall-time stops.")
    rerun.add_argument("--inputs",type=Path,required=True)
    rerun.add_argument("--bin-dir",type=Path,required=True)
    rerun.add_argument("--kerr-table",type=Path,default=RATES_DATA/"superradiance/kerr/growth.bin")
    rerun.add_argument("--grid",type=Path,default=ROOT)
    rerun.add_argument("--workers",type=int,default=2)
    rerun.add_argument("--seconds",type=float,default=45.)
    for cmd in (rerun,check):
        cmd.add_argument("--scan",type=Path,required=True)
        cmd.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.action=="check":
        validate(args)
    else:
        retry(args)
