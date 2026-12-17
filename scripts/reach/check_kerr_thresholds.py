"""Repeat threshold stops at tighter tolerances and record the triggering mode."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import subprocess

from pbh_sr.paths import RATES_DATA
if __package__:
    from .retry_reduced import sr_environment, confirm_model
else:
    from retry_reduced import sr_environment, confirm_model


def run(args):
    meta=json.loads((args.scan/"scan.json").read_text())
    if meta.get("sr_model")!="kerr" or not meta.get("reduced"):
        raise ValueError("Expected the reduced interacting Kerr run")
    if hashlib.sha256(args.grid.read_bytes()).hexdigest()!=meta.get("escape_sha256"):
        raise ValueError("Incompatible scattering table")
    if hashlib.sha256((args.inputs/"manifest.json").read_bytes()).hexdigest()!=meta["input_manifest_sha256"]:
        raise ValueError("Input manifest changed")
    rows={}
    for f in sorted(args.scan.glob("*.log")):
        for line in f.open():
            if " bosenova_threshold " not in line:
                continue
            fa,ia,k,_,end,_,_=line.split()
            rows[int(fa),int(ia),int(k)]=float(end)
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    binary=args.exe.resolve()
    env=sr_environment(meta,args.kerr_table)
    env.update(PBH_RECORD_THRESHOLD="1",PBH_EXPECT_LEVELS="29",PBH_ESCAPE_GRID=str(args.grid.resolve()),
               PBH_ESCAPE_FALLBACK=meta["escape_fallback"])
    settings={"model":"kerr","rtol":3e-10,"atol":3e-9,"n_levels":29,
              "sr_sha256":meta["sr_sha256"],"escape_sha256":meta["escape_sha256"],
              "executable_sha256":hashlib.sha256(binary.read_bytes()).hexdigest()}
    path=out/"settings.json"
    if path.exists() and json.loads(path.read_text())!=settings:
        raise ValueError("Incompatible threshold runs")
    path.write_text(json.dumps(settings,indent=2)+"\n")
    def read():
        modes={}
        states={}
        for p in sorted(out.glob("*.csv.thresholds")):
            with p.open() as f:
                for r in csv.DictReader(f):
                    modes[int(r["fa"]),int(r["ia"]),int(r["k"])]=r
        for p in sorted(out.glob("*.log")):
            for line in p.open():
                f,a,k,reason,end,*_=line.split()
                states[int(f),int(a),int(k)]=(reason,float(end))
        return modes,states
    _,prev=read()
    missing=set(rows)-set(prev)
    if missing:
        batch=out/f"threshold_{len(prev)}"
        jobs="".join(f"{a} {f} {k} 1 12\n" for f,a,k in sorted(missing,key=lambda v:(v[1],v[0],v[2])))
        batch.with_suffix(".jobs").write_text(jobs)
        with batch.with_suffix(".log").open("w") as log:
            subprocess.run([binary,batch.with_suffix(".csv").resolve(),"3e-10","3e-9"],
                           input=jobs,cwd=args.inputs,text=True,stdout=log,env=env,check=True)
        confirm_model(batch,env)
    modes,states=read()
    if not rows.keys()<=states.keys():
        raise ValueError("Missing threshold check")
    with (out/"comparison.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["fa_GeV","alpha","mass_solar","baseline_yr","check_status","check_yr",
                         "n","l","m","ratio","escape_flags"])
        for key,end in sorted(rows.items()):
            fa,a,k=key
            reason,t=states[key]
            mode=modes.get(key,{})
            if reason=="bosenova_threshold" and not mode:
                raise ValueError("Rebuild the solver with threshold reporting")
            writer.writerow([10.**fa,a/100,10.**(k/8),end,reason,mode.get("end_yr",t)]+
                            [mode.get(v) for v in ("n","l","m","ratio","escape_flags")])
    print("Selected",len(rows),"triggers",Counter((m["n"],m["l"],m["m"]) for m in modes.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("scan","inputs","exe","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--kerr-table",type=Path,default=RATES_DATA/"superradiance/kerr/growth.bin")
    p.add_argument("--grid",type=Path,default=RATES_DATA/"self_interactions/escape_grid/extended.csv")
    run(p.parse_args())
