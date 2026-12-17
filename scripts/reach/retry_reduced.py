"""Repeat unmatched wall-time stops from the original seed, selecting whole runs by duration."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

PHYSICAL = {"complete","repeated_bursts","resolved_oscillations","multilevel_rebounds",
            "persistent_burst_train","bosenova_threshold"}


def read(folder):
    meta=json.loads((folder/"scan.json").read_text())
    table={}
    for jobs in sorted(folder.glob("*.jobs")):
        log=jobs.with_suffix(".log").read_text().splitlines()
        flags=jobs.with_suffix(".csv.flags")
        check=flags.read_text().splitlines() if meta.get("escape_sha256") else [None]*len(log)
        for job,row,flag in zip(jobs.read_text().splitlines(),log,check,strict=True):
            ia,fa,k,_,limit=job.split()
            key=(fa,ia,k)
            if key in table or tuple(row.split()[:3])!=key or (flag and tuple(flag.split()[:3])!=key):
                raise ValueError(f"Unexpected job, key or flag in {jobs}")
            table[key]=(job,row,flag)
    if len(table)!=meta["cells"]:
        raise ValueError(f"Incomplete run in {folder}")
    return meta,table


def sr_environment(info, grid=None):
    """Keep the SR prescription when a single cell is retried from its seed."""
    env=os.environ.copy()
    for name in ("PBH_KERR_GRID","PBH_SR_NUMBER_RATE","PBH_ESCAPE_GRID","PBH_ESCAPE_FALLBACK"):
        env.pop(name,None)
    model=info.get("sr_model","analytic")
    if model=="kerr":
        if grid is None or hashlib.sha256(grid.read_bytes()).hexdigest()!=info.get("sr_sha256"):
            raise ValueError("A Kerr retry requires the original --kerr-table")
        env["PBH_KERR_GRID"]=str(grid.resolve())
    elif model=="analytic-number":
        env["PBH_SR_NUMBER_RATE"]="1"
    elif model!="analytic":
        raise ValueError("Unknown SR prescription")
    return env


def confirm_model(stem, env):
    """An older binary can ignore environment variables. Check its markers."""
    for name,ext in (("PBH_KERR_GRID",".csv.kerr"),("PBH_SR_NUMBER_RATE",".csv.number"),
                     ("PBH_ESCAPE_GRID",".csv.flags")):
        if name in env and not stem.with_suffix(ext).is_file():
            raise ValueError(f"Missing solver record {stem.with_suffix(ext)}")


def retry(args):
    folders={"reference":args.reference,"control":args.control,"corrected":args.corrected}
    tabs={k:read(v) for k,v in folders.items()}
    keys=tabs["reference"][1].keys()
    if keys!=tabs["control"][1].keys() or not keys<=tabs["corrected"][1].keys():
        raise ValueError("Incompatible control grids")
    sha=hashlib.sha256(args.escape_grid.read_bytes()).hexdigest()
    if tabs["corrected"][0]["escape_sha256"]!=sha:
        raise ValueError("Wrong escape table")
    if len({v[0]["input_manifest_sha256"] for v in tabs.values()})!=1:
        raise ValueError("Mismatched inputs")
    if hashlib.sha256((args.inputs/"manifest.json").read_bytes()).hexdigest()!=tabs["control"][0]["input_manifest_sha256"]:
        raise ValueError("Input bundle changed")
    retry_keys={k for k in keys if any(tab[k][1].split()[3] in PHYSICAL for _,tab in tabs.values())}
    tasks=[]
    for tag,(meta,tab) in tabs.items():
        dest=args.output/tag
        dest.mkdir(parents=True,exist_ok=False)
        binary="peaks-interacting-oscillations"+("-reduced" if meta.get("reduced") else "")
        exe=(args.bin_dir/binary).resolve()
        cells=[]
        for k in sorted(retry_keys,key=lambda k: (int(k[1]),int(k[0]),int(k[2]))):
            job,row,_=tab[k]
            if row.split()[3]!="wall_time_limit":
                continue
            a,f,i,full,t=job.split()
            cells.append(f"{a} {f} {i} {full} {max(18.,2*float(t))}\n")
        env=sr_environment(meta,args.kerr_table)
        env["PBH_EXPECT_LEVELS"]=str(meta.get("n_levels",32))
        if meta.get("escape_sha256"):
            env["PBH_ESCAPE_GRID"]=str(args.escape_grid.resolve())
            env["PBH_ESCAPE_FALLBACK"]=meta["escape_fallback"]
        print(tag,len(cells),flush=True)
        info=dict(meta,cells=len(cells),retry=True,
                  executable_sha256={binary:hashlib.sha256(exe.read_bytes()).hexdigest()})
        (dest/"scan.json").write_text(json.dumps(info,indent=2)+"\n")
        for n in range(min(args.workers,len(cells))):
            tasks.append((exe,env,dest.resolve()/f"retry_{n}","".join(cells[n::args.workers])))
    def execute(task):
        exe,env,stem,data=task
        stem.with_suffix(".jobs").write_text(data)
        with stem.with_suffix(".log").open("w") as log:
            subprocess.run([exe,stem.with_suffix(".csv")],input=data,env=env,
                           cwd=args.inputs,text=True,stdout=log,check=True)
        confirm_model(stem,env)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(execute,tasks))


def failed_steps(args):
    """Retry failed integrations without extrapolating a late-time population."""
    info,runs=read(args.corrected)
    dest=args.output
    if not info.get("reduced") or not info.get("escape_sha256"):
        raise ValueError("Expected the reduced interacting grid with updated rates")
    exe=(args.bin_dir/"peaks-interacting-oscillations-reduced").resolve()
    if hashlib.sha256(args.escape_grid.read_bytes()).hexdigest()!=info["escape_sha256"]:
        raise ValueError("Unexpected escape coefficients")
    if hashlib.sha256((args.inputs/"manifest.json").read_bytes()).hexdigest()!=info["input_manifest_sha256"]:
        raise ValueError("Unexpected rate bundles")
    dest.mkdir(exist_ok=False,parents=True)
    env={**sr_environment(info,args.kerr_table),"PBH_EXPECT_LEVELS":"29","PBH_ESCAPE_GRID":str(args.escape_grid.resolve()),
         "PBH_ESCAPE_FALLBACK":info["escape_fallback"]}
    keys=[k for k,(_,r,_) in runs.items() if r.split()[3] in ("unresolved_step","outside_physical_bounds")]
    if keys:
        text="".join(f"{ia} {fa} {k} 1 18\n" for fa,ia,k in sorted(keys))
        (dest/"steps.jobs").write_text(text)
        with (dest/"steps.log").open("w") as log:
            subprocess.run([exe,(dest/"steps.csv").resolve(),"3e-11","3e-10"],cwd=args.inputs,
                           text=True,input=text,stdout=log,env=env,check=True)
        confirm_model(dest/"steps",env)
    info.update(cells=len(keys),retry=True,rtol=3e-11,atol=3e-10,
                executable_sha256={exe.name:hashlib.sha256(exe.read_bytes()).hexdigest()})
    (dest/"scan.json").write_text(json.dumps(info,indent=2)+"\n")


def select(base,other,dest,steps=None):
    meta,first=read(base)
    check,second=read(other)
    if not second.keys() <= first.keys() or any(meta.get(k)!=check.get(k) for k in
            ("case","input_manifest_sha256","escape_sha256","escape_fallback","n_levels","n_transitions","sr_model","sr_sha256")):
        raise ValueError("Incompatible reruns")
    step_keys=set()
    if steps:
        cfg,extra=read(steps)
        if (any(cfg.get(k)!=meta.get(k) for k in ("n_levels","escape_sha256","input_manifest_sha256","escape_fallback","sr_model","sr_sha256"))
                or extra.keys() & second.keys() or not extra.keys()<=first.keys()):
            raise ValueError("Unexpected numerical retries")
        step_keys=set(extra)
        second.update(extra)
    dest.mkdir(exist_ok=False,parents=True)
    use=set()
    with (dest/"retry_audit.tsv").open("w") as stream:
        writer=csv.writer(stream,delimiter="\t",lineterminator="\n")
        writer.writerow(["fa","ia","k","first","second","end1","end2","replaced"])
        for k,(_,line,_) in second.items():
            r1,e1=first[k][1].split()[3:5]
            r2,e2=line.split()[3:5]
            if k in step_keys:
                if r1 not in ("unresolved_step","outside_physical_bounds"):
                    raise ValueError("Can only replace a failed integration")
                if r2 in PHYSICAL or r2 in ("step_budget","sample_budget","wall_time_limit","stiff_progress_limit"):
                    use.add(k)
            elif r1!="wall_time_limit":
                raise ValueError("Only rerun cases with a wall-time stop")
            elif r2 in PHYSICAL or (r2 in {"wall_time_limit","stiff_progress_limit","sample_budget","step_budget"} and float(e2)>float(e1)):
                use.add(k)
            writer.writerow([*k,r1,r2,e1,e2,int(k in use)])
    selected=[second[k] if k in use else first[k] for k in first]
    for idx,ext in enumerate(("jobs","log","csv.flags")):
        if idx==2 and not meta.get("escape_sha256"):
            continue
        (dest/("selected."+ext)).write_text("".join(r[idx]+"\n" for r in selected))
    with (dest/"selected.csv").open("w") as out:
        copied_header=False
        sources=[(base,False),(other,True)]
        if steps:
            sources.append((steps,True))
        for source,repeated in sources:
            for jobs in sorted(source.glob("*.jobs")):
                path=jobs.with_suffix(".csv")
                with path.open() as f:
                    header=next(f)
                    if not copied_header:
                        out.write(header)
                        copied_header=True
                    for line in f:
                        key=tuple(line.split(",",3)[:3])
                        if (key in use)==repeated:
                            out.write(line)
    meta.update(retried=len(second),replaced=len(use),retry_build=check["executable_sha256"],
                numerical_retries=len(step_keys),recovered_steps=len(use & step_keys))
    (dest/"scan.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(dest,len(first),len(use),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    rerun=commands.add_parser("retry")
    for opt in ("reference","control","corrected","escape-grid","bin-dir","inputs","output"):
        rerun.add_argument("--"+opt,type=Path,required=True)
    rerun.add_argument("--workers",type=int,default=2)
    failures=commands.add_parser("failures")
    for opt in ("corrected","escape-grid","bin-dir","inputs","output"):
        failures.add_argument("--"+opt,type=Path,required=True)
    for cmd in (rerun,failures):
        cmd.add_argument("--kerr-table",type=Path,help="Original binary SR grid for Kerr jobs")
    merge=commands.add_parser("select")
    merge.add_argument("--steps",type=Path)
    for opt in ("base","retry","dest"):
        merge.add_argument(opt,type=Path)
    args=parser.parse_args()
    if args.command=="retry":
        retry(args)
    elif args.command=="failures":
        failed_steps(args)
    else:
        select(args.base,args.retry,args.dest,args.steps)
