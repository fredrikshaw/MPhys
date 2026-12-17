"""Rank each fixed decay constant separately using the common detector rules."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import shutil
if __package__:
    from .summarise_interacting_kerr import audit, rank_scan, INCLUDE, compare_settings
else:
    from summarise_interacting_kerr import audit, rank_scan, INCLUDE, compare_settings


def fixed_tables(folder, dest, cfg):
    rows=audit(folder,cfg)
    if len(rows)!=54240:
        raise ValueError("Expected all 54,240 interacting parameter triples")
    groups={str(fa):{k for k,r in rows.items() if k[0]==fa and r["status"] in INCLUDE and not r["outside"]}
            for fa in range(13,17)}
    dest.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory() as td:
        tmp=Path(td)
        rank_scan(folder,tmp,rows,groups)
        for exponent in groups:
            shutil.copyfile(tmp/exponent/"best_reach_by_mass.csv",dest/(exponent+".csv"))


def main():
    parser=ArgumentParser(description=__doc__)
    for opt in ("kerr","reference-raw","output"):
        parser.add_argument("--"+opt,type=Path,required=True)
    args=parser.parse_args()
    raw=json.loads((args.reference_raw/"scan.json").read_text())
    new=json.loads((args.kerr/"scan.json").read_text())
    compare_settings(raw,new,"kerr")
    if raw.get("sr_model","analytic")!="analytic":
        raise ValueError("Expected analytic comparison")
    fixed_tables(args.kerr,args.output/"kerr",new)
    fixed_tables(args.reference_raw,args.output/"previous",raw)
    with (args.output/"peak_reaches.csv").open("w",newline="") as out:
        writer=csv.writer(out,lineterminator="\n")
        writer.writerow(["fa_GeV","model","mass_solar","alpha","channel","detector","reach_kpc","status","flag"])
        for exponent in range(13,17):
            for model in ("previous","kerr"):
                with (args.output/model/f"{exponent}.csv").open() as stream:
                    best=max(csv.DictReader(stream),key=lambda x:float(x["max_kpc"] or 0))
                    writer.writerow([10.**exponent,model]+[best[k] for k in ("mass_solar","alpha","channel","detector","max_kpc","run_status","flag")])


if __name__=="__main__":
    main()
