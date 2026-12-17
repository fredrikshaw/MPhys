"""Run the sampled detector grid with the native, peak-only solvers.

Generate the 120 rate bundles with rates/native/generate_inputs.py --reach-grid.
Each worker produces a separate CSV plus a log with the stopping reason per cell.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from pbh_sr.paths import RATES_DATA, RUNS_DIR

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "reach"


def grid(config):
    with (CONFIG / config["grid"]).open() as f:
        rows = list(csv.DictReader(f))
    if config["case"] == "free":
        retries = {(int(r["ia"]), int(r["k"])) for r in rows}
        a0, a1 = config["alpha_index_range"]
        k0, k1 = config["mass_index_range"]
        for ia in range(a0, a1 + 1):
            for k in range(k0, k1 + 1):
                retry = (ia, k) in retries
                yield ("robust" if retry else "free", ia, 0, k, 40 if retry else 12)
    else:
        for r in rows:
            yield ("interacting", int(r["ia"]), int(r["fa"]), int(r["k"]), float(r["seconds"]))


def cartesian_grid(jobs, *, extra_only=False):
    """Keep the historical jobs and budgets as a prefix, then add missing triples."""
    seen = {job[1:4] for job in jobs}
    # Interleave small and large alpha so stiff cells are spread across workers.
    order = [ia for i in range(1, 61) for ia in (i, 121-i)]
    extra = [("interacting", ia, fa, k, 3.) for ia in order
             for fa in range(13, 17) for k in range(-112, 1) if (ia, fa, k) not in seen]
    if len(extra) + len(jobs) != 54240:
        raise ValueError("Duplicate or out-of-range interacting cells")
    return extra if extra_only else jobs + extra


def project_levels(levels, case, reduced):
    """Report and check the native basis selected by the executable."""
    levels = [tuple(level) for level in levels]
    omit = set()
    if reduced:
        omit.update({(6, 1, 1), (7, 1, 1), (8, 1, 1)})
        if case == "free":
            omit.update({(5, 1, 1), (8, 2, 2), (6, 3, 3), (7, 3, 3), (8, 4, 4)})
            omit.update(level for level in levels if level[0] > 8)
    keep = {i for i, level in enumerate(levels) if level not in omit}
    expected = (20 if case == "free" else 29) if reduced else 32
    if len(keep) != expected or len(set(levels)) != 32:
        raise ValueError("Unexpected native level list")
    return keep, omit


def winners(path):
    """Use only the interacting triples that won the reference search."""
    points = set()
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if not row["max_kpc"]:
                continue
            x, f, m = float(row["alpha"]), float(row["fa_GeV"]), float(row["mass_solar"])
            if not (math.isfinite(f) and f>0 and m>0):
                raise ValueError(f"Invalid interacting source in {path}")
            a, e, k = round(x*100), round(math.log10(f)), round(8*math.log10(m))
            if not (1<=a<=120 and 13<=e<=16 and -112<=k<=0 and math.isclose(x,a/100)
                    and math.isclose(f,10.**e) and math.isclose(m,10.**(k/8))):
                raise ValueError(f"Source outside the interacting scan in {path}")
            points.add((a,e,k))
    if not points:
        raise ValueError(f"No eligible winners in {path}")
    return [("interacting", a, e, k, 20.) for a,e,k in sorted(points)]


def neighbour_grid(jobs, tables):
    """Evaluate winning parameter choices one mass step to either side.

    Only request new cells. This check never rescales the signal or
    substitutes for the historical grid in the primary comparison.
    """
    original = {row[1:4] for row in jobs}
    masses = {k for _, _, k in original}
    points = set()
    for path in tables:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if not row["max_kpc"]:
                    continue
                ia = round(float(row["alpha"])*100)
                fa = round(math.log10(float(row["fa_GeV"])))
                k = round(8*math.log10(float(row["mass_solar"])))
                if (ia, fa, k) not in original:
                    raise ValueError(f"Winner missing from configured scan in {path}")
                for other in (k-1, k+1):
                    if other in masses:
                        points.add((ia, fa, other))
    return [("interacting", *key, 5.) for key in sorted(points - original)]


def run_worker(task):
    solver, inputs, stem, cells, env = task
    jobs = "".join(f"{ia} {fa} {k} 1 {seconds}\n" for ia, fa, k, seconds in cells)
    stem.with_suffix(".jobs").write_text(jobs)
    with stem.with_suffix(".log").open("w") as log:
        subprocess.run([solver, stem.with_suffix(".csv")], cwd=inputs, text=True,
                       input=jobs, stdout=log, check=True, env=env)
    if "PBH_SR_NUMBER_RATE" in env and not stem.with_suffix(".csv.number").is_file():
        raise RuntimeError("Rebuild the peak solver with SR model support")
    if "PBH_KERR_GRID" in env and not stem.with_suffix(".csv.kerr").is_file():
        raise RuntimeError("Rebuild the peak solver with Kerr SR support")
    if "PBH_ESCAPE_GRID" in env and not stem.with_suffix(".csv.flags").is_file():
        raise RuntimeError("Rebuild the interacting solver with escape grid support")
    statuses = [line.split() for line in stem.with_suffix(".log").read_text().splitlines()]
    if any(row[3]=="interrupted" for row in statuses):
        raise RuntimeError(f"Interrupted grid in {stem}.log")
    if [(int(a), int(f), int(k)) for f, a, k, *_ in statuses] != [job[:3] for job in cells]:
        raise RuntimeError(f"Incomplete or unordered native output in {stem}.log")
    return len(cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("free", "interacting"), required=True)
    parser.add_argument("--bin-dir", type=Path, required=True, help="Directory with peaks-free, peaks-robust or peaks-interacting")
    parser.add_argument("--inputs", type=Path, default=RATES_DATA / "native" / "reach")
    parser.add_argument("--output", type=Path, help="Use a new directory for each run")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Optional short run with the first N cells")
    parser.add_argument("--stop-repeated", action="store_true",
                        help="Use the early recurring-burst guard for the selected solver.")
    parser.add_argument("--stop-oscillations", action="store_true",
                        help="Also stop at multi-level rebounds or sustained smaller oscillations")
    parser.add_argument("--seconds", type=float, help="Override the wall time in seconds per cell")
    parser.add_argument("--neighbour-of", type=Path, nargs="+", metavar="BEST_CSV",
                        help="Only test unsampled neighbours of winners from these interacting grids")
    parser.add_argument("--reduced", action="store_true", help="Use the compiled 20-level free or 29-level interacting model")
    parser.add_argument("--sr-model", choices=("analytic", "analytic-number", "kerr"), default="analytic",
                        help="Use signed analytic or relativistic scalar superradiance rates")
    parser.add_argument("--kerr-table", type=Path,
                        default=RATES_DATA / "superradiance/kerr/growth.bin")
    parser.add_argument("--escape-grid", type=Path, nargs="?",
                        const=RATES_DATA / "self_interactions" / "escape_grid" / "extended.csv",
                        help="Use four spin-dependent SI escape coefficients from escape.csv")
    parser.add_argument("--escape-fallback",choices=("stop","stationary"),default="stop",
                        help="How to handle unavailable complex-frequency escape rates")
    parser.add_argument("--all-pairs", action="store_true", help="Run 120 alpha values and all four decay constants at each mass")
    parser.add_argument("--extra-only", action="store_true", help="Complement the historical interacting grid to the complete Cartesian grid")
    parser.add_argument("--winners-from", type=Path,
                        help="Reintegrate the triples in an interacting best_reach_by_mass.csv")
    args = parser.parse_args()
    if args.escape_fallback == "stationary" and not args.escape_grid:
        parser.error("--escape-fallback stationary requires --escape-grid")
    if args.case != "interacting" and (args.escape_grid or args.all_pairs or args.extra_only or args.winners_from):
        parser.error("The escape table and decay-constant grid apply only to the interacting case")
    if sum(map(bool,(args.extra_only,args.all_pairs,args.neighbour_of,args.winners_from)))>1:
        parser.error("Choose one grid")

    if args.stop_oscillations and not args.stop_repeated:
        parser.error("--stop-oscillations also requires --stop-repeated")
    if args.seconds is not None and not 0 < args.seconds < float("inf"):
        parser.error("--seconds must be finite and positive")
    config = json.loads((CONFIG / (args.case + ".json")).read_text())
    jobs = list(grid(config))
    if len(jobs) != config["cells"] or len({job[1:4] for job in jobs}) != len(jobs):
        parser.error("Unexpected grid size or duplicate cells")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    if args.neighbour_of:
        if args.case != "interacting":
            parser.error("The free-field grid already includes every alpha and mass")
        jobs = neighbour_grid(jobs, args.neighbour_of)
        if not jobs:
            parser.error("All neighbouring points already belong to the comparison grid")
    if args.all_pairs or args.extra_only:
        jobs = cartesian_grid(jobs, extra_only=args.extra_only)
    if args.winners_from:
        jobs = winners(args.winners_from)
    jobs = jobs[:args.limit]
    if args.stop_repeated:
        binary = "oscillations" if args.stop_oscillations else "repeated"
        if args.case == "interacting":
            jobs = [("interacting-" + binary, *job[1:]) for job in jobs]
        else:
            jobs = [(binary, *job[1:4], 12) for job in jobs]
    if args.seconds:
        jobs = [(*job[:4], args.seconds) for job in jobs]
    inputs = args.inputs.resolve()
    manifest = json.loads((inputs / "manifest.json").read_text())
    if manifest.get('spectrum_order') != 4 or not manifest.get('bose_enhancement'):
        parser.error("Regenerate inputs with the fourth-order generator before evolving")
    files = manifest["alpha_inputs"]
    for ia in sorted({job[1] for job in jobs}):
        name = f"input{ia-1}"
        if (len(files) != 120 or files[ia-1]["input_file"] != name
                or files[ia-1]["alpha"] != ia / 100
                or hashlib.sha256((inputs / name).read_bytes()).hexdigest() != files[ia-1]["input_sha256"]):
            parser.error(f"Check {name} or regenerate the inputs with --reach-grid")
    output = (args.output or RUNS_DIR / "reach_peaks" / args.case).resolve()
    keep, omit = project_levels(manifest["levels"], args.case, args.reduced)
    env = os.environ.copy()
    env.pop("PBH_KERR_GRID", None)
    env.pop("PBH_SR_NUMBER_RATE", None)
    if args.sr_model == "analytic-number":
        env["PBH_SR_NUMBER_RATE"]="1"
    if args.sr_model == "kerr":
        env["PBH_KERR_GRID"] = str(args.kerr_table.resolve(strict=True))
    env["PBH_EXPECT_LEVELS"] = str(len(keep))
    env.pop("PBH_ESCAPE_GRID", None)
    env["PBH_ESCAPE_FALLBACK"] = args.escape_fallback
    if args.escape_grid:
        env["PBH_ESCAPE_GRID"] = str(args.escape_grid.resolve(strict=True))
    tasks = []
    for method in sorted({job[0] for job in jobs}):
        solver = (args.bin_dir / ("peaks-" + method + ("-reduced" if args.reduced else ""))).resolve()
        if not solver.is_file():
            parser.error(f"Compile {solver} as described in native/README.md")
        subset = [job[1:] for job in jobs if job[0] == method]
        for i in range(min(args.workers, len(subset))):
            tasks.append((solver, inputs, output / f"{method}_{i:03}", subset[i::args.workers], env))
    output.mkdir(parents=True, exist_ok=False)
    settings = dict(case=args.case, curvature_211=bool(manifest.get("curvature_211",False)), bose_enhancement=True, spectrum_order=4, transition_model=manifest.get("transition_model", "legacy"),
                    n_transitions=sum(i in keep and j in keep for i,j in manifest["transition_pairs"]),
                    sr_model=args.sr_model,
                    sr_sha256=hashlib.sha256(args.kerr_table.read_bytes()).hexdigest() if args.sr_model=="kerr" else None,
                    n_levels=len(keep), reduced=args.reduced, omitted=sorted(omit),
                    escape_fallback=args.escape_fallback if args.escape_grid else None,
                    escape_sha256=hashlib.sha256(args.escape_grid.read_bytes()).hexdigest() if args.escape_grid else None,
                    stop_repeated=args.stop_repeated, stop_oscillations=args.stop_oscillations,
                    wall_seconds_override=args.seconds, cells=len(jobs),
                    grid="winners" if args.winners_from else "all_pairs" if args.all_pairs else "extra_only" if args.extra_only else "neighbours" if args.neighbour_of else config["grid"],
                    input_manifest_sha256=hashlib.sha256((inputs / "manifest.json").read_bytes()).hexdigest(),
                    executable_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                       for f in set(t[0] for t in tasks)})
    (output / "scan.json").write_text(json.dumps(settings, indent=2) + "\n")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        total = sum(pool.map(run_worker, tasks))
    print(f"Processed {total} cells in {output}. Review the status logs before ranking.")


if __name__ == "__main__":
    main()
