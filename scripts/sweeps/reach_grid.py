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
    solver, inputs, stem, cells = task
    jobs = "".join(f"{ia} {fa} {k} 1 {seconds}\n" for ia, fa, k, seconds in cells)
    stem.with_suffix(".jobs").write_text(jobs)
    with stem.with_suffix(".log").open("w") as log:
        subprocess.run([solver, stem.with_suffix(".csv")], cwd=inputs, text=True,
                       input=jobs, stdout=log, check=True)
    statuses = [line.split() for line in stem.with_suffix(".log").read_text().splitlines()]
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
    args = parser.parse_args()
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
    tasks = []
    for method in sorted({job[0] for job in jobs}):
        solver = (args.bin_dir / ("peaks-" + method)).resolve()
        if not solver.is_file():
            parser.error(f"Compile {solver} as described in native/README.md")
        subset = [job[1:] for job in jobs if job[0] == method]
        for i in range(min(args.workers, len(subset))):
            tasks.append((solver, inputs, output / f"{method}_{i:03}", subset[i::args.workers]))
    output.mkdir(parents=True, exist_ok=False)
    settings = dict(case=args.case, curvature_211=bool(manifest.get("curvature_211",False)), bose_enhancement=True, spectrum_order=4, transition_model=manifest.get("transition_model", "legacy"),
                    n_transitions=len(manifest["transition_pairs"]),
                    stop_repeated=args.stop_repeated, stop_oscillations=args.stop_oscillations,
                    wall_seconds_override=args.seconds, cells=len(jobs),
                    grid="neighbours" if args.neighbour_of else config["grid"],
                    input_manifest_sha256=hashlib.sha256((inputs / "manifest.json").read_bytes()).hexdigest(),
                    executable_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                       for f in set(t[0] for t in tasks)})
    (output / "scan.json").write_text(json.dumps(settings, indent=2) + "\n")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        total = sum(pool.map(run_worker, tasks))
    print(f"Processed {total} cells in {output}. Review the status logs before ranking.")


if __name__ == "__main__":
    main()
