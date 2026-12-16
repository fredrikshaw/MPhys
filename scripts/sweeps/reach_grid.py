"""Run the sampled detector grid with the native, peak-only solvers.

Generate the 120 rate bundles with rates/native/generate_inputs.py --reach-grid.
Each worker produces a separate CSV plus a log with the stopping reason per cell.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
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
    args = parser.parse_args()
    config = json.loads((CONFIG / (args.case + ".json")).read_text())
    jobs = list(grid(config))
    if len(jobs) != config["cells"] or len({job[1:4] for job in jobs}) != len(jobs):
        parser.error("Unexpected grid size or duplicate cells")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    jobs = jobs[:args.limit]
    inputs = args.inputs.resolve()
    files = json.loads((inputs / "manifest.json").read_text())["alpha_inputs"]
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
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        total = sum(pool.map(run_worker, tasks))
    print(f"Processed {total} cells in {output}. Review the status logs before ranking.")


if __name__ == "__main__":
    main()
