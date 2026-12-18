"""Prepare a favorable ensemble with bounded retries and solve it in batches."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Event
import time
from itertools import islice

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
OPTIONS = dict(cone_kind="union", cone_solver="cvxopt", triangulation_sampler="fair")


def atomic_write(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            write(stream)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def load_sample(args, out):
    from MassDistInputs import load_polytope_vertices

    request = {"h11": args.h11, "limit": args.polytopes, "seed": args.seed,
               "source": str(args.source_file.resolve()) if args.source_file else None}
    path = out / "polytopes.json"
    if path.exists():
        data = json.loads(path.read_text())
        if data["request"] != request:
            raise ValueError("Use a different output directory when changing the polytope sample.")
    else:
        vertices = load_polytope_vertices(
            args.h11, args.polytopes, seed=args.seed, source_file=args.source_file,
            cache_dir=args.sample_cache, online_sampling="full",
        )
        data = {"request": request, "vertices": vertices}
        atomic_write(path, lambda stream: stream.write(json.dumps(data, separators=(",", ":")).encode()))
    vertices = data["vertices"]
    if not vertices:
        raise ValueError(f"No favorable polytopes found for h11={args.h11}.")
    return vertices


def _triangulation_id(triangulation):
    simplices = np.sort(np.asarray(triangulation.simplices(), dtype=np.int64), axis=1)
    order = np.lexsort(simplices.T[::-1])
    return hashlib.sha256(simplices[order].astype("<i8").tobytes()).hexdigest()


def _checkpointed_geometries(directory):
    return sorted(directory.glob("triangulation_*.npz"))


def _assemble_polytope(path, checkpoints, count):
    # Each checkpoint carries one geometry and the attempt that produced it.
    q_rows, taus, metrics, volumes, solvers, steps, wall_steps, ids, seeds = ([] for _ in range(9))
    arrays = {}
    for i, checkpoint in enumerate(checkpoints[:count]):
        with np.load(checkpoint, allow_pickle=False) as data:
            q_rows.append(data["q"])
            taus.append(data["tau"])
            metrics.append(data["metric"])
            volumes.append(data["volume"])
            solvers.append(data["cone_solver"].item())
            steps.append(data["fair_walk_step"].item())
            wall_steps.append(data["fair_wall_steps"].item())
            ids.append(data["triangulation_id"].item())
            seeds.append(data["fair_seed"].item())
            if "precise" in data:
                arrays[f"precise_{i}"] = data["precise"]
    arrays.update(q=np.stack(q_rows), tau=np.stack(taus), metric=np.stack(metrics),
                  volume=np.asarray(volumes), cone_solvers=np.asarray(solvers),
                  fair_walk_steps=np.asarray(steps), fair_wall_steps=np.asarray(wall_steps),
                  triangulation_ids=np.asarray(ids), fair_seeds=np.asarray(seeds))
    atomic_write(path, lambda stream: np.savez_compressed(stream, **arrays))


def compute_geometry(args):
    from MassDist import Polytope, _geometry_at_tip

    path = args.output / f"geometry_{args.index:04d}.npz"
    if path.exists():
        return
    plan = json.loads((args.output / "manifest.json").read_text())
    sample = json.loads((args.output / "polytopes.json").read_text())["vertices"]
    rng = np.random.default_rng(plan["seed"])
    for _ in range(args.index):
        rng.integers(2**32)
    seed = int(rng.integers(2**32))
    if args.restart:
        seed = int(np.random.SeedSequence([seed, args.restart]).generate_state(1)[0])
    count = plan["triangulations"]
    directory = args.output / "partial_geometries" / f"polytope_{args.index:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    checkpoints = _checkpointed_geometries(directory)
    print(f"Polytope {args.index}: resuming {len(checkpoints)}/{count} saved geometries", flush=True)
    if len(checkpoints) >= count:
        _assemble_polytope(path, checkpoints, count)
        return

    sampler = Polytope(sample[args.index]).random_triangulations_fair(
        N=count, backend="cgal", seed=seed, walk_step_size=args.step,
        max_steps_to_wall=args.wall_steps, progress_bar=False,
    )
    for triangulation in islice(sampler, count):
        identity = _triangulation_id(triangulation)
        checkpoint = directory / f"triangulation_{identity}.npz"
        if checkpoint.exists():
            continue
        try:
            geometry = _geometry_at_tip(triangulation, cone_kind="union", cone_solver="cvxopt")
            solver = "cvxopt"
        except ValueError as error:
            if str(error) != "CYTools did not find a stretched Kähler-cone tip.":
                raise
            print("Trying OSQP on the same triangulation.", flush=True)
            geometry = _geometry_at_tip(triangulation, cone_kind="union", cone_solver="osqp")
            solver = "osqp"
        if len(geometry.tau) != plan["h11"]:
            raise ValueError("Geometry does not have the requested h11.")
        arrays = dict(q=geometry.q, tau=geometry.tau, metric=geometry.inverse_metric,
                      volume=geometry.volume, cone_solver=solver, triangulation_id=identity,
                      fair_walk_step=args.step, fair_wall_steps=args.wall_steps, fair_seed=seed)
        if geometry.precise_divisor_volumes is not None:
            arrays["precise"] = geometry.precise_divisor_volumes
        atomic_write(checkpoint, lambda stream: np.savez_compressed(stream, **arrays))
        checkpoints.append(checkpoint)
        print(f"Polytope {args.index}: {len(checkpoints)}/{count} geometries saved", flush=True)
        if len(checkpoints) >= count:
            _assemble_polytope(path, sorted(checkpoints), count)
            return
    raise ValueError(f"Saved {len(checkpoints)}/{count} distinct triangulations across attempts.")


def geometry_job(out, index, timeout, stop):
    path = out / f"geometry_{index:04d}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            return len(data["volume"])
    logs = out / "geometry_logs"
    directory = out / "partial_geometries" / f"polytope_{index:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    next_attempt = directory / "next_attempt.txt"
    attempt = int(next_attempt.read_text()) if next_attempt.exists() else 0
    presets = ((0.01, 100), (0.03, 50), (0.06, 50))
    for _ in range(len(presets)):
        if stop.is_set():
            raise RuntimeError("Preparation interrupted.")
        step, walls = presets[attempt % len(presets)]
        restart = attempt // len(presets)
        log = logs / f"polytope_{index:04d}_attempt{attempt:03d}_step{step:g}.log"
        attempt += 1
        atomic_write(next_attempt, lambda stream: stream.write(str(attempt).encode()))
        print(f"Polytope {index}: fair walk step {step:g}. Log in {log.name}", flush=True)
        last_progress = time.monotonic()
        saved = len(_checkpointed_geometries(directory))
        with log.open("a") as stream:
            stream.write(f"\n--- attempt with {timeout:g}s no-progress limit ---\n")
            stream.flush()
            with subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "geometry-worker",
                 "--output", str(out), "--index", str(index), "--step", str(step),
                 "--wall-steps", str(walls), "--restart", str(restart)],
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
            ) as process:
                while process.poll() is None:
                    now = time.monotonic()
                    count = len(_checkpointed_geometries(directory))
                    if count > saved:
                        saved = count
                        last_progress = now
                        print(f"Polytope {index}: {saved} geometries checkpointed.", flush=True)
                    if stop.wait(0.5) or now - last_progress >= timeout:
                        process.kill()
                        process.wait()
                        print(f"Polytope {index}: stopped attempt at walk step {step:g}.", flush=True)
                        break
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                return len(data["volume"])
        print(f"Polytope {index}: attempt failed; see {log.name}.", flush=True)
    errors = ", ".join(p.name for p in sorted(logs.glob(f"polytope_{index:04d}_*.log")))
    raise RuntimeError(f"All bounded retries failed. Logs: {errors}")


def prepare(args):
    from importlib.metadata import version
    from MassDist import M_pl_in_ev, W0
    from MassDistMath import KINETIC_MASS_FACTOR

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    vertices = load_sample(args, out)
    settings = dict(
        h11=args.h11, polytopes=len(vertices), triangulations=args.triangulations,
        group_size=min(args.group_size, len(vertices)), precision_dps=args.dps, planck_mass_ev=M_pl_in_ev,
        kinetic_mass_factor=KINETIC_MASS_FACTOR, W0=W0, cytools=version("cytools"),
        geometry_options=OPTIONS, seed=args.seed,
        source="full online favorable sample" if args.source_file is None else str(args.source_file.resolve()),
        sample_sha256=hashlib.sha256(json.dumps(vertices, separators=(",", ":")).encode()).hexdigest(),
        code_sha256=hashlib.sha256((ROOT / "MassDist.py").read_bytes()).hexdigest(),
        preparation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    manifest = out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            raise ValueError("Use a different output directory when changing the run settings.")
    else:
        atomic_write(manifest, lambda stream: stream.write((json.dumps(settings, indent=2)+"\n").encode()))
    for filename in ("massdist_array.py", "MassDistMath.py", "MassDistSweep.py", "run_array.sh"):
        shutil.copy2(ROOT / filename, out / filename)
    (out / "geometry_logs").mkdir(exist_ok=True)
    stop = Event()
    failed = []
    total = 0
    with ThreadPoolExecutor(max_workers=min(args.workers, len(vertices))) as pool:
        futures = {pool.submit(geometry_job, out, i, args.attempt_seconds, stop): i for i in range(len(vertices))}
        try:
            for future in as_completed(futures):
                i = futures[future]
                try:
                    count = future.result()
                except Exception as error:
                    failed.append(i)
                    print(f"Polytope {i} failed: {error}", flush=True)
                    continue
                total += count
                print(f"Polytope {i}: {count}/{args.triangulations} triangulations saved", flush=True)
        except KeyboardInterrupt:
            stop.set()
            raise SystemExit("Preparation interrupted. Rerun the same command to use the saved geometries.")
    print(f"{total} geometries prepared across {len(vertices)-len(failed)}/{len(vertices)} polytopes.", flush=True)
    if failed:
        partial = sum(
            len(_checkpointed_geometries(out / "partial_geometries" / f"polytope_{i:04d}")) for i in failed
        )
        raise SystemExit(
            f"Geometry preparation incomplete after bounded retries. Still missing: {sorted(failed)}. "
            f"Saved {partial} individual geometries for those polytopes; rerun to resume."
        )


def load_plan():
    from MassDistMath import KINETIC_MASS_FACTOR, REDUCED_PLANCK_MASS_EV

    plan = json.loads((ROOT / "manifest.json").read_text())
    if (plan.get("planck_mass_ev") != REDUCED_PLANCK_MASS_EV
            or plan.get("kinetic_mass_factor") != KINETIC_MASS_FACTOR):
        raise ValueError("Use the normalized manifest with this solver.")
    return plan


def ranges(plan):
    n, size = plan["polytopes"], plan["group_size"]
    return [range(i, min(i + size, n)) for i in range(0, n, size)]


def solve_geometry(args):
    from MassDistMath import multiprecision_masses

    path, settings = args
    with np.load(path, allow_pickle=False) as data:
        return np.concatenate([
            multiprecision_masses(q, tau, g, volume, settings["planck_mass_ev"], W0=settings["W0"],
                                  dps=settings["precision_dps"], divisor_volumes=data.get(f"precise_{i}"))
            for i, (q, tau, g, volume) in enumerate(zip(data["q"], data["tau"], data["metric"], data["volume"], strict=True))
        ])


def solve(args):
    plan = load_plan()
    groups = ranges(plan)
    if not 0 <= args.task < len(groups):
        raise ValueError("Array task outside the prepared workload.")
    if args.dps is not None:
        plan["precision_dps"] = args.dps
    results = ROOT / f"results_dps{plan['precision_dps']}"
    results.mkdir(exist_ok=True)
    ids = groups[args.task]
    jobs = [(ROOT / f"geometry_{i:04d}.npz", plan) for i in ids
            if not (results / f"modes_{i:04d}.npy").exists()]
    if jobs:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            futures = {pool.submit(solve_geometry, job): job[0].stem.split("_")[-1] for job in jobs}
            for future in as_completed(futures):
                modes = future.result()
                path = results / f"modes_{futures[future]}.npy"
                atomic_write(path, lambda stream: np.save(stream, modes, allow_pickle=False))
                print(f"Saved {path.name}", flush=True)
    print(f"Batch {args.task} complete. {len(jobs)}/{len(ids)} polytopes calculated this time.", flush=True)


def collect(args):
    import pickle

    plan = load_plan()
    if args.dps is not None:
        plan["precision_dps"] = args.dps
    results = ROOT / f"results_dps{plan['precision_dps']}"
    paths = [results / f"modes_{i:04d}.npy" for i in range(plan["polytopes"])]
    if any(not path.is_file() for path in paths):
        missing = [i for i, path in enumerate(paths) if not path.is_file()]
        raise SystemExit(f"Results missing for {len(missing)} polytopes, starting at {missing[:10]}.")
    modes = np.concatenate([np.load(path, allow_pickle=False) for path in paths])
    finite = modes[np.isfinite(modes)]
    mass_file = f"masses_h11_{plan['h11']}.pkl"
    atomic_write(results / mass_file, lambda stream: pickle.dump(finite, stream, protocol=pickle.HIGHEST_PROTOCOL))
    summary = {
        "cone": "stretched union cone",
        "cone_scale": 1,
        "precision_dps": plan["precision_dps"],
        "planck_mass_ev": plan["planck_mass_ev"],
        "kinetic_mass_factor": plan["kinetic_mass_factor"],
        "log10_mass_bin_edges": np.linspace(-33, math.log10(2.435e27), 61).tolist(),
        "runs": [{"h11": plan["h11"], "status": "completed", "polytopes": plan["polytopes"],
                  "geometries": len(modes) // plan["h11"], "mass_modes": len(modes),
                  "pickle": mass_file}],
    }
    atomic_write(results / "sweep_summary.json", lambda stream: stream.write((json.dumps(summary, indent=2)+"\n").encode()))
    print(f"Saved {len(finite)} finite masses from {len(modes) // plan['h11']} geometries.")


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Use a positive integer.")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prep = actions.add_parser("prepare")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--h11", type=int, choices=range(1, 492), default=75, metavar="H11")
    prep.add_argument("--seed", type=int, default=0)
    prep.add_argument("--source-file", type=Path)
    prep.add_argument("--sample-cache", type=Path, default=ROOT / "sample_cache")
    prep.add_argument("--attempt-seconds", type=positive, default=600, help="Stop an attempt after this many seconds with no newly saved geometry.")
    worker = actions.add_parser("geometry-worker", help=argparse.SUPPRESS)
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--index", type=int, required=True)
    worker.add_argument("--step", type=float, required=True)
    worker.add_argument("--wall-steps", type=positive, required=True)
    worker.add_argument("--restart", type=int, default=0)
    prep.add_argument("--polytopes", type=positive, default=100)
    prep.add_argument("--triangulations", type=positive, default=10)
    prep.add_argument("--workers", type=positive, default=8)
    prep.add_argument("--group-size", type=positive, default=4)
    prep.add_argument("--dps", type=positive, default=140)
    run = actions.add_parser("solve")
    run.add_argument("--task", type=int, required=True)
    run.add_argument("--workers", type=positive, default=4)
    run.add_argument("--dps", type=positive)
    actions.add_parser("task-count")
    gather = actions.add_parser("collect")
    gather.add_argument("--dps", type=positive)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args)
    elif args.action == "geometry-worker":
        compute_geometry(args)
    elif args.action == "solve":
        solve(args)
    elif args.action == "task-count":
        print(len(ranges(load_plan())))
    else:
        collect(args)


if __name__ == "__main__":
    main()
