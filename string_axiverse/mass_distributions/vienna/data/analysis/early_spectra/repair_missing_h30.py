"""Retry missing Sirius h11=30 geometry files while keeping the original sample."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "h30_full_run"


def output(polytope):
    return RUN / f"geometry_{polytope:04d}.npz"


def settings():
    plan = json.loads((RUN / "manifest.json").read_text())
    with gzip.open(ROOT / "h11_30_full_catalog_sample.json.gz", "rt") as handle:
        sample = json.load(handle)["vertices"][:plan["polytopes"]]
    sha = hashlib.sha256(json.dumps(sample, separators=(",", ":")).encode()).hexdigest()
    if (plan["h11"] != 30 or plan["geometry_options"] != {
        "cone_kind": "union", "cone_solver": "cvxopt", "triangulation_sampler": "fair",
    } or len(sample) != plan["polytopes"] or plan["sample_sha256"] != sha):
        raise ValueError("The manifest does not match the bundled h11=30 fair union-cone sample.")
    return plan, sample


def compute(polytope, step, wall_steps):
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"

    import numpy as np
    from MassDist import Polytope, _geometry_at_tip

    plan, sample = settings()
    count = plan["triangulations"]
    rng = np.random.default_rng(plan["seed"])
    for _ in range(polytope):
        rng.integers(2**32)
    seed = int(rng.integers(2**32))
    target = output(polytope)
    if target.exists():
        print(f"Polytope {polytope} already saved.", flush=True)
        return
    generator = Polytope(sample[polytope]).random_triangulations_fair(
        N=count, backend="cgal", seed=seed, walk_step_size=step,
        max_steps_to_wall=wall_steps, progress_bar=False,
    )
    geometries, solvers = [], []
    for triangulation in islice(generator, count):
        try:
            geometry = _geometry_at_tip(triangulation, cone_kind="union", cone_solver="cvxopt")
            solver = "cvxopt"
        except ValueError as error:
            if str(error) != "CYTools did not find a stretched Kähler-cone tip.":
                raise
            print(f"Polytope {polytope}: trying OSQP on the same triangulation.", flush=True)
            geometry = _geometry_at_tip(triangulation, cone_kind="union", cone_solver="osqp")
            solver = "osqp"
        geometries.append(geometry)
        solvers.append(solver)
        print(f"Polytope {polytope}: {len(geometries)}/{count} geometries", flush=True)
    if len(geometries) != count:
        raise ValueError(f"Only {len(geometries)}/{count} fair triangulations found.")

    arrays = dict(zip(("q", "tau", "metric", "volume"), map(np.stack, zip(*(g[:4] for g in geometries)))))
    arrays.update({f"precise_{i}": g.precise_divisor_volumes for i, g in enumerate(geometries)
                   if g.precise_divisor_volumes is not None})
    with tempfile.NamedTemporaryFile(dir=RUN, delete=False) as handle:
        temp = Path(handle.name)
        try:
            np.savez_compressed(handle, **arrays)
            handle.close()
            try:
                os.link(temp, target)
            except FileExistsError:
                print(f"Polytope {polytope} was already saved; leaving that file in place.", flush=True)
                return
        finally:
            temp.unlink(missing_ok=True)
    target.with_suffix(".retry.json").write_text(json.dumps({
        "seed": seed, "triangulation_sampler": "fair", "walk_step_size": step,
        "max_steps_to_wall": wall_steps, "cone": "union", "cone_solvers": solvers,
    }, indent=2) + "\n")
    print(f"Polytope {polytope}: saved {count} geometries.", flush=True)


def retry(polytope, timeout):
    # For the known solver failure, try the original triangulation sequence first.
    settings = [(0.01, 100)] if polytope == 87 else []
    settings += [(0.03, 50), (0.06, 50)]
    for step, wall_steps in settings:
        if output(polytope).exists():
            return True
        log_path = RUN / f"repair_{polytope:04d}_step{step:g}.log"
        print(f"Retrying polytope {polytope} (fair walk step {step:g}); log at {log_path.name}.", flush=True)
        with log_path.open("w") as log:
            try:
                result = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "--one", str(polytope),
                     "--step", str(step), "--wall-steps", str(wall_steps)],
                    stdout=log, stderr=subprocess.STDOUT, timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                print(f"Polytope {polytope}: attempt timed out.", flush=True)
                continue
        if result.returncode == 0 and output(polytope).exists():
            print(f"Polytope {polytope}: recovered.", flush=True)
            return True
        print(f"Polytope {polytope}: attempt failed; see {log_path.name}.", flush=True)
    return output(polytope).exists()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--attempt-seconds", type=int, default=240)
    parser.add_argument("--one", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--step", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--wall-steps", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one is not None:
        compute(args.one, args.step, args.wall_steps)
        return
    if args.workers < 1 or args.attempt_seconds < 1:
        parser.error("Worker count and attempt duration must be positive.")
    plan, _ = settings()
    missing = [i for i in range(plan["polytopes"]) if not output(i).is_file()]
    print(f"Missing polytopes: {missing}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(retry, i, args.attempt_seconds) for i in missing]
        for future in as_completed(jobs):
            future.result()
    remaining = [i for i in range(plan["polytopes"]) if not output(i).is_file()]
    if remaining:
        raise SystemExit(f"Still missing: {remaining}")
    print(f"All {plan['polytopes']} geometry files are present.", flush=True)


if __name__ == "__main__":
    main()
