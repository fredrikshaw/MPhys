"""Retry incomplete polytopes with the same cone-tip objective and fair draws."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
from threading import Event
import time
from typing import Callable


def _checked_highs_tip(cone, stretch):
    """Solve and validate the minimum-norm quadratic program, not the LP."""
    import numpy as np
    from qpsolvers import Problem, QPError, solve_problem
    from scipy import sparse

    planes = sparse.csc_matrix(cone.hyperplanes(), dtype=float)
    if planes.shape[0] == 0:
        return np.ones(planes.shape[1])
    # Scale both sides of every inequality; the feasible region is unchanged.
    scales = np.maximum(np.asarray(abs(planes).max(axis=1).toarray()).ravel(), 1)
    inequalities = -(sparse.diags(1 / scales) @ planes).tocsc()
    problem = Problem(
        2 * sparse.eye(planes.shape[1], format="csc"),
        np.zeros(planes.shape[1]),
        inequalities,
        -np.full(planes.shape[0], float(stretch)) / scales,
    )
    try:
        solution = solve_problem(
            problem, solver="highs", threads=1, time_limit=30.0,
            primal_feasibility_tolerance=1e-8, dual_feasibility_tolerance=1e-8,
        )
    except QPError as error:
        print(f"HiGHS QP failed: {error}", flush=True)
        return None
    point, dual = solution.x, solution.z
    if (
        not solution.found or point is None or dual is None
        or not np.isfinite(point).all() or not np.isfinite(dual).all()
    ):
        return None
    minimum = float(np.min(planes @ point))
    stationarity = solution.dual_residual() / max(1, np.linalg.norm(2 * point, np.inf))
    gap = solution.duality_gap() / max(1, abs(point @ point))
    residuals = np.array([minimum, stationarity, gap])
    if (
        not np.isfinite(residuals).all() or minimum < stretch - 1e-6
        or np.min(dual) < -1e-7 or max(stationarity, gap) > 1e-6
    ):
        print(
            f"Rejected HiGHS QP: minimum={minimum:.7g}, "
            f"stationarity={stationarity:.3g}, gap={gap:.3g}",
            flush=True,
        )
        return None
    print(
        f"Verified HiGHS QP: minimum={minimum:.7g}, "
        f"stationarity={stationarity:.3g}, gap={gap:.3g}",
        flush=True,
    )
    return point


def _recover_polytope(run, index, round_number, target_override=None):
    from cytools.cone import Cone
    import numpy as np

    from MassDist import Polytope, _geometry_at_tip
    from massdist_array import _assemble_polytope, _triangulation_id, atomic_write

    plan = json.loads((run / "manifest.json").read_text())
    h = plan["h11"]
    if plan["geometry_options"]["cone_kind"] != "union":
        raise ValueError("Targeted recovery requires a union-cone manifest")
    vertices = json.loads((run / "polytopes.json").read_text())["vertices"]
    polytope = Polytope(vertices[index])
    target = plan["triangulations"] if target_override is None else target_override
    directory = run / "partial_geometries" / f"polytope_{index:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    saved = sorted(directory.glob("triangulation_*.npz"))
    seen = {path.stem.removeprefix("triangulation_") for path in saved}
    print(
        f"Polytope {index}: targeted pass {round_number}; "
        f"starting at {len(saved)}/{target} geometries",
        flush=True,
    )
    original_tip = Cone.tip_of_stretched_cone

    def tip(cone, c=1, backend=None, **kwargs):
        if backend == "highs_qp":
            return _checked_highs_tip(cone, c)
        return original_tip(cone, c, backend, **kwargs)

    Cone.tip_of_stretched_cone = tip
    randomizer = random.Random((h << 16) + index + 4815 + (round_number << 24))
    try:
        for step in (0.01, 0.03, 0.06, 0.01):
            if len(saved) >= target:
                break
            seed = randomizer.randrange(2**32)
            try:
                for triangulation in polytope.random_triangulations_fair(
                    N=12, backend="cgal", seed=seed, walk_step_size=step,
                    max_steps_to_wall=100, progress_bar=False,
                ):
                    key = _triangulation_id(triangulation)
                    if key in seen:
                        continue
                    seen.add(key)
                    solver = "cvxopt"
                    try:
                        try:
                            geometry = _geometry_at_tip(
                                triangulation, cone_kind="union", cone_solver=solver,
                            )
                        except ValueError as error:
                            if str(error) != "CYTools did not find a stretched Kähler-cone tip.":
                                raise
                            solver = "highs_qp"
                            geometry = _geometry_at_tip(
                                triangulation, cone_kind="union", cone_solver=solver,
                            )
                    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
                        print(f"Skipped triangulation {key}: {error}", flush=True)
                        continue
                    if len(geometry.tau) != h:
                        raise ValueError(f"Unexpected dimension in triangulation {key}")
                    arrays = dict(
                        q=geometry.q, tau=geometry.tau, metric=geometry.inverse_metric,
                        volume=geometry.volume, cone_solver=solver, triangulation_id=key,
                        fair_walk_step=step, fair_wall_steps=100, fair_seed=seed,
                    )
                    if geometry.precise_divisor_volumes is not None:
                        arrays["precise"] = geometry.precise_divisor_volumes
                    checkpoint = directory / f"triangulation_{key}.npz"
                    atomic_write(checkpoint, lambda stream: np.savez_compressed(stream, **arrays))
                    saved.append(checkpoint)
                    print(
                        f"Polytope {index}: {len(saved)}/{target} checkpointed ({solver})",
                        flush=True,
                    )
                    if len(saved) >= target:
                        break
            except RuntimeError as error:
                print(f"Fair sampler at walk step {step:g} ended: {error}", flush=True)
    finally:
        Cone.tip_of_stretched_cone = original_tip
    if len(saved) < target:
        return 1
    _assemble_polytope(run / f"geometry_{index:04d}.npz", sorted(saved), target)
    return 0


def _end_child(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def targeted_prepare(
    run: Path, h: int, workers: int, stop_path: Path, can_write: Callable[[], bool],
    *, timeout_scale=1, target_counts=None,
) -> int:
    """Try one new fair-draw round for each unfinished polytope."""
    plan = json.loads((run / "manifest.json").read_text())
    if plan["h11"] != h:
        raise ValueError(f"Manifest Hodge number differs from requested {h}")
    targets = target_counts if target_counts is not None else [plan["triangulations"]] * plan["polytopes"]
    logs = run / "geometry_logs"
    logs.mkdir(exist_ok=True)
    no_progress = max(300, min(900, 5 * h)) * timeout_scale
    interrupted = Event()

    def checkpoint_count(index):
        directory = run / "partial_geometries" / f"polytope_{index:04d}"
        return sum(1 for _ in directory.glob("triangulation_*.npz"))

    def should_stop():
        if interrupted.is_set() or stop_path.exists():
            return True
        if not can_write():
            interrupted.set()
            return True
        return False

    missing = [index for index in range(plan["polytopes"]) if checkpoint_count(index) < targets[index]]
    print(f"h11={h}: targeted retries with a {no_progress}s no-progress window for polytopes {missing}", flush=True)
    if not missing:
        return 0

    def retry(index):
        if should_stop():
            return 1
        old_logs = logs.glob(f"polytope_{index:04d}_targeted_*.log")
        round_number = max((int(path.stem.rsplit("_", 1)[-1]) for path in old_logs), default=-1) + 1
        path = logs / f"polytope_{index:04d}_targeted_{round_number:03d}.log"
        target = targets[index]
        command = [sys.executable, "-u", str(Path(__file__).resolve()), str(run), str(index),
                   str(round_number), "--target", str(target)]
        with path.open("x") as log:
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            saved = checkpoint_count(index)
            deadline = time.monotonic() + no_progress
            try:
                while process.poll() is None:
                    latest = checkpoint_count(index)
                    if latest > saved:
                        saved = latest
                        deadline = time.monotonic() + no_progress
                    if should_stop() or time.monotonic() >= deadline:
                        print(f"Polytope {index}: targeted retry stopped ({saved}/{target} saved)", flush=True)
                        return int(saved < target)
                    interrupted.wait(3)
                return int(checkpoint_count(index) < target)
            finally:
                _end_child(process)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            return int(any(list(pool.map(retry, missing))))
        except BaseException:
            interrupted.set()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("round_number", type=int)
    parser.add_argument("--target", type=int)
    args = parser.parse_args()
    raise SystemExit(_recover_polytope(args.run, args.index, args.round_number, args.target))
