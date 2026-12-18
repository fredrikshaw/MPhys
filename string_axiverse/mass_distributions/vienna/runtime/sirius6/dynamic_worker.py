"""Advance a single fair triangulation chain one proposal per scheduler request.

The scheduler owns timeouts and commits. An 'ok' reply transfers ownership of
the staged file to the scheduler, which checks the ID and remaining quota.
"""
import argparse
import faulthandler
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import traceback
from unittest.mock import patch


def _stage(directory, geometry, identity, solver, seed, step, walls):
    import numpy as np

    arrays = dict(q=geometry.q, tau=geometry.tau, metric=geometry.inverse_metric,
                  volume=geometry.volume, cone_solver=solver, triangulation_id=identity,
                  fair_walk_step=step, fair_wall_steps=walls, fair_seed=seed)
    if geometry.precise_divisor_volumes is not None:
        arrays["precise"] = geometry.precise_divisor_volumes
    with tempfile.NamedTemporaryFile(dir=directory, prefix=f"{os.getpid()}_",
                                     suffix=".npz", delete=False) as stream:
        path = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.flush()
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    return path


def _proposals(run, index, seed, step):
    import highspy
    import numpy as np
    from cytools.cone import Cone
    from MassDist import Polytope, _geometry_at_tip
    from massdist_array import OPTIONS, _triangulation_id
    from targeted import _checked_highs_tip

    plan = json.loads((run / "manifest.json").read_text())
    vertices = json.loads((run / "polytopes.json").read_text())["vertices"]
    if plan["geometry_options"] != OPTIONS or plan["polytopes"] != len(vertices):
        raise ValueError("Incompatible geometry settings or polytope count")
    sample_hash = hashlib.sha256(json.dumps(vertices, separators=(",", ":")).encode()).hexdigest()
    if sample_hash != plan["sample_sha256"]:
        raise ValueError("Polytope sample differs from the recorded manifest")
    source = run / "sample_source.json"
    if source.exists() and json.loads(source.read_text())["catalogue"] != "Kreuzer–Skarke Vienna query":
        raise ValueError("Expected a Vienna sample")
    if not 0 <= index < len(vertices) or not 0 <= seed < 2**32 or not (math.isfinite(step) and step > 0):
        raise ValueError("Invalid polytope index, seed or walk step")

    # HiGHS fixes its process-wide thread pool on the first run. Initialize it
    # before CYTools' default LP can select a different size from the QP solver.
    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    highs.setOptionValue("threads", 1)
    if highs.run() != highspy.HighsStatus.kOk:
        raise RuntimeError("Could not initialize the single-thread HiGHS scheduler")

    checkpoints = run / "partial_geometries" / f"polytope_{index:04d}"
    staging = run / ".pending"
    staging.mkdir(exist_ok=True)
    walls = 100 if step == 0.01 else 50
    sampler = Polytope(vertices[index]).random_triangulations_fair(
        backend="cgal", seed=seed, walk_step_size=step, max_steps_to_wall=walls,
        progress_bar=False,
    )
    original_tip = Cone.tip_of_stretched_cone

    def tip(cone, c=1, backend=None, **kwargs):
        if backend == "highs_qp":
            return _checked_highs_tip(cone, c)
        return original_tip(cone, c, backend, **kwargs)

    # On repeated timeouts, try the existing checked QP fallback first. Both
    # paths minimize the same norm with the same unit-stretch inequalities.
    logs = (run / "geometry_logs").glob(f"polytope_{index:04d}_dynamic_*.log")
    repeated = sum("TimeoutError" in log.read_text(errors="replace") for log in logs) >= 3
    methods = ("highs_qp", "cvxopt") if repeated else ("cvxopt", "highs_qp")
    seen = set()
    for triangulation in sampler:
        identity = _triangulation_id(triangulation)
        if identity in seen or (checkpoints / f"triangulation_{identity}.npz").exists():
            yield {"status": "retry", "error": "duplicate", "identity": identity}
            continue
        seen.add(identity)
        try:
            with patch.object(Cone, "tip_of_stretched_cone", tip):
                for solver in methods:
                    try:
                        geometry = _geometry_at_tip(triangulation, cone_kind="union", cone_solver=solver)
                        break
                    except ValueError as error:
                        if solver == methods[-1] or str(error) != "CYTools did not find a stretched Kähler-cone tip.":
                            raise
            if len(geometry.tau) != plan["h11"]:
                raise ValueError("Unexpected geometry dimension")
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            yield {"status": "retry", "identity": identity, "error": str(error)}
            continue
        path = _stage(staging, geometry, identity, solver, seed, step, walls)
        yield {"status": "ok", "identity": identity, "path": str(path)}


def main(channel):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("step", type=float)
    args = parser.parse_args()
    proposals = _proposals(args.case.resolve(), args.index, args.seed, args.step)
    for line in sys.stdin:
        command = line.strip()
        if command == "stop":
            break
        if command != "next":
            response = {"status": "eof", "error": "Expected next or stop"}
        else:
            try:
                # Trace slow draws to the per-chain log before the scheduler's
                # retry deadline, without writing diagnostics to the protocol.
                faulthandler.dump_traceback_later(450, repeat=True, file=sys.stderr)
                response = next(proposals)
            except StopIteration:
                response = {"status": "eof", "error": "Sampler exhausted"}
            except Exception as error:
                traceback.print_exc(file=sys.stderr)
                response = {"status": "eof", "error": f"{type(error).__name__}: {error}"}
            finally:
                faulthandler.cancel_dump_traceback_later()
        try:
            print(json.dumps(response), file=channel, flush=True)
        except BrokenPipeError:
            if response["status"] == "ok":
                Path(response["path"]).unlink(missing_ok=True)
            break
        if response["status"] == "eof":
            break


if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                     "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "1"
    # Redirect native output as well as Python prints before loading CYTools.
    protocol_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with os.fdopen(protocol_fd, "w", encoding="utf-8", buffering=1) as protocol:
        main(protocol)
