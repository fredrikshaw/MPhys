"""Complete small partial samples with bounded, exhaustive FRST enumeration."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from threading import Event, Lock
import time
from typing import Callable

from targeted import _end_child


POLYTOPE_TIMEOUT = 600
MAX_POINTS = 15
MAX_CANDIDATES = 64
CERTIFICATE_METHOD = "cytools-topcom-frst-v1"


def _checkpoint_dir(run, index):
    return run / "partial_geometries" / f"polytope_{index:04d}"


def _saved_ids(directory):
    return {p.stem.removeprefix("triangulation_") for p in directory.glob("triangulation_*.npz")}


def _write_json(path, data):
    from massdist_array import atomic_write

    atomic_write(path, lambda stream: stream.write((json.dumps(data, indent=2) + "\n").encode()))


def _valid_certificate(record, index, sample_sha256, saved, cap):
    if not isinstance(record, dict):
        return False
    eligible = record.get("frst_ids")
    return (
        record.get("method") == CERTIFICATE_METHOD
        and record.get("polytope") == index
        and record.get("sample_sha256") == sample_sha256
        and isinstance(eligible, list)
        and all(isinstance(key, str) for key in eligible)
        and 0 < len(eligible) < cap
        and len(set(eligible)) == len(eligible)
        and saved.issubset(eligible)
    )


def _read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return None


def _certificate(run, index, sample_sha256, saved, cap, archived):
    local = _read_json(_checkpoint_dir(run, index) / "frst_certificate.json")
    for record in (local, archived.get(index)):
        if _valid_certificate(record, index, sample_sha256, saved, cap):
            return record
    return None


def _fill_polytope(run, index):
    import numpy as np

    from MassDist import Polytope, _geometry_at_tip
    from massdist_array import _triangulation_id, atomic_write

    plan = json.loads((run / "manifest.json").read_text())
    if plan["h11"] not in range(6, 10) or plan["geometry_options"]["cone_kind"] != "union":
        raise ValueError("Small completion requires a union-cone h11=6–9 manifest.")
    vertices = json.loads((run / "polytopes.json").read_text())["vertices"]
    digest = hashlib.sha256(json.dumps(vertices, separators=(",", ":")).encode()).hexdigest()
    if digest != plan["sample_sha256"] or len(vertices) != plan["polytopes"]:
        raise ValueError("The saved sample differs from the geometry manifest.")

    cap = plan["triangulations"]
    directory = _checkpoint_dir(run, index)
    directory.mkdir(parents=True, exist_ok=True)
    saved = _saved_ids(directory)
    if len(saved) >= cap:
        return 0
    polytope = Polytope(vertices[index])
    # Use the same point labels as CYTools' fair sampling on a reflexive polytope.
    labels = polytope._triang_labels(None)
    if len(labels) > MAX_POINTS:
        print(f"Skipped exact enumeration of {len(labels)} points", flush=True)
        return 1

    seed = (int(plan["seed"]) + (plan["h11"] << 20) + index) % (2**32)
    rng = random.Random(seed)
    seen = set()
    candidates = []
    novel_count = 0
    for triangulation in polytope.all_triangulations(only_fine=True, only_regular=True, only_star=True):
        key = _triangulation_id(triangulation)
        if key in seen:
            continue
        seen.add(key)
        if key in saved:
            continue
        # Retain a uniform bounded selection when there are many eligible FRSTs.
        novel_count += 1
        if len(candidates) < MAX_CANDIDATES:
            candidates.append((key, triangulation))
        else:
            slot = rng.randrange(novel_count)
            if slot < MAX_CANDIDATES:
                candidates[slot] = (key, triangulation)
    if not seen or not saved.issubset(seen):
        raise ValueError("Exact enumeration did not verify all saved triangulation IDs.")

    target = min(cap, len(seen))
    print(f"Polytope {index}: {len(seen)} distinct FRSTs, {len(saved)}/{target} saved", flush=True)
    if target < cap:
        # Commit the proof before computing more geometries so it survives a timeout.
        _write_json(directory / "frst_certificate.json", {
            "method": CERTIFICATE_METHOD, "polytope": index, "sample_sha256": digest,
            "frst_ids": sorted(seen),
        })

    rng.shuffle(candidates)
    for key, triangulation in candidates:
        if len(saved) >= target:
            break
        solver = "cvxopt"
        try:
            try:
                geometry = _geometry_at_tip(triangulation, cone_kind="union", cone_solver=solver)
            except ValueError as error:
                if str(error) != "CYTools did not find a stretched Kähler-cone tip.":
                    raise
                solver = "osqp"
                geometry = _geometry_at_tip(triangulation, cone_kind="union", cone_solver=solver)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            print(f"Skipped triangulation {key}: {error}", flush=True)
            continue
        if len(geometry.tau) != plan["h11"]:
            raise ValueError(f"Unexpected dimension for triangulation {key}")
        arrays = dict(
            q=geometry.q, tau=geometry.tau, metric=geometry.inverse_metric, volume=geometry.volume,
            cone_solver=solver, triangulation_id=key, triangulation_sampler="topcom_exhaustive",
            fair_walk_step=0.0, fair_wall_steps=0, fair_seed=seed,
        )
        if geometry.precise_divisor_volumes is not None:
            arrays["precise"] = geometry.precise_divisor_volumes
        path = directory / f"triangulation_{key}.npz"
        atomic_write(path, lambda stream: np.savez_compressed(stream, **arrays))
        saved.add(key)
        print(f"Polytope {index}: {len(saved)}/{target} geometries saved", flush=True)
    return int(len(saved) < target)


def complete_small(
    run: Path, h: int, workers: int, stop_path: Path, can_write: Callable[[], bool],
) -> list[int]:
    """Attempt incomplete polytopes and return certified per-polytope geometry targets."""
    plan = json.loads((run / "manifest.json").read_text())
    if h not in range(6, 10) or plan["h11"] != h:
        raise ValueError("Small completion is available for h11=6–9.")
    cap = plan["triangulations"]
    digest = plan["sample_sha256"]
    coverage_path = run / "triangulation_coverage.json"
    old_rows = _read_json(coverage_path)
    archived = {
        row["polytope"]: row.get("certificate")
        for row in old_rows or [] if isinstance(row, dict) and "polytope" in row
    }
    logs = run / "geometry_logs"
    logs.mkdir(exist_ok=True)
    stopped = Event()
    storage_lock = Lock()
    next_storage_check = 0.0

    def should_stop():
        nonlocal next_storage_check
        if stopped.is_set() or stop_path.exists():
            return True
        with storage_lock:
            now = time.monotonic()
            if now >= next_storage_check:
                if not can_write():
                    stopped.set()
                next_storage_check = now + 5
        return stopped.is_set()

    def coverage(index):
        saved = _saved_ids(_checkpoint_dir(run, index))
        proof = _certificate(run, index, digest, saved, cap, archived)
        target = len(proof["frst_ids"]) if proof else cap
        return {
            "polytope": index, "eligible": target if proof else None,
            "target": target, "saved": len(saved), "certificate": proof,
        }

    def retry(index):
        if should_stop():
            return
        command = [sys.executable, "-u", str(Path(__file__).resolve()), str(run), str(index)]
        path = logs / f"polytope_{index:04d}_topcom_completion.log"
        with path.open("a") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            deadline = time.monotonic() + POLYTOPE_TIMEOUT
            try:
                while process.poll() is None:
                    if should_stop() or time.monotonic() >= deadline:
                        print(f"Polytope {index}: bounded TOPCOM completion stopped", flush=True)
                        return
                    stopped.wait(2)
            finally:
                _end_child(process)

    missing = [row["polytope"] for row in map(coverage, range(plan["polytopes"]))
               if row["saved"] < row["target"]]
    print(f"h11={h}: bounded TOPCOM completion for {len(missing)} polytopes", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            list(pool.map(retry, missing))
        except BaseException:
            stopped.set()
            raise
    rows = list(map(coverage, range(plan["polytopes"])))
    _write_json(coverage_path, rows)
    certified = sum(row["certificate"] is not None for row in rows)
    print(f"h11={h}: certified {certified} polytopes below the cap", flush=True)
    return [row["target"] for row in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("index", type=int)
    args = parser.parse_args()
    raise SystemExit(_fill_polytope(args.run, args.index))
