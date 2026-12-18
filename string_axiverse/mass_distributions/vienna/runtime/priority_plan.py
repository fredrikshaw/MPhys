"""Claim work at case boundaries for the h11=100 priority pass."""
import fcntl
import json
from pathlib import Path
import subprocess
import time

from publish import publish_error, record_status
from catalog import catalogue_counts


def _acquire(path):
    handle = path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def _read(path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text())


def _done(h, status, baseline):
    return h in baseline or status.get(str(h), {}).get("status") in ("complete", "no_favorable")


def _state(path):
    state = _read(path, {})
    for name in ("coarse", "partial", "infill", "revisit"):
        state.setdefault(name, [])
    state.setdefault("partial_passes", {})
    state.setdefault("priority_retry_after", 0)
    state.setdefault("revisit_after", 0)
    return state


def _claim(runtime, out, filename, baseline, write_json):
    state_path = runtime / "priority-plan-state.json"
    status_path = out / "status.json"
    with (runtime / "priority-plan.lock").open("a") as control:
        fcntl.flock(control, fcntl.LOCK_EX)
        plan = _read(runtime / "priority-plan.json", None)
        status = _read(status_path, {})
        state = _state(state_path)
        priority = plan["priority"]
        if not status.get(str(priority), {}).get("mass_file") and not _done(priority, status, baseline):
            if time.time() < state["priority_retry_after"]:
                return None
            handle = _acquire(runtime / f"h{priority:03d}.claim")
            return (priority, "priority", handle, status) if handle else None

        priority_lock = _acquire(runtime / f"h{priority:03d}.claim")
        if priority_lock is None:
            return None
        priority_lock.close()

        other_names = ("active_case.json", "active_backfill.json")
        in_progress = {_read(out / name, {}).get("h11") for name in other_names if name != filename}

        if not state.get("coarse_complete"):
            coarse = [h for h in plan["coarse"] if h not in state["coarse"] and not _done(h, status, baseline)]
            for h in coarse:
                if h in in_progress:
                    continue
                lock = _acquire(runtime / f"h{h:03d}.claim")
                if lock is not None:
                    return h, "coarse", lock, status
            if coarse or any(h in in_progress for h in plan["coarse"]):
                return None
            state["coarse_complete"] = True
            write_json(state_path, state)

        if not state.get("partial_complete"):
            partial = [h for h in plan["partial"] if status.get(str(h), {}).get("status") == "partial"
                       and h not in state["partial"]]
            if any(h in in_progress for h in plan["partial"]):
                return None
            if partial:
                # Only one partial case at a time, in ascending Hodge number.
                h = partial[0]
                lock = _acquire(runtime / f"h{h:03d}.claim")
                return (h, "partial", lock, status) if lock else None
            state["partial_complete"] = True
            write_json(state_path, state)

        infill = [h for h in plan["infill"] if not _done(h, status, baseline)
                  and not status.get(str(h), {}).get("mass_file") and h not in state["infill"]]
        for h in infill:
            if h in in_progress:
                continue
            lock = _acquire(runtime / f"h{h:03d}.claim")
            if lock is not None:
                return h, "infill", lock, status
        if infill:
            return None

        remaining = [h for h in plan["infill"] if not _done(h, status, baseline)]
        candidates = [h for h in remaining if h not in state["revisit"]]
        if remaining and not candidates and not any(h in in_progress for h in remaining):
            if not state["revisit_after"]:
                state["revisit_after"] = time.time() + 300
                write_json(state_path, state)
                return None
            if time.time() < state["revisit_after"]:
                return None
            state["revisit"] = []
            state["revisit_after"] = 0
            write_json(state_path, state)
            candidates = remaining
        for h in candidates:
            if h in in_progress:
                continue
            lock = _acquire(runtime / f"h{h:03d}.claim")
            if lock is not None:
                return h, "revisit", lock, status
        return None


def _finish(runtime, h, phase, success, write_json, *, before=0, after=None):
    state_path = runtime / "priority-plan-state.json"
    with (runtime / "priority-plan.lock").open("a") as control:
        fcntl.flock(control, fcntl.LOCK_EX)
        state = _state(state_path)
        if phase == "priority":
            state["priority_retry_after"] = 0 if success else time.time() + 300
        else:
            another_pass = False
            if phase == "partial":
                key = str(h)
                state["partial_passes"][key] = state["partial_passes"].get(key, 0) + 1
                another_pass = (success and after is not None and after.get("status") == "partial"
                                and after.get("geometries", 0) > before)
            if not another_pass and h not in state[phase]:
                state[phase].append(h)
        write_json(state_path, state)


def planned_lane(name, filename, *, runtime, out, stop, reserve, baseline,
                 compute_case, can_write, write_json):
    counts = catalogue_counts(out)
    active = out / filename
    print(f"{name}: multiples-of-five, partial-curve, then infill plan loaded", flush=True)
    try:
        while not stop.exists():
            if not can_write(reserve):
                write_json(active, {"h11": None, "reason": "storage guard", "updated": time.time()})
                time.sleep(20)
                continue
            job = _claim(runtime, out, filename, baseline, write_json)
            if job is None:
                time.sleep(8)
                continue
            h, phase, lock, status = job
            succeeded = False
            before = status.get(str(h), {}).get("geometries", 0)
            with lock:
                print(f"{name}: {phase} claim for h11={h}", flush=True)
                try:
                    if not counts[h]["favorable_polytopes_N"]:
                        record_status(out, h, dict(status="no_favorable", geometries=0,
                                                  requested_polytopes=0, source="pinned catalogue counts"))
                    else:
                        row = status.get(str(h), {})
                        other = "active_case.json" if filename == "active_backfill.json" else "active_backfill.json"
                        spare = _read(out / other, {}).get("h11") is None
                        workers = 8 if phase in ("priority", "partial") and spare else 4
                        scale = 2 if phase == "partial" or (phase == "revisit" and row.get("status") == "partial") else 1
                        compute_case(h, name, active, counts, retry=row.get("status") == "partial",
                                     workers=workers, timeout_scale=scale)
                    succeeded = True
                except (OSError, ValueError, RuntimeError, AssertionError, subprocess.SubprocessError) as error:
                    if not stop.exists():
                        publish_error(out, h, str(error))
                        print(f"{name} h11={h} deferred: {error}", flush=True)
                if not stop.exists():
                    after = _read(out / "status.json", {}).get(str(h), {})
                    _finish(runtime, h, phase, succeeded, write_json, before=before, after=after)
                write_json(active, {"h11": None, "last_attempt": h, "updated": time.time()})
    finally:
        write_json(active, {"h11": None, "finished": time.time()})
