"""Run the two checkpointed MassDist queues in project-owned durable storage."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile


RUNTIME = Path(__file__).resolve().parent
OUT = RUNTIME.parent / "data"
BUNDLE = RUNTIME / "bundle" / "massdist_sirius_h75_checkpointed"
WORK = RUNTIME / "work"
LOCAL_VIEWS = RUNTIME / "workviews"
STOP = RUNTIME / "stop"
STATUS = OUT / "status.json"
CAP = 20_000_000_000
# Each lane may simultaneously hold up to 1,000 small geometry checkpoints,
# derived batches and logs. Reserve capacity for both before taking a new case.
ADMISSION_RESERVE = 8_000_000_000
FREE_FLOOR = 25 * 1024 ** 3
FILE_LIMIT = 2_000_000
BASELINE = {10, 15, 25, 30}
LANES = {"backfill": (6, 84, 54, "active_backfill.json"),
         "upper": (85, 491, 88, "active_case.json")}


def atomic_json(path, data):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def read_json(path, default=None):
    if path.is_file():
        return json.loads(path.read_text())
    return default


def occupied_bytes():
    total = 0
    for root in (OUT, RUNTIME, Path(tempfile.gettempdir()) / f"massdist-cornell-{os.getuid()}"):
        for folder, directories, names in os.walk(root):
            for name in names:
                try:
                    stat = (Path(folder) / name).stat()
                except FileNotFoundError:
                    continue
                total += max(stat.st_size, stat.st_blocks * 512)
    return total


def can_write(reserve=0):
    return shutil.disk_usage(OUT).free > FREE_FLOOR and occupied_bytes() + reserve < CAP


def checkpoint_count(run):
    return sum(1 for _ in run.glob("partial_geometries/polytope_*/triangulation_*.npz"))


def restore_archive(run, h):
    archive = OUT / f"h{h:03d}_geometries.zip"
    if not archive.is_file():
        return
    with zipfile.ZipFile(archive) as stream:
        for member in stream.infolist():
            path = Path(member.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Invalid archive member {member.filename}")
            # Preserve any newer checkpoint or retry counter left by a prior run.
            target = run / path
            if not member.is_dir() and not target.exists():
                stream.extract(member, run)


def local_view(run):
    """Keep live logs local while writing every geometry to durable storage."""
    local = LOCAL_VIEWS / run.name
    local.mkdir(parents=True, exist_ok=True)
    checkpoints = run / "partial_geometries"
    checkpoints.mkdir(exist_ok=True)
    link = local / checkpoints.name
    if not link.is_symlink():
        link.symlink_to(checkpoints, target_is_directory=True)
    elif link.resolve() != checkpoints.resolve():
        raise ValueError("Local work view has an incorrect checkpoint destination")
    for name in ("polytopes.json", "manifest.json", "sample_source.json"):
        source = run / name
        if source.is_file():
            shutil.copyfile(source, local / name)
    local_logs = local / "geometry_logs"
    local_logs.mkdir(exist_ok=True)
    for source in (run / "geometry_logs").glob("*.log"):
        target = local_logs / source.name
        if not target.exists():
            shutil.copyfile(source, target)
    return local


def persist_manifest(local, run):
    manifest = local / "manifest.json"
    target = run / "manifest.json"
    if manifest.is_file() and not target.exists():
        # The bundled runner publishes its manifest atomically.
        atomic_json(target, json.loads(manifest.read_text()))


def save_local_logs(local, run):
    logs = run / "geometry_logs"
    logs.mkdir(exist_ok=True)
    sources = [(p, logs / p.name) for p in (local / "geometry_logs").glob("*.log")]
    if (local / "prepare.log").is_file():
        sources.append((local / "prepare.log", run / "prepare.log"))
    failures = 0
    for source, target in sources:
        try:
            shutil.copyfile(source, target)
        except OSError:
            # A sync failure on a diagnostic log must not prevent publication.
            failures += 1
    if failures:
        print(f"Retained {failures} unsynced log(s) in {local}", flush=True)


def prepare(run, h, n, workers, durable):

    timer = max(55, min(900, 4 * h)) if h >= 35 else 55
    resource_wrapper = (
        "import os,resource,sys; "
        "resource.setrlimit(resource.RLIMIT_FSIZE,(int(sys.argv[1]),int(sys.argv[1]))); "
        "os.execv(sys.executable,[sys.executable,*sys.argv[2:]])"
    )
    if (run / "manifest.json").is_file():
        work = [str(RUNTIME / "resume_preparation.py"), str(run), str(h), str(workers), str(timer)]
    else:
        work = [str(BUNDLE / "massdist_array.py"), "prepare", "--output", str(run), "--h11", str(h),
                "--polytopes", str(n), "--triangulations", "10", "--workers", str(workers),
                "--group-size", str(n), "--dps", "140", "--attempt-seconds", str(timer)]
    cmd = [sys.executable, "-c", resource_wrapper, str(FILE_LIMIT), *work]
    with (run / "prepare.log").open("a") as log:
        log.write(f"\n--- durable pass, {workers} workers and {timer}s per no-progress attempt ---\n")
        log.flush()
        with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as child:
            try:
                while child.poll() is None:
                    persist_manifest(run, durable)
                    if STOP.exists() or not can_write():
                        child.send_signal(signal.SIGINT)
                        return child.wait(timeout=90)
                    time.sleep(8)
                persist_manifest(run, durable)
                print(f"h11={h}: preparation process exited {child.returncode}", flush=True)
                return child.returncode
            except BaseException:
                if child.poll() is None:
                    child.send_signal(signal.SIGINT)
                    child.wait(timeout=90)
                raise


def compute_case(h, lane, active_path, counts, retry, workers=4, timeout_scale=1):
    from catalog import sample_for

    run = WORK / f"h{h:03d}"
    run.mkdir(parents=True, exist_ok=True)
    restore_archive(run, h)
    before = checkpoint_count(run)
    print(f"{lane}: h11={h} at {before} saved geometries", flush=True)
    atomic_json(active_path, dict(h11=h, checkpoint_directory=str(run), started=time.time(), workers=workers))
    n = sample_for(OUT, run, h, counts[h])
    if STOP.exists():
        return
    target = [10] * n
    view = local_view(run)
    try:
        if before < sum(target):
            if not retry or not (run / "manifest.json").is_file():
                prepare(view, h, n, workers=workers, durable=run)
            if not STOP.exists() and timeout_scale > 1 and 6 <= h <= 9:
                from small_completion import complete_small
                target = complete_small(view, h, workers, STOP, can_write)
                coverage = view / "triangulation_coverage.json"
                if coverage.is_file():
                    atomic_json(run / coverage.name, json.loads(coverage.read_text()))
            if not STOP.exists() and checkpoint_count(run) < sum(target):
                from targeted import targeted_prepare
                targeted_prepare(view, h, workers, STOP, can_write,
                                 timeout_scale=timeout_scale, target_counts=target)
    finally:
        persist_manifest(view, run)
        save_local_logs(view, run)
    saved = checkpoint_count(run)
    if not saved:
        raise ValueError("No geometry saved in this pass")
    assert saved >= before
    if STOP.exists():
        from publish import archive_case
        archive_case(OUT, run, h)
        return
    from publish import publish_case
    item = publish_case(OUT, run, h, target, workers=workers)
    print(f"{lane}: h11={h} published {item}", flush=True)
    if item.get("status") == "complete":
        path = OUT / f"h{h:03d}_geometries.zip"
        with zipfile.ZipFile(path) as archive:
            checkpoints = [name for name in archive.namelist()
                           if "/triangulation_" in name and name.endswith(".npz")]
            assert len(checkpoints) == saved and archive.testzip() is None
            assert all(archive.getinfo(name).file_size == (run / name).stat().st_size
                       for name in checkpoints)
        # A verified archive and the published mass file preserve the data.
        # Only discard the duplicate working copy of a completed case.
        shutil.rmtree(run)
        shutil.rmtree(view)


def run_lane(name):
    from catalog import catalogue_counts

    WORK.mkdir(exist_ok=True)
    lo, hi, initial, filename = LANES[name]
    active_path = OUT / filename
    if (RUNTIME / "priority-plan.json").is_file():
        from priority_plan import planned_lane
        return planned_lane(name, filename, runtime=RUNTIME, out=OUT, stop=STOP,
                            reserve=ADMISSION_RESERVE, baseline=BASELINE,
                            compute_case=compute_case, can_write=can_write, write_json=atomic_json)
    cursor_path = RUNTIME / f"{name}_cursor.json"
    cursor = read_json(cursor_path, {"next": initial, "round": 0})
    counts = catalogue_counts(OUT)
    try:
        while not STOP.exists():
            start = max(lo, min(hi + 1, cursor["next"]))
            for h in range(start, hi + 1):
                if STOP.exists():
                    break
                atomic_json(cursor_path, dict(next=h, round=cursor["round"]))
                status = read_json(STATUS, {})
                row = status.get(str(h), {})
                if h in BASELINE or row.get("status") in ("complete", "no_favorable"):
                    continue
                if not can_write(ADMISSION_RESERVE):
                    print(f"{name}: new case paused by storage guard", flush=True)
                    break
                try:
                    if counts[h]["favorable_polytopes_N"] == 0:
                        from publish import record_status
                        record_status(OUT, h, dict(status="no_favorable", geometries=0,
                                                  requested_polytopes=0, source="pinned catalogue counts"))
                    else:
                        retry = row.get("status") == "partial" or cursor["round"] > 0
                        compute_case(h, name, active_path, counts, retry)
                except (OSError, ValueError, RuntimeError, AssertionError, subprocess.SubprocessError) as error:
                    if STOP.exists():
                        break
                    from publish import publish_error
                    publish_error(OUT, h, str(error))
                    print(f"{name}: h11={h} deferred: {error}", flush=True)
                if STOP.exists():
                    break
                atomic_json(cursor_path, dict(next=h + 1, round=cursor["round"]))
                atomic_json(active_path, dict(h11=None, last_attempt=h, updated=time.time()))
            else:
                cursor = dict(next=lo, round=cursor["round"] + 1)
                atomic_json(cursor_path, cursor)
            if STOP.exists():
                break
            print(f"{name}: checking its remaining queue in five minutes", flush=True)
            for _ in range(60):
                if STOP.exists():
                    break
                time.sleep(5)
            cursor = read_json(cursor_path, cursor)
    finally:
        atomic_json(active_path, dict(h11=None, finished=time.time()))


def coordinator():
    children = {}
    with (RUNTIME / "sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stopping = False

        def stop(signum, frame):
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        atomic_json(RUNTIME / "coordinator.json", dict(pid=os.getpid(), started=time.time()))
        try:
            while not stopping and not STOP.exists():
                for name in LANES:
                    current = children.get(name)
                    if current is None or current.poll() is not None:
                        if current is not None:
                            print(f"{name}: exited {current.returncode}, restarting", flush=True)
                        with (RUNTIME / f"{name}.log").open("a") as log:
                            children[name] = subprocess.Popen([sys.executable, "-u", __file__, "--lane", name],
                                                              stdout=log, stderr=subprocess.STDOUT)
                        print(f"{name} PID {children[name].pid}", flush=True)
                time.sleep(10)
        finally:
            if not STOP.exists():
                for child in children.values():
                    if child.poll() is None:
                        child.send_signal(signal.SIGINT)
            for child in children.values():
                child.wait()
            atomic_json(RUNTIME / "coordinator.json", dict(pid=None, stopped=time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=LANES)
    args = parser.parse_args()
    run_lane(args.lane) if args.lane else coordinator()
