"""Run verified Vienna samples on Sirius6 and seal each finished pass for retrieval."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "project"
STOP = ROOT / "pause"
WORKERS = 50
RUN_LIMIT = 8_000_000_000
DISK_FLOOR = 25 * 1024**3
BUNDLE = ROOT / "bundle"
OUTPUT = ROOT / "results"
STATUS = ROOT / "live.json"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, data):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def update(**fields):
    fields.update(pid=os.getpid(), timestamp=datetime.now(timezone.utc).isoformat())
    write_json(STATUS, fields)
    print(json.dumps(fields), flush=True)


def cpu_ticks():
    values = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    return sum(values), values[3]


def capacity():
    total, idle = cpu_ticks()
    time.sleep(2)
    new_total, new_idle = cpu_ticks()
    idle_fraction = (new_idle - idle) / max(new_total - total, 1)
    load1, load5, _ = os.getloadavg()
    free = shutil.disk_usage(ROOT).free
    memory = int(next(s.split()[1] for s in Path("/proc/meminfo").read_text().splitlines()
                      if s.startswith("MemAvailable:"))) * 1024
    return {"idle": round(idle_fraction, 3), "load1": load1, "load5": load5,
            "free_GiB": free // 1024**3, "memory_GiB": memory // 1024**3,
            "ready": idle_fraction >= 0.85 and load1 < 12 and load5 < 15 and
                     memory > 64 * 1024**3 and free > DISK_FLOOR}


@contextmanager
def exclusive():
    with (ROOT / "runner.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def status():
    try:
        with exclusive():
            running = False
    except BlockingIOError:
        running = True
    result = json.loads(STATUS.read_text()) if STATUS.exists() else {"state": "new"}
    result["running"] = running
    result["sealed"] = sorted(p.parent.name for p in OUTPUT.glob("*/SHA256SUMS"))
    if result.get("h11"):
        folder = DATA / f"h{result['h11']:03d}"
        counts = [len(list(d.glob("triangulation_*.npz")))
                  for d in (folder / "partial_geometries").glob("polytope_*")]
        result["saved"] = sum(counts)
        result["polytopes"] = sum(c > 0 for c in counts)
        result["full"] = sum(c == 10 for c in counts)
    return result


def enough_disk():
    return shutil.disk_usage(ROOT).free > DISK_FLOOR and not STOP.exists()


def storage_available():
    used = 0
    for folder, _, files in os.walk(ROOT):
        for name in files:
            try:
                used += (Path(folder) / name).stat().st_size
            except FileNotFoundError:
                pass
    return used < RUN_LIMIT - 1_000_000_000 and enough_disk()


def validate(folder, h, expected):
    sample = json.loads((folder / "polytopes.json").read_text())
    provenance = json.loads((folder / "sample_source.json").read_text())
    vertices = sample["vertices"]
    sample_sha = hashlib.sha256(json.dumps(vertices, separators=(",", ":")).encode()).hexdigest()
    if (provenance["catalogue"] != "Kreuzer–Skarke Vienna query"
            or provenance.get("ordered_prefix_sha256") != expected["prefix"]
            or sample["request"] != {"h11": h, "limit": 100, "seed": 0, "source": None}
            or sample_sha != expected["sample"] or len(vertices) != 100):
        raise ValueError(f"h11={h}: mismatched sample identity")
    if (folder / "manifest.json").is_file():
        plan = json.loads((folder / "manifest.json").read_text())
        if (plan["h11"] != h or plan["polytopes"] != 100 or plan["triangulations"] != 10
                or plan["sample_sha256"] != sample_sha or plan["precision_dps"] != 140
                or plan["geometry_options"] != {"cone_kind": "union", "cone_solver": "cvxopt",
                                                  "triangulation_sampler": "fair"}
                or plan["planck_mass_ev"] != 2.435e27 or plan["kinetic_mass_factor"] != .5
                or plan["W0"] != 1 or plan["seed"] != 0 or plan["cytools"] != "1.4.12"
                or plan["code_sha256"] != digest(BUNDLE / "MassDist.py")
                or plan["preparation_sha256"] != digest(BUNDLE / "massdist_array.py")):
            raise ValueError(f"h11={h}: manifest mismatch")
    return sample_sha


def run_preparation(h, folder):
    # Only new cases need the initial fair sampling pass. Existing checkpoint
    # directories already record their independent random-walk attempt numbers.
    if (folder / "manifest.json").exists():
        return
    cmd = [sys.executable, "-u", str(BUNDLE / "massdist_array.py"), "prepare",
           "--output", str(folder), "--h11", str(h), "--polytopes", "100",
           "--triangulations", "10", "--dps", "140", "--workers", str(WORKERS),
           "--group-size", "100", "--attempt-seconds", str(max(600, 12 * h))]
    with (folder / "prepare.log").open("a") as log:
        with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as child:
            while child.poll() is None:
                if not enough_disk():
                    child.send_signal(signal.SIGINT)
                    child.wait()
                    return
                time.sleep(5)
        if not (folder / "manifest.json").exists():
            raise RuntimeError("Initial geometry setup failed; see prepare.log")


def seal(h, folder, stage, sample_hash):
    from publish import publish_case
    import publish
    stage.mkdir(exist_ok=True, parents=True)
    # Render the cumulative plot on the Mac using its complete set of cases.
    publish._render_plot = lambda out, status: None
    row = publish_case(stage, folder, h, [10] * 100, WORKERS)
    if not row.get("mass_file"):
        raise RuntimeError(f"h11={h}: no masses solved")
    write_json(stage / "run.json", dict(row, h11=h, sample_sha256=sample_hash, host=socket.gethostname()))
    files = [stage / f"h{h:03d}_geometries.zip", stage / f"h{h:03d}_masses.npz", stage / "run.json"]
    manifest = "".join(f"{digest(p)}  {p.name}\n" for p in files)
    temporary = stage / ".checksums.tmp"
    temporary.write_text(manifest)
    temporary.replace(stage / "SHA256SUMS")
    return row


def execute():
    import targeted
    plan = json.loads((DATA / "queue.json").read_text())
    for spec in plan:
        if not storage_available():
            update(state="paused" if STOP.exists() else "storage guard")
            return
        h = spec["h11"]
        folder = DATA / f"h{h:03d}"
        stage = OUTPUT / folder.name
        if (stage / "SHA256SUMS").exists():
            continue
        sample_hash = validate(folder, h, spec)
        update(state="preparing", h11=h, workers=WORKERS)
        run_preparation(h, folder)
        if STOP.exists():
            update(state="paused", h11=h)
            return
        validate(folder, h, spec)
        if not (folder / "manifest.json").is_file():
            raise RuntimeError("Geometry settings were not written")
        for attempt in range(2):
            start = len(list(folder.glob("partial_geometries/polytope_*/triangulation_*.npz")))
            if start >= 1000 or not enough_disk():
                break
            update(state="targeted", h11=h, workers=WORKERS, attempt=attempt + 1, saved=start)
            targeted.targeted_prepare(folder, h, WORKERS, STOP, enough_disk,
                                      timeout_scale=4 if h >= 80 else 2)
            saved = len(list(folder.glob("partial_geometries/polytope_*/triangulation_*.npz")))
            if saved == start:
                break
        if not enough_disk():
            update(state="paused" if STOP.exists() else "storage guard", h11=h)
            return
        update(state="solving", h11=h, workers=WORKERS)
        row = seal(h, folder, stage, sample_hash)
        update(state="sealed", h11=h, geometries=row["geometries"])
    update(state="finished")


def main():
    if socket.gethostname().split(".")[0] != "sirius6":
        raise RuntimeError("Unexpected host")
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("capacity", "run", "status", "launch", "check"))
    args = parser.parse_args()
    if args.operation == "capacity":
        print(json.dumps(capacity()))
    elif args.operation == "status":
        print(json.dumps(status()))
    elif args.operation == "check":
        plan = json.loads((DATA / "queue.json").read_text())
        for spec in plan:
            validate(DATA / f"h{spec['h11']:03d}", spec["h11"], spec)
        print(json.dumps({"validated": len(plan), "workers": WORKERS}))
    elif args.operation == "launch":
        with exclusive():
            if STOP.exists() or not capacity()["ready"]:
                print(json.dumps({"started": False, "reason": "paused or occupied"}))
                return
            with (ROOT / "production.log").open("a") as log:
                proc = subprocess.Popen(["nice", "-n", "10", sys.executable, "-u", __file__, "run"],
                                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            print(json.dumps({"started": True, "pid": proc.pid}))
    else:
        with (ROOT / "runner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            def pause(signum, frame):
                STOP.touch()
            signal.signal(signal.SIGTERM, pause)
            signal.signal(signal.SIGINT, pause)
            try:
                execute()
            except BaseException as error:
                update(state="error", error=str(error))
                raise


if __name__ == "__main__":
    main()
