"""Move a quiescent Vienna run to Sirius6 and retrieve each verified case."""
from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time

import run_sweep as sweep
import vienna_reruns as vienna

ROOT = Path(__file__).resolve().parent


def connection():
    host = os.environ.get("MASSDIST_SSH_HOST", "")
    directory = os.environ.get("MASSDIST_REMOTE_DIR", "")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", host):
        raise ValueError("Configure MASSDIST_SSH_HOST for your SSH destination.")
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", directory) or ".." in Path(directory).parts:
        raise ValueError("Configure MASSDIST_REMOTE_DIR with your private working directory.")
    return host, directory


OPTIONS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectionAttempts=1", "-o", "ConnectTimeout=15",
           "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]
STATE = ROOT / "handoff.json"
PAUSE = ROOT / "pause"
REQUEST = ROOT / "upload.tar.gz"
INCOMING = ROOT / "incoming"
TRANSFER = ROOT / "synchronised.json"
CONTROL = ROOT / "ownership.json"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def send_status(phase, **kwargs):
    fields = {"phase": phase, "updated": time.time(), **kwargs}
    sweep.atomic_json(STATE, fields)
    print(json.dumps(fields), flush=True)


def transfer(local, name, *, get=False):
    if not re.fullmatch(r"[a-zA-Z0-9_./-]+", name) or ".." in name:
        raise ValueError("Invalid transfer name")
    host, directory = connection()
    remote = f"{host}:{directory}/{name}"
    paths = [remote, str(local)] if get else [str(local), remote]
    subprocess.run(["/usr/bin/scp", "-q", *OPTIONS, *paths], check=True, timeout=900)


def remote(script, timeout=120):
    host, directory = connection()
    payload = f"set -eu\ncd {shlex.quote(directory)}\nsource ./sirius_env.sh\n" + script + "\n"
    result = subprocess.run(["/usr/bin/ssh", "-T", *OPTIONS, host, "bash --noprofile --norc -s"],
                            text=True, input=payload, capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"SSH failed ({result.returncode}): {result.stderr[-1000:]}")
    return result.stdout.strip()


def operation(name):
    if name not in ("capacity", "status", "launch", "check"):
        raise ValueError("Unknown operation")
    return json.loads(remote(f"python cluster_runner.py {name}").splitlines()[-1])


def build_upload():
    # Only send verified Vienna inputs, immutable checkpoints and retry records.
    _, replacements = vienna.configured_groups()
    required = [h for h in replacements if not vienna.promoted(h)] + vienna.missing_infill()
    if not required or len(set(required)) != len(required):
        raise RuntimeError(f"Unexpected pending list {required}")
    if not sweep.can_write(1_000_000_000):
        raise OSError("Local storage guard reached")
    rows = []
    temporary = REQUEST.with_suffix(".part")
    with tarfile.open(temporary, "w:gz", compresslevel=2) as archive:
        for h in required:
            folder = vienna.CASES / f"vienna_h{h:03d}"
            data = json.loads((folder / "polytopes.json").read_text())
            source = json.loads((folder / "sample_source.json").read_text())
            identity = hashlib.sha256(json.dumps(data["vertices"], separators=(",", ":")).encode()).hexdigest()
            if (source["catalogue"] != "Kreuzer–Skarke Vienna query" or source["limit"] != 800
                    or source["favorable_selected"] != 100 or len(data["vertices"]) != 100
                    or data["request"] != {"h11": h, "seed": 0, "limit": 100, "source": None}):
                raise ValueError(f"Unexpected sample for h11={h}")
            spec = {"h11": h, "sample": identity, "prefix": source["ordered_prefix_sha256"],
                    "checkpoints": sweep.checkpoint_count(folder)}
            rows.append(spec)
            sources = [folder/"polytopes.json", folder/"sample_source.json"]
            if (folder/"manifest.json").is_file():
                plan = json.loads((folder/"manifest.json").read_text())
                if plan["sample_sha256"] != identity:
                    raise ValueError("Sample and geometry digest differ")
                sources.append(folder/"manifest.json")
                sources.extend(folder.glob("geometry_logs/*.log"))
                sources.extend(folder.glob("partial_geometries/polytope_*/next_attempt.txt"))
                sources.extend(folder.glob("partial_geometries/polytope_*/triangulation_*.npz"))
            elif spec["checkpoints"]:
                raise ValueError("Checkpoints have no manifest")
            for path in sources:
                if not path.is_file() or path.is_symlink():
                    raise ValueError("Expected regular source files")
                archive.add(path, arcname=f"project/h{h:03d}/{path.relative_to(folder).as_posix()}")
            # Existing masses are keyed by individual triangulation and full sample hash.
            cache = vienna.ISOLATED / f"h{h:03d}_masses.npz"
            if cache.exists() and spec["checkpoints"]:
                archive.add(cache, arcname=f"results/h{h:03d}/{cache.name}")
        payload = json.dumps(rows, indent=2).encode()
        info = tarfile.TarInfo("project/queue.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    temporary.replace(REQUEST)
    sweep.atomic_json(ROOT / "queue.json", rows)
    return rows


def upload_and_check():
    rows = build_upload()
    send_status("uploading", cases=len(rows), checkpoints=sum(r["checkpoints"] for r in rows))
    transfer(REQUEST, "input.tar.gz.part")
    code = f"""echo '{sha256(REQUEST)}  input.tar.gz.part' | sha256sum -c -
mv input.tar.gz.part input.tar.gz
tar -xzf input.tar.gz
python cluster_runner.py check"""
    output = remote(code, timeout=300)
    print(output, flush=True)
    if json.loads(output.splitlines()[-1])["validated"] != len(rows):
        raise ValueError("Incomplete input transfer")
    return rows


def retrieve(h):
    from import_result import import_result
    label = f"h{h:03d}"
    folder = INCOMING / label
    folder.mkdir(parents=True, exist_ok=True)
    transfer(folder / "SHA256SUMS", f"results/{label}/SHA256SUMS", get=True)
    checks = {line.split()[1]: line.split()[0] for line in (folder/"SHA256SUMS").read_text().splitlines()}
    if set(checks) != {f"{label}_masses.npz", f"{label}_geometries.zip", "run.json"}:
        raise ValueError("Unexpected result file list")
    for name, expected in checks.items():
        target = folder / name
        if target.is_file() and sha256(target) == expected:
            continue
        tmp = target.with_suffix(target.suffix+".part")
        transfer(tmp, f"results/{label}/{name}", get=True)
        if sha256(tmp) != expected:
            raise ValueError(f"{name}: checksum mismatch, will retry")
        tmp.replace(target)
    row = import_result(folder, h, lock_held=True)
    receipt = sweep.read_json(TRANSFER, {})
    receipt[label] = dict(verified=time.time(), checksums=checks, result=row)
    sweep.atomic_json(TRANSFER, receipt)
    print(f"Saved and verified h11={h} locally: {row}", flush=True)


def check_results():
    state = operation("status")
    send_status("Sirius6", remote=state)
    receipts = sweep.read_json(TRANSFER, {})
    for label in state.get("sealed", []):
        if not re.fullmatch("h[0-9]{3}", label):
            raise ValueError("Unexpected case identifier")
        if label not in receipts:
            if not sweep.can_write(1_000_000_000):
                raise OSError("Local storage guard reached")
            retrieve(int(label[1:]))
    return state


def wait_for_pause():
    vienna.STOP.touch()
    send_status("checkpointing Mac")
    while not PAUSE.exists():
        with (sweep.RUNTIME / "sweep.lock").open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                pass
        time.sleep(5)


def run_local():
    # An interrupted handoff can be retried from the same durable files.
    with (sweep.RUNTIME / "sweep.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if PAUSE.exists():
            return
        vienna.STOP.unlink(missing_ok=True)
        log = Path(tempfile.gettempdir()) / f"massdist-vienna-run-{os.getuid()}.log"
        with log.open("a") as output:
            subprocess.Popen([sys.executable, "-u", str(sweep.RUNTIME / "vienna_reruns.py"), "--after-active"],
                             stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(3)


def monitor():
    ready_since = None
    while True:
        owner = sweep.read_json(CONTROL, {"machine":"Mac"})["machine"]
        if PAUSE.exists():
            if owner in ("Sirius6", "launching"):
                remote("touch pause")
            send_status("paused")
            return
        delay = 300
        try:
            if owner == "Mac":
                if vienna.STOP.exists():
                    send_status("paused")
                    return
                run_local()
                available = operation("capacity")
                send_status("Mac computing, waiting for Sirius6", capacity=available)
                if not available["ready"]:
                    ready_since = None
                elif ready_since is None:
                    ready_since = time.monotonic()
                    delay = 90
                elif time.monotonic() - ready_since >= 60:
                    sweep.atomic_json(CONTROL, {"machine": "transferring"})
                    wait_for_pause()
                    delay = 1
            elif owner == "transferring":
                wait_for_pause()
                if PAUSE.exists():
                    continue
                with (sweep.RUNTIME / "sweep.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    upload_and_check()
                sweep.atomic_json(CONTROL, {"machine":"launching"})
                delay = 1
            elif owner == "launching":
                state = operation("status")
                if state["running"] or state["state"] != "new":
                    sweep.atomic_json(CONTROL, {"machine":"Sirius6"})
                else:
                    result = operation("launch")
                    if result["started"]:
                        sweep.atomic_json(CONTROL, {"machine":"Sirius6", "pid":result["pid"]})
                        send_status("launched", remote=result)
                    else:
                        sweep.atomic_json(CONTROL, {"machine":"Mac"})
                        run_local()
                        ready_since = None
                delay = 15
            elif owner == "Sirius6":
                with (sweep.RUNTIME / "sweep.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    state = check_results()
                if not state["running"] and state["state"] == "finished":
                    send_status("finished", transferred=len(sweep.read_json(TRANSFER, {})))
                    return
                if not state["running"] and state["state"] in ("paused", "storage guard"):
                    return
                if not state["running"]:
                    print("Remote run exited; inspecting capacity for resumption.", flush=True)
                    if operation("capacity")["ready"]:
                        print(operation("launch"), flush=True)
                delay = 180
            else:
                raise ValueError("Unknown handoff state")
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError, AssertionError) as exc:
            send_status("retry", machine=owner, error=str(exc))
            if owner == "transferring" and not PAUSE.exists():
                sweep.atomic_json(CONTROL, {"machine":"Mac"})
                run_local()
                ready_since = None
            delay = 120
        for _ in range(delay):
            if PAUSE.exists():
                break
            time.sleep(1)


if __name__ == "__main__":
    connection()
    with (ROOT / "handoff.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor()
