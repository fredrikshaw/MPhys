"""Download immutable Sirius6 publications and verify before refreshing the plot."""
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from zipfile import BadZipFile

from handoff import ROOT, remote, transfer, sha256
from import_result import import_result
import run_sweep as sweep

DYNAMIC = ROOT / "dynamic"
RECEIPTS = DYNAMIC / "verified.json"
STOP = ROOT / "pause"
PROBE = """python - <<'PY'
import json,os
from pathlib import Path
s=json.loads(Path("dynamic_status.json").read_text())
try:
    os.kill(s["pid"], 0)
except ProcessLookupError:
    s["running"]=False
else:
    s["running"]=True
s["snapshots"]={p.parent.name: json.loads(p.read_text()) for p in Path("snapshots").glob("h???/latest.json")}
print(json.dumps(s))
PY"""


def download_case(label, row):
    h = row["h11"]
    gen = row["generation"]
    if label != f"h{h:03d}" or not gen.isdecimal() or not 1 <= h <= 100:
        raise ValueError("Invalid data generation")
    path = f"snapshots/{label}/{gen}"
    if not sweep.can_write(500_000_000):
        raise OSError("Storage guard reached")
    parent = DYNAMIC / label
    parent.mkdir(exist_ok=True)
    tmp = parent / (gen + ".part")
    final = parent / gen
    if not final.is_dir():
        tmp.mkdir(exist_ok=True)
        # scp truncates and seeks while writing. Verify its local output before
        # placing an immutable copy in the cloud-synced project.
        with tempfile.TemporaryDirectory(prefix="sirius6-receive-") as directory:
            stage = Path(directory)
            transfer(stage/"SHA256SUMS", path+"/SHA256SUMS", get=True)
            names = {f"{label}_geometries.zip", f"{label}_masses.npz", "run.json"}
            hashes = {line.split()[1]:line.split()[0] for line in (stage/"SHA256SUMS").read_text().splitlines()}
            if set(hashes) != names:
                raise ValueError("Unexpected Sirius6 result names")
            for name, digest in hashes.items():
                target = tmp / name
                if not target.exists() or sha256(target) != digest:
                    transfer(stage/name, path + "/" + name, get=True)
                    if sha256(stage/name) != digest:
                        raise OSError("Transferred file failed checksum verification")
                    staged = tmp / (name + ".verified")
                    shutil.copyfile(stage/name, staged)
                    staged.replace(target)
                if sha256(target) != digest:
                    raise OSError("Saved file failed checksum verification")
            shutil.copyfile(stage/"SHA256SUMS", tmp/"SHA256SUMS")
        if json.loads((tmp/"run.json").read_text()) != row:
            raise ValueError("Result changed while transferring")
        tmp.rename(final)
    result = import_result(final, h)
    receipt = sweep.read_json(RECEIPTS, {})
    receipt[label] = dict(generation=gen, time=time.time(), result=result,
                          sha256=(final/"SHA256SUMS").read_text())
    sweep.atomic_json(RECEIPTS, receipt)
    print(f"Verified {label}, {result['geometries']}/{result['target_geometries']}, {result['status']}", flush=True)
    # Only discard superseded transfer copies after the published files are verified.
    for prior in parent.iterdir():
        if prior != final and (prior.name.isdecimal() or prior.name.removesuffix(".part").isdecimal()):
            if prior.is_dir() and not prior.is_symlink():
                shutil.rmtree(prior)


def main():
    DYNAMIC.mkdir(exist_ok=True)
    with (ROOT / "handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (DYNAMIC / "reload").exists():
            try:
                if STOP.exists():
                    remote("touch pause_dynamic")
                info = json.loads(remote(PROBE))
                sweep.atomic_json(DYNAMIC / "status.json", dict(updated=time.time(), remote=info))
                verified = sweep.read_json(RECEIPTS, {})
                errors = {}
                for label,row in sorted(info["snapshots"].items(), key=lambda item: int(item[1]["generation"])):
                    if verified.get(label,{}).get("generation") == row["generation"]:
                        continue
                    try:
                        download_case(label,row)
                    except (OSError, ValueError, RuntimeError, KeyError, BadZipFile,
                            AssertionError, subprocess.SubprocessError) as exc:
                        errors[label] = str(exc)
                        print("Retrying",label,str(exc),flush=True)
                sweep.atomic_json(DYNAMIC / "transfer_errors.json", errors)
                if not info["running"] and info["state"] in ("paused","finished") and not errors:
                    return
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                print("Connection or transfer retry",str(exc),flush=True)
            time.sleep(60)


if __name__ == "__main__":
    main()
