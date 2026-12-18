"""Package unfinished Vienna cases for a fresh Sirius6 work directory, offline.

Only the tar contains the new queue. The published data and the historical
dynamic_queue.json stay untouched. Extract in an empty directory so stale
snapshots cannot take precedence over the packaged results.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent.parent / "data"
BUNDLE = ROOT.parent / "bundle" / "massdist_sirius_h75_checkpointed"


def add(tar, path, raw):
    info = tarfile.TarInfo(str(path))
    info.mode = 0o600
    info.size = len(raw)
    tar.addfile(info, io.BytesIO(raw))


def add_case(tar, h, row):
    label = f"h{h:03d}"
    counters = json.loads((DATA / "inputs" / f"{label}_next_attempts.json").read_text())
    if set(counters) != {f"polytope_{i:04d}" for i in range(100)} or any(
        type(n) is not int or n < 0 for n in counters.values()
    ):
        raise ValueError(f"Invalid retry counters for {label}")

    with ZipFile(DATA / f"{label}_geometries.zip") as archive:
        source = json.loads(archive.read("sample_source.json"))
        sample = json.loads(archive.read("polytopes.json"))
        manifest = json.loads(archive.read("manifest.json"))
        digest = hashlib.sha256(json.dumps(sample["vertices"], separators=(",", ":")).encode()).hexdigest()
        if (source["catalogue"] != "Kreuzer–Skarke Vienna query" or source["limit"] != 800
                or sample["request"] != dict(h11=h, limit=100, seed=0, source=None)
                or len(sample["vertices"]) != 100 or manifest["h11"] != h
                or digest != manifest["sample_sha256"] or digest != row["sample_sha256"]):
            raise ValueError(f"Inconsistent Vienna selection for {label}")
        for key, name in (("preparation_sha256", "massdist_array.py"), ("code_sha256", "MassDist.py")):
            if hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() != manifest[key]:
                raise ValueError(f"{name} differs from the version used for {label}")
        names = archive.namelist()
        count = sum(Path(name).match("partial_geometries/polytope_*/triangulation_*.npz") for name in names)
        if len(names) != len(set(names)) or count != row["geometries"] or count != row["saved_geometries"]:
            raise ValueError(f"Inconsistent checkpoint inventory for {label}")
        for item in archive.infolist():
            path = Path(item.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe archive member {item.filename}")
            if not item.is_dir() and path.name != "dynamic_attempt.txt":
                add(tar, f"project/{label}/{item.filename}", archive.read(item))

    for polytope, n in sorted(counters.items()):
        add(tar, f"project/{label}/partial_geometries/{polytope}/dynamic_attempt.txt", str(n).encode())
    masses = DATA / f"{label}_masses.npz"
    with ZipFile(masses) as archive:
        if row["mass_file"] != masses.name or archive.testzip() is not None:
            raise ValueError(f"Invalid mass archive for {label}")
    add(tar, f"results/{label}/{masses.name}", masses.read_bytes())
    return digest


def prepare(output=ROOT / "dynamic_inputs.tar.gz"):
    status = json.loads((DATA / "status.json").read_text())
    cases = sorted(int(h) for h, row in status.items()
                   if row["status"] == "partial" and row.get("sample_catalogue") == "vienna")
    if not cases:
        raise ValueError("There are no unfinished Vienna cases to stage.")
    # Match the two local recovery lanes. Idle slots may work on either queue.
    plan = dict(completion=cases[::2], infill=cases[1::2], workers_per_queue=64,
                previous={h: status[str(h)]["geometries"] for h in cases})
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new --output path to preserve {output}")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        pending = Path(temp) / "dynamic_inputs.tar.gz"
        with tarfile.open(pending, "w:gz", compresslevel=1) as tar:
            plan["sample_sha256"] = {h: add_case(tar, h, status[str(h)]) for h in cases}
            add(tar, "dynamic_queue.json", (json.dumps(plan, indent=2) + "\n").encode())
            for name in ("dynamic_runner.py", "dynamic_worker.py", "snapshot.py", "sirius_env.sh"):
                add(tar, name, (ROOT / name).read_bytes())
            for name in ("publish.py", "small_completion.py", "targeted.py"):
                add(tar, name, (ROOT.parent / name).read_bytes())
            for path in sorted(BUNDLE.glob("*.py")):
                add(tar, f"bundle/{path.name}", path.read_bytes())
        os.link(pending, output)
    print(f"Staged {plan['previous']} in {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dynamic_inputs.tar.gz")
    prepare(parser.parse_args().output)
