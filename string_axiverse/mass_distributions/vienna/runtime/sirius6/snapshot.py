"""Publish immutable, internally consistent Sirius6 spectrum generations."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import socket
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from publish import _write_json


CHECKPOINT = re.compile(r"partial_geometries/polytope_(\d{4})/triangulation_[0-9a-f]{64}\.npz")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _archive(path, run, names, counts, targets, metadata):
    """Only include checkpoint IDs that were available in the solved snapshot."""
    coverage = run / "triangulation_coverage.json"
    if np.any(targets < metadata["triangulations"]) and not coverage.is_file():
        raise ValueError("A reduced geometry target requires an enumeration certificate")
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=3, strict_timestamps=False) as archive:
        for name in ("manifest.json", "polytopes.json", "sample_source.json"):
            archive.write(run / name, name)
        for name in names:
            archive.write(run / name, name)
        for log in sorted((run / "geometry_logs").glob("*.log")):
            if re.fullmatch(r"[a-zA-Z0-9_.-]+\.log", log.name):
                archive.write(log, log.relative_to(run).as_posix())
        for counter in sorted((run / "partial_geometries").glob("polytope_*/next_attempt.txt")):
            archive.write(counter, counter.relative_to(run).as_posix())
        for name in ("prepare.log", "mass_errors.json"):
            if (run / name).is_file():
                archive.write(run / name, name)
        if coverage.is_file():
            rows = json.loads(coverage.read_text())
            for index, (row, target, count) in enumerate(zip(rows, targets, counts, strict=True)):
                if row["polytope"] != index or row["target"] != target:
                    raise ValueError(f"Invalid triangulation target at polytope {index}")
                # Geometry generation can run ahead of the mass solves. Retain
                # the full certificate but count only the archived geometries.
                row["saved"] = int(count)
            archive.writestr(coverage.name, json.dumps(rows, indent=2) + "\n")
    with ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise OSError("Geometry snapshot failed its integrity check")


def write_snapshot(root: Path, run: Path, h: int, entries: dict[str, np.ndarray],
                   targets: list[int]) -> dict:
    """Build a generation privately, then atomically publish its location."""
    root, run = Path(root), Path(run)
    settings = json.loads((run / "manifest.json").read_text())
    targets = np.asarray(targets, dtype=int)
    if (not entries or settings["h11"] != h or targets.shape != (settings["polytopes"],)
            or np.any(targets < 1) or np.any(targets > settings["triangulations"])):
        raise ValueError("Expected solved geometries and consistent per-polytope targets")

    names = sorted(entries)
    indices = Counter()
    for name in names:
        match = CHECKPOINT.fullmatch(name)
        if not match or int(match[1]) >= len(targets):
            raise ValueError(f"Unexpected checkpoint name: {name}")
        indices[int(match[1])] += 1
    counts = np.array([indices[i] for i in range(len(targets))], dtype=int)
    if np.any(counts > targets):
        raise ValueError("Snapshot exceeds the geometry cap for a polytope")
    masses = np.asarray([entries[name] for name in names], dtype=float)
    if masses.shape != (len(names), h) or np.isinf(masses).any() or (masses < 0).any():
        raise ValueError(f"Invalid mass array for h11={h}")

    label = f"h{h:03d}"
    parent = root / "snapshots" / label
    parent.mkdir(parents=True, exist_ok=True)
    latest = parent / "latest.json"
    mass_name = f"{label}_masses.npz"
    archive_name = f"{label}_geometries.zip"
    previous = None
    if latest.exists():
        record = json.loads(latest.read_text())
        previous = record["generation"]
        if not previous.isdecimal() or record["sample_sha256"] != settings["sample_sha256"]:
            raise ValueError("Incompatible previous snapshot")
        with np.load(parent / previous / mass_name, allow_pickle=False) as old:
            if not set(old["checkpoint_paths"].tolist()).issubset(entries):
                raise ValueError("Snapshot would discard previously published geometry IDs")
    generation = str(max(time.time_ns(), int(previous or 0) + 1))
    row = dict(
        generation=generation, h11=h, host=socket.gethostname(), sample_sha256=settings["sample_sha256"],
        mass_file=mass_name, geometries=len(names), saved_geometries=len(names),
        requested_polytopes=len(targets), represented_polytopes=len(indices),
        target_geometries=int(targets.sum()),
        status="complete" if np.array_equal(counts, targets) else "partial",
    )
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=parent) as directory:
        stage = Path(directory)
        _archive(stage / archive_name, run, names, counts, targets, settings)
        np.savez_compressed(
            stage / mass_name, masses_ev=masses.ravel(), h11=h, polytopes=len(indices),
            checkpoint_paths=np.asarray(names), geometries_per_polytope=counts,
            precision_dps=settings["precision_dps"], planck_mass_ev=settings["planck_mass_ev"],
            kinetic_mass_factor=settings["kinetic_mass_factor"], W0=settings["W0"],
            cone_scale=1, sample_sha256=settings["sample_sha256"],
        )
        _write_json(stage / "run.json", row)
        sums = "".join(f"{_digest(stage / name)}  {name}\n"
                       for name in (archive_name, mass_name, "run.json"))
        (stage / "SHA256SUMS").write_text(sums)
        stage.rename(parent / generation)
    _write_json(latest, row)
    # Leave the prior generation available for transfers already in flight.
    for old in parent.iterdir():
        if (old.name.isdecimal() and old.name not in (generation, previous)
                and old.is_dir() and (old / "SHA256SUMS").is_file()):
            shutil.rmtree(old)
    return row
