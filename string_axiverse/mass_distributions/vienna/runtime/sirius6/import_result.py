"""Validate and publish one returned Sirius6 Vienna run on the Mac."""
import argparse
from collections import Counter
from contextlib import nullcontext
import fcntl
import hashlib
import io
import json
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import publish
from resample_publication import _render_staged, _sample_digest, _verified_clone, publish_resampled
import run_sweep as sweep
from small_completion import _valid_certificate
import vienna_reruns as vienna


VIENNA = "Kreuzer–Skarke Vienna query"
CORNELL = "KS Cornell full favorable N-lattice population"
UNLABELLED = {10, 15, 25}
CHECKPOINT = re.compile(r"partial_geometries/polytope_(\d{4})/triangulation_([0-9a-f]{64})\.npz")
RETRY = re.compile(r"partial_geometries/polytope_(\d{4})/next_attempt\.txt")
LOG = re.compile(r"geometry_logs/[a-zA-Z0-9_.-]+\.log")
METADATA = {"manifest.json", "sample_source.json", "polytopes.json", "prepare.log",
            "mass_errors.json", "triangulation_coverage.json"}


def _digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_transfer(directory, files):
    checksums = directory / "SHA256SUMS"
    if not checksums.is_file():
        raise ValueError("Missing Sirius6 SHA256SUMS")
    expected = {}
    for line in checksums.read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        name = name.removeprefix("*").removeprefix("./")
        if name in expected or not re.fullmatch("[0-9a-f]{64}", checksum):
            raise ValueError("Invalid or duplicate checksum")
        expected[name] = checksum
    for file in files:
        if file.is_symlink() or not file.is_file() or expected.get(file.name) != _digest(file):
            raise ValueError(f"Transfer verification failed for {file.name}")


def _check_archive(z, h):
    names = set()
    checkpoints = {}
    for entry in z.infolist():
        name = entry.filename
        kind = stat.S_IFMT(entry.external_attr >> 16)
        match = CHECKPOINT.fullmatch(name)
        if (name.casefold() in names or kind not in (0, stat.S_IFREG)
                or not (match or RETRY.fullmatch(name) or LOG.fullmatch(name) or name in METADATA)):
            raise ValueError(f"Unexpected or duplicate archive entry {name!r}")
        names.add(name.casefold())
        if match:
            checkpoints[name] = int(match[1])
    settings = json.loads(z.read("manifest.json"))
    expected = {
        "h11": h, "polytopes": 100, "triangulations": 10, "seed": 0, "precision_dps": 140,
        "cytools": "1.4.12",
        "planck_mass_ev": 2.435e27, "kinetic_mass_factor": 0.5, "W0": 1.0,
        "geometry_options": {"cone_kind": "union", "cone_solver": "cvxopt", "triangulation_sampler": "fair"},
        "code_sha256": _digest(sweep.BUNDLE / "MassDist.py"),
        "preparation_sha256": _digest(sweep.BUNDLE / "massdist_array.py"),
    }
    for key, value in expected.items():
        if settings.get(key) != value:
            raise ValueError(f"Sirius6 manifest mismatch for {key}")
    sample = json.loads(z.read("polytopes.json"))
    source = json.loads(z.read("sample_source.json"))
    digest = hashlib.sha256(json.dumps(sample["vertices"], separators=(",", ":")).encode()).hexdigest()
    if (source.get("catalogue") != VIENNA or source.get("downloaded_records") != 800
            or source.get("limit") != 800 or source.get("favorable_selected") != 100
            or sample.get("request") != {"h11": h, "limit": 100, "seed": 0, "source": None}
            or settings.get("sample_sha256") != digest or len(sample["vertices"]) != 100):
        raise ValueError("Invalid Vienna selection or sample digest")
    counts = Counter(checkpoints.values())
    if not counts or max(counts) >= 100 or max(counts.values()) > 10:
        raise ValueError("Invalid polytope index or too many triangulations")
    if z.testzip() is not None:
        raise ValueError("Geometry archive failed CRC validation")
    return settings, checkpoints


def _targets(z, settings, checkpoints):
    """Only a matching enumeration certificate can lower a polytope's cap."""
    cap = settings["triangulations"]
    targets = [cap] * settings["polytopes"]
    if settings["h11"] not in range(6, 10) or "triangulation_coverage.json" not in z.namelist():
        return targets
    rows = json.loads(z.read("triangulation_coverage.json"))
    if len(rows) != len(targets):
        raise ValueError("Incomplete triangulation coverage table")
    saved = [set() for _ in targets]
    for name, index in checkpoints.items():
        saved[index].add(CHECKPOINT.fullmatch(name)[2])
    for index, row in enumerate(rows):
        target = row.get("target")
        # Targeted retries can have saved more since this certificate was issued.
        if (row.get("polytope") != index or type(target) is not int or not 0 < target <= cap
                or not 0 <= row["saved"] <= len(saved[index]) <= target):
            raise ValueError(f"Inconsistent triangulation coverage for polytope {index}")
        if target < cap:
            proof = row.get("certificate")
            if (not _valid_certificate(proof, index, settings["sample_sha256"], saved[index], cap)
                    or len(proof["frst_ids"]) != target or row.get("eligible") != target
                    or not all(re.fullmatch("[0-9a-f]{64}", key) for key in proof["frst_ids"])):
                raise ValueError(f"Unverified reduced triangulation target for polytope {index}")
            targets[index] = target
    return targets


def _check_geometry(raw, name, h):
    with np.load(io.BytesIO(raw), allow_pickle=False) as cp:
        if (cp["triangulation_id"].item() != CHECKPOINT.fullmatch(name)[2]
                or cp["tau"].shape != (h,) or cp["metric"].shape != (h, h)
                or cp["q"].ndim != 2 or cp["q"].shape[1] != h or cp["volume"].item() <= 0
                or not all(np.isfinite(cp[field]).all() for field in ("q", "tau", "metric", "volume"))):
            raise ValueError(f"Invalid geometry in {name}")


def _check_local_inputs(run, z, checkpoints, h):
    canonical = sweep.OUT / f"h{h:03d}_geometries.zip"
    staged = vienna.ISOLATED / canonical.name
    sample_verified = False
    source = json.loads(z.read("sample_source.json"))
    polytopes = json.loads(z.read("polytopes.json"))
    for path in (canonical, staged):
        if not path.is_file():
            continue
        with ZipFile(path) as old:
            if h in UNLABELLED and path == canonical and "sample_source.json" not in old.namelist():
                if not (run / "polytopes.json").is_file() or not (run / "sample_source.json").is_file():
                    raise ValueError("A new local Vienna sample is required for this replacement")
                continue
            old_source = json.loads(old.read("sample_source.json"))
            if h in (90, 95) and path == canonical and old_source.get("catalogue") == CORNELL:
                continue
            # Older Vienna samples have no prefix hash. Exact vertices and all
            # original provenance fields must match even if the sender added more.
            if (json.loads(old.read("polytopes.json")) != polytopes
                    or any(source.get(key) != value for key, value in old_source.items())):
                raise ValueError(f"Archive is for another sample: {path}")
            sample_verified = True
            for name in old.namelist():
                if CHECKPOINT.fullmatch(name) and (name not in checkpoints or old.read(name) != z.read(name)):
                    raise ValueError(f"Prior archived geometry is missing or altered: {name}")
    if (run / "polytopes.json").exists() and publish._read_json(run / "polytopes.json") != polytopes:
        raise ValueError("The returned vertices differ from the local Vienna input")
    for key, value in publish._read_json(run / "sample_source.json").items():
        if source.get(key) != value:
            raise ValueError(f"The returned sample differs from the local {key} field")
    if not sample_verified and not all((run / key).is_file() for key in ("sample_source.json", "polytopes.json")):
        raise ValueError("No independent local sample for this Hodge number")
    local_manifest = run / "manifest.json"
    if local_manifest.exists() and json.loads(local_manifest.read_text()) != json.loads(z.read("manifest.json")):
        raise ValueError("Local and remote geometry manifests differ")
    for local in publish._checkpoint_paths(run):
        if local.relative_to(run).as_posix() not in checkpoints:
            raise ValueError(f"Missing local checkpoint {local.name}")
    for name in checkpoints:
        raw = z.read(name)
        _check_geometry(raw, name, h)
        local = run / name
        if local.exists() and local.read_bytes() != raw:
            raise ValueError(f"Checkpoint content mismatch for {name}")


def _check_masses(directory, h, settings, checkpoints):
    path = directory / f"h{h:03d}_masses.npz"
    with np.load(path, allow_pickle=False) as data:
        for key in ("sample_sha256", "h11", "precision_dps", "planck_mass_ev", "kinetic_mass_factor", "W0"):
            if data[key].item() != settings[key]:
                raise ValueError(f"Returned mass settings differ for {key}")
        names = data["checkpoint_paths"].tolist()
        values = data["masses_ev"]
        if (data["cone_scale"].item() != 1 or len(names) != len(set(names))
                or not names or not set(names) <= checkpoints.keys() or values.shape != (len(names) * h,)
                or np.isinf(values).any() or (values < 0).any() or not np.any(values > 0)):
            raise ValueError("Mass values, dimensions, or checkpoint identities are inconsistent")
        counts = np.bincount([checkpoints[name] for name in names], minlength=100)
        if (not np.array_equal(counts, data["geometries_per_polytope"])
                or data["polytopes"].item() != np.count_nonzero(counts)):
            raise ValueError("Mass and geometry counts disagree")
    returned = publish._previous_masses(directory, h, settings)
    if len(returned) != len(names):
        raise ValueError("Cannot load the Sirius6 mass cache")
    for folder in (sweep.OUT, vienna.ISOLATED):
        previous = publish._previous_masses(folder, h, settings)
        for name, modes in previous.items():
            if name not in returned or not np.allclose(modes, returned[name], rtol=1e-11, atol=0, equal_nan=True):
                raise ValueError(f"Sirius6 result omits or changes previously solved masses for {name}")
    return returned


def _merge(run, z):
    for entry in z.infolist():
        path = run / entry.filename
        if path.exists() and entry.filename != "triangulation_coverage.json":
            if not RETRY.fullmatch(entry.filename) or int(path.read_text()) >= int(z.read(entry)):
                continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with publish._temporary(path) as tmp:
            tmp.write_bytes(z.read(entry))
            tmp.replace(path)


def _preserve_unlabelled(out, h, settings, original_row):
    """Retain the three pre-ledger baselines without guessing the sampling source."""
    label = f"h{h:03d}"
    target = out / "previous_samples" / "unlabelled"
    archive = out / f"{label}_geometries.zip"
    mass = out / "previous_samples" / "unlabelled" / f"h{h}_local_masses.npz"
    record = target / f"{label}_original.json"
    if record.exists():
        previous = publish._read_json(record)
        if (_digest(target / archive.name) != previous["archive_sha256"]
                or _digest(target / mass.name) != previous["mass_sha256"]
                or previous["sample_sha256"] == settings["sample_sha256"]):
            raise ValueError(f"Invalid unlabelled baseline backup for {label}")
        return previous
    with ZipFile(archive) as old:
        manifest = json.loads(old.read("manifest.json"))
        old_digest = _sample_digest(json.loads(old.read("polytopes.json")))
        if ("sample_source.json" in old.namelist() or old.testzip() is not None
                or old_digest != manifest["sample_sha256"] or old_digest == settings["sample_sha256"]):
            raise ValueError(f"Expected a distinct, unlabelled local archive for {label}")
        counts = Counter(int(match[1]) for name in old.namelist() if (match := CHECKPOINT.fullmatch(name)))
    metrics = publish._read_json(out / "spectrum_metrics.json").get(str(h))
    with np.load(mass, allow_pickle=False) as data:
        fields = ("h11", "precision_dps", "planck_mass_ev", "kinetic_mass_factor", "W0")
        if (any(data[field].item() != manifest[field] or manifest[field] != settings[field] for field in fields)
                or data["sample_sha256"].item() != old_digest or not metrics
                or not np.array_equal(data["geometries_per_polytope"], [counts[i] for i in range(100)])
                or data["masses_ev"].size != h * sum(counts.values())
                or metrics["geometries"] != sum(counts.values()) or metrics["polytopes"] != len(counts)):
            raise ValueError(f"Original {label} archive, masses and metrics disagree")
    target.mkdir(parents=True, exist_ok=True)
    _verified_clone(archive, target / archive.name, allow_link=False)
    _verified_clone(mass, target / mass.name, allow_link=False)
    previous = {"sample_sha256": old_digest, "status": original_row, "metrics": metrics,
                "archive_sha256": _digest(archive), "mass_sha256": _digest(mass)}
    publish._write_json(record, previous)
    return previous


def _publish_unlabelled(out, run, h, settings, targets):
    """Stage and render the new sample before replacing a pre-ledger baseline."""
    label = f"h{h:03d}"
    isolated = vienna.ISOLATED
    isolated.mkdir(parents=True, exist_ok=True)
    with patch.object(publish, "_render_plot", lambda *_: None):
        row = publish.publish_case(isolated, run, h, targets, workers=1)
    row.update(sample_catalogue="vienna", sample_sha256=settings["sample_sha256"])
    with publish._lock(out), TemporaryDirectory(dir=out, prefix=f".{label}-promotion-") as temp:
        stage = Path(temp)
        status = publish._read_json(out / "status.json")
        previous = _preserve_unlabelled(out, h, settings, status.get(str(h)))
        status[str(h)] = row
        _render_staged(out, stage, status, h, isolated / row["mass_file"])
        metrics = publish._read_json(stage / "spectrum_metrics.json")[str(h)]
        if metrics["geometries"] != row["geometries"]:
            raise ValueError(f"Staged {label} plot is incomplete")
        comparisons = publish._read_json(out / "resample_comparison.json")
        comparisons[str(h)] = {"previous": previous["metrics"], "replacement": metrics,
                               "previous_catalogue": "unlabelled", "replacement_catalogue": "vienna"}
        for name in (f"{label}_geometries.zip", row["mass_file"]):
            staged = stage / f".{name}"
            _verified_clone(isolated / name, staged)
            staged.replace(out / name)
        for name in ("spectrum.png", "spectrum.pdf", "spectrum_metrics.json", "figure4_comparison.md"):
            if (stage / name).exists():
                (stage / name).replace(out / name)
        publish._write_json(out / "resample_comparison.json", comparisons)
        publish._write_json(out / "status.json", status)


def import_result(directory: Path, h: int, *, lock_held=False) -> dict:
    """Verify all returned data before modifying any local spectrum or checkpoint."""
    directory = Path(directory).resolve()
    out = sweep.OUT
    archive = directory / f"h{h:03d}_geometries.zip"
    masses = directory / f"h{h:03d}_masses.npz"
    receipt = directory / "run.json"
    _verify_transfer(directory, (archive, masses, receipt))
    run = vienna.CASES / f"vienna_h{h:03d}"
    with (nullcontext() if lock_held else (sweep.RUNTIME / "sweep.lock").open("a")) as lock:
        if not lock_held:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ZipFile(archive) as z:
            total = sum(member.file_size + 4096 for member in z.infolist())
            if not sweep.can_write(4 * (total + masses.stat().st_size) + 16_000_000):
                raise OSError("Insufficient storage to verify and publish this case")
            settings, checkpoints = _check_archive(z, h)
            targets = _targets(z, settings, checkpoints)
            _check_local_inputs(run, z, checkpoints, h)
            returned = _check_masses(directory, h, settings, checkpoints)
            report = publish._read_json(receipt)
            if (report.get("host", "").split(".")[0] != "sirius6" or report.get("h11") != h
                    or report.get("sample_sha256") != settings["sample_sha256"]
                    or report.get("mass_file") != masses.name or report.get("geometries") != len(returned)
                    or report.get("saved_geometries") != len(checkpoints)
                    or report.get("target_geometries", 1000) != sum(targets)):
                raise ValueError("Returned run.json differs from the verified scientific data")
            _merge(run, z)
        # Supply the already verified mass blocks to the normal incremental publisher.
        # A checkpoint with a failed remote eigensolve can be retried locally.
        with patch.object(publish, "_previous_masses", return_value=returned):
            if h in UNLABELLED:
                _publish_unlabelled(out, run, h, settings, targets)
            elif h in (88, 100):
                publish_resampled(out, vienna.ISOLATED, run, h, targets, 1,
                                  expected_catalogue="vienna", allow_partial=True)
            else:
                if h in (90, 95):
                    vienna.preserve_unplotted_cornell_archive(h)
                publish.publish_case(out, run, h, targets, workers=1)
        row = publish._read_json(out / "status.json")[str(h)]
        metrics = publish._read_json(out / "spectrum_metrics.json")[str(h)]
        installed = publish._previous_masses(out, h, settings)
        if (not returned.keys() <= installed.keys() or len(installed) != row["geometries"]
                or row["saved_geometries"] != len(checkpoints) or row["target_geometries"] != sum(targets)
                or metrics["geometries"] != len(installed)
                or metrics["polytopes"] != row["represented_polytopes"]
                or metrics["partial"] != (row["status"] != "complete")
                or not all((out / f"spectrum.{ext}").stat().st_size for ext in ("png", "pdf"))):
            raise RuntimeError(f"Result did not publish correctly for h11={h}")
        return publish.record_status(out, h, {"sample_catalogue": "vienna",
                                              "sample_sha256": settings["sample_sha256"],
                                              "last_compute_host": "sirius6"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("h11", type=int)
    args = parser.parse_args()
    print(json.dumps(import_result(args.directory, args.h11)))
