"""Publish independently resampled spectra and retain their original inputs."""
import ast
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch
import zipfile

import numpy as np

import publish
from catalog import REVISION


_CATALOGUES = {
    "Kreuzer–Skarke Vienna query": "vienna",
    "KS Cornell full favorable N-lattice population": "cornell",
}
_PHYSICS_KEYS = ("h11", "polytopes", "triangulations", "precision_dps",
                 "planck_mass_ev", "kinetic_mass_factor", "W0", "geometry_options")
_SIRIUS_MASS = "sirius_h30_normalized_masses.pkl"
_SIRIUS_SAMPLE = "h11_30_full_catalog_sample.json.gz"


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sample_digest(sample):
    return hashlib.sha256(json.dumps(sample["vertices"], separators=(",", ":")).encode()).hexdigest()


def _catalogue(metadata):
    try:
        return _CATALOGUES[metadata["catalogue"]]
    except KeyError as error:
        raise ValueError("Sample has no recognized catalogue provenance.") from error


def _archive_metadata(path):
    with zipfile.ZipFile(path) as archive:
        source, manifest, sample = (json.loads(archive.read(name)) for name in (
            "sample_source.json", "manifest.json", "polytopes.json"))
    if _sample_digest(sample) != manifest["sample_sha256"]:
        raise ValueError(f"Archived sample digest differs from its manifest in {path.name}.")
    return source, manifest


def _bundle_member(bundle, name):
    with zipfile.ZipFile(bundle) as archive:
        matches = [member for member in archive.namelist() if Path(member).name == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one {name} in {bundle.name}.")
        return archive.read(matches[0])


def _assignments(source):
    return {target.id: node.value for node in ast.parse(source).body if isinstance(node, ast.Assign)
            for target in node.targets if isinstance(target, ast.Name)}


def _sirius_baseline(out, backup):
    """Identify the original Sirius mass-only curve and the evidence for its setup."""
    provenance_path = backup / "h030_original.json"
    saved = publish._read_json(provenance_path)
    if saved:
        if saved.get("artifact_kind") != "legacy_sirius_mass_only":
            raise ValueError("Unexpected h11=30 backup provenance.")
        sample = json.loads(gzip.decompress((backup / _SIRIUS_SAMPLE).read_bytes()))
        if _sample_digest(sample) != saved["sample_sha256"]:
            raise ValueError("Preserved Sirius catalogue sample does not match its recorded digest.")
        return saved["source"], saved["verified_settings"], backup / _SIRIUS_MASS, saved

    bundle = out / "previous_samples" / "cornell" / "massdist_sirius_full_normalized.zip"
    related = out / "previous_samples" / "cornell" / "h30_prepared_normalized.zip"
    compressed_sample = _bundle_member(bundle, _SIRIUS_SAMPLE)
    sample = json.loads(gzip.decompress(compressed_sample))
    related_manifest = json.loads(_bundle_member(related, "manifest.json"))
    sample_hash = _sample_digest(sample)
    population = f"full KS Cornell N-favorable catalog at revision {REVISION}"
    if (sample["population"] != population or related_manifest["source"] != population
            or sample_hash != related_manifest["sample_sha256"] or related_manifest["seed"] != 0):
        raise ValueError("Sirius catalogue provenance does not match the related preparation manifest.")

    launch = _bundle_member(bundle, "run_full.sh").decode()
    defaults = {}
    for field, variable in (("polytopes", "MASSDIST_POLYTOPES"),
                            ("triangulations", "MASSDIST_TRIANGULATIONS"),
                            ("precision_dps", "MASSDIST_DPS")):
        match = re.search(r"\$\{" + variable + r":-(\d+)\}", launch)
        if not match:
            raise ValueError(f"Sirius bundle does not record the {variable} default.")
        defaults[field] = int(match[1])
    calculation = _assignments(_bundle_member(bundle, "MassDist.py"))
    normalization = _assignments(_bundle_member(bundle, "MassDistMath.py"))
    array_source = _bundle_member(bundle, "massdist_array.py")
    options = _assignments(array_source)["OPTIONS"]
    hodge_settings = {node.value.value for node in ast.walk(ast.parse(array_source))
                      if isinstance(node, ast.keyword) and node.arg == "h11"
                      and isinstance(node.value, ast.Constant)}
    if (not isinstance(options, ast.Call) or not isinstance(options.func, ast.Name)
            or options.func.id != "dict" or options.args
            or hodge_settings != {30} or ast.literal_eval(calculation["scaling_of_cone"]) != 1
            or not isinstance(calculation["M_pl_in_ev"], ast.Name)
            or calculation["M_pl_in_ev"].id != "REDUCED_PLANCK_MASS_EV"):
        raise ValueError("Sirius bundle settings require verification.")
    defaults.update(h11=30, W0=ast.literal_eval(calculation["W0"]),
                    planck_mass_ev=ast.literal_eval(normalization["REDUCED_PLANCK_MASS_EV"]),
                    kinetic_mass_factor=ast.literal_eval(normalization["KINETIC_MASS_FACTOR"]),
                    geometry_options={item.arg: ast.literal_eval(item.value)
                                      for item in options.keywords})
    if (len(sample["vertices"]) != defaults["polytopes"]
            or any(defaults[key] != related_manifest[key] for key in _PHYSICS_KEYS)):
        raise ValueError("Sirius bundle defaults differ from the related preparation settings.")
    defaults.update(sample_sha256=sample_hash, seed=0)
    metadata = {
        "catalogue": "KS Cornell full favorable N-lattice population",
        "counts_revision": REVISION,
        "complete_query": True,
        "favorable_selected": defaults["polytopes"],
    }
    mass = out / "previous_samples" / "cornell" / _SIRIUS_MASS
    metrics = publish._read_json(out / "spectrum_metrics.json").get("30")
    with mass.open("rb") as stream:
        modes = np.asarray(publish._SiriusArrayReader(stream).load())
    positive = modes[np.isfinite(modes) & (modes > 0)]
    if (metrics is None or metrics["geometries"] is not None
            or metrics["polytopes"] != defaults["polytopes"]
            or metrics["finite_positive_modes"] != positive.size
            or metrics["modes_within_cutoffs"] != np.count_nonzero(
                (positive >= 1e-33) & (positive <= 2.435e27))):
        raise ValueError("Sirius mass pickle does not match the plotted mass-only baseline.")
    evidence = {
        "artifact_kind": "legacy_sirius_mass_only",
        "source": metadata,
        "sample_sha256": sample_hash,
        "verified_settings": defaults,
        "geometry_archive_available": False,
        "sirius_bundle": {"file": str(bundle), "sha256": _digest(bundle),
                          "evidence": "Bundled catalogue sample and run defaults"},
        "related_preparation_bundle": {"file": str(related), "sha256": _digest(related),
                                       "evidence": "Related preparation settings and matching sample digest"},
        "mass_source": str(mass),
        "metrics": metrics,
    }
    return metadata, defaults, mass, evidence


def _verify_sample(run, h, targets, expected_catalogue):
    source = publish._read_json(run / "sample_source.json")
    manifest = publish._read_json(run / "manifest.json")
    sample = publish._read_json(run / "polytopes.json")
    if _catalogue(source) != expected_catalogue:
        raise ValueError(f"h11={h} replacement requires {expected_catalogue} sampling.")
    if (expected_catalogue == "cornell"
            and (source.get("counts_revision") != REVISION or source.get("complete_query") is not True)):
        raise ValueError(f"h11={h} requires the complete pinned Cornell sample.")
    n = manifest["polytopes"]
    if (manifest["h11"] != h or manifest["seed"] != 0
            or sample["request"] != {"h11": h, "limit": n, "seed": 0, "source": None}
            or len(sample["vertices"]) != n or source.get("favorable_selected") != n
            or _sample_digest(sample) != manifest["sample_sha256"]
            or list(targets) != [manifest["triangulations"]] * n):
        raise ValueError(f"h11={h} replacement has inconsistent sample or geometry targets.")
    return source, manifest


def _reserve(out, run, isolated, extra):
    total = publish._disk_total(out)
    outside = []
    for folder in (isolated, run):
        if not folder.is_relative_to(out) and not any(folder.is_relative_to(p) for p in outside):
            outside = [p for p in outside if not p.is_relative_to(folder)]
            outside.append(folder)
    total += sum(publish._disk_total(path) for path in outside)
    if total + extra > publish.STORAGE_CAP or shutil.disk_usage(out).free < extra:
        raise OSError("Storage guard prevented the replacement publication.")


def _verified_clone(source, target, *, allow_link=True):
    expected = _digest(source)
    if target.exists():
        if _digest(target) == expected:
            return
        raise ValueError(f"Refusing to replace different archived data at {target}.")
    # Try a link first to retain the bytes without making a second allocation.
    linked = False
    if allow_link:
        try:
            os.link(source, target)
            linked = True
        except OSError:
            pass
    if not linked:
        with publish._temporary(target) as temporary:
            shutil.copyfile(source, temporary)
            if _digest(temporary) != expected:
                raise OSError(f"Copy verification failed for {source}.")
            temporary.replace(target)
    if _digest(target) != expected:
        raise OSError(f"Copy verification failed for {target}.")


def _render_staged(out, staged, status, h, replacement):
    render_status = {key: row.copy() for key, row in status.items()}
    for number in (10, 15, 25):
        row = render_status.get(str(number), {})
        baseline = out / "previous_samples" / "unlabelled" / f"h{number}_local_masses.npz"
        if not row.get("mass_file") and baseline.is_file():
            render_status[str(number)] = {"mass_file": baseline.name, "status": "complete"}
            (staged / baseline.name).symlink_to(baseline)
    for key, row in status.items():
        if not row.get("mass_file"):
            continue
        source = replacement if int(key) == h else out / row["mass_file"]
        (staged / row["mass_file"]).symlink_to(source)
    if (out / "figure4_comparison.md").exists():
        shutil.copyfile(out / "figure4_comparison.md", staged / "figure4_comparison.md")
    publish._render_plot(staged, render_status)


def publish_resampled(out: Path, isolated: Path, run: Path, h: int,
                      targets: list[int], workers: int, *, expected_catalogue="cornell", allow_partial=False) -> dict:
    """Solve an isolated sample and optionally publish an explicitly partial curve."""
    out, isolated, run = (Path(p).resolve() for p in (out, isolated, run))
    if isolated == out or expected_catalogue not in _CATALOGUES.values():
        raise ValueError("Replacement calculation requires an isolated output and an explicit catalogue.")
    source, manifest = _verify_sample(run, h, targets, expected_catalogue)
    label = f"h{h:03d}"
    archive_name, mass_name = f"{label}_geometries.zip", f"{label}_masses.npz"
    canonical_archive, canonical_mass = out / archive_name, out / mass_name
    old_candidates = sorted((out / "previous_samples").glob(f"*/{archive_name}"))
    if len(old_candidates) > 1:
        raise ValueError(f"More than one original archive available for {label}.")
    sirius_backup = out / "previous_samples" / "cornell"
    sirius_record = publish._read_json(sirius_backup / "h030_original.json") if h == 30 else {}
    legacy_sirius = h == 30 and (sirius_record.get("artifact_kind") == "legacy_sirius_mass_only"
                                 or (not canonical_archive.is_file() and not old_candidates))
    if legacy_sirius:
        old_source, old_manifest, legacy_mass, legacy_evidence = _sirius_baseline(out, sirius_backup)
    else:
        old_archive = old_candidates[0] if old_candidates else canonical_archive
        old_source, old_manifest = _archive_metadata(old_archive)
    if any(manifest[key] != old_manifest[key] for key in _PHYSICS_KEYS):
        raise ValueError(f"The replacement changes the recorded calculation settings for {label}.")
    if manifest["sample_sha256"] == old_manifest["sample_sha256"]:
        raise ValueError(f"The original sample and replacement are identical for {label}.")

    isolated.mkdir(parents=True, exist_ok=True)
    # Allow for the archive being written and for the mass NPZ before it is compressed.
    projected = publish._disk_total(run) + sum(targets) * h * 16 + 4_000_000
    _reserve(out, run, isolated, projected)
    with patch.object(publish, "_render_plot", lambda *_: None):
        row = publish.publish_case(isolated, run, h, targets, workers)
    if not row.get("mass_file") or (row["status"] != "complete" and not allow_partial):
        return {**row, "promoted": False}

    new_archive, new_mass = isolated / archive_name, isolated / mass_name
    recorded_source, recorded_manifest = _archive_metadata(new_archive)
    if recorded_source != source or recorded_manifest["sample_sha256"] != manifest["sample_sha256"]:
        raise ValueError(f"Isolated archive provenance does not match {label}.")
    with np.load(new_mass, allow_pickle=False) as data:
        counts = data["geometries_per_polytope"]
        if (data["sample_sha256"].item() != manifest["sample_sha256"]
                or data["h11"].item() != h or counts.shape != (len(targets),)
                or np.any(counts < 0) or np.any(counts > targets)
                or counts.sum() != row["geometries"]
                or (row["status"] == "complete" and not np.array_equal(counts, targets))
                or data["masses_ev"].size != counts.sum() * h):
            raise ValueError(f"Isolated mass file does not match {label}.")

    with publish._lock(out):
        status_path = out / "status.json"
        status = publish._read_json(status_path)
        current = status.get(str(h))
        if current is None and not legacy_sirius:
            raise ValueError(f"No published original status for {label}.")
        backup = out / "previous_samples" / _catalogue(old_source)
        previous_archive = backup / archive_name
        previous_mass = backup / (_SIRIUS_MASS if legacy_sirius else mass_name)
        provenance_path = backup / f"{label}_original.json"
        original_bytes = sum(p.stat().st_size for p in (canonical_archive, canonical_mass) if p.exists())
        if legacy_sirius and not previous_mass.exists():
            original_bytes += legacy_mass.stat().st_size
        _reserve(out, run, isolated, new_archive.stat().st_size + new_mass.stat().st_size
                 + original_bytes + 4_000_000)
        backup.mkdir(parents=True, exist_ok=True)
        if not provenance_path.exists():
            if legacy_sirius:
                _verified_clone(legacy_mass, previous_mass, allow_link=False)
                compressed_sample = _bundle_member(out / "previous_samples" / "cornell" / "massdist_sirius_full_normalized.zip",
                                                   _SIRIUS_SAMPLE)
                if _sample_digest(json.loads(gzip.decompress(compressed_sample))) != old_manifest["sample_sha256"]:
                    raise ValueError("Sirius sample changed before its archive copy.")
                with publish._temporary(backup / _SIRIUS_SAMPLE) as temporary:
                    temporary.write_bytes(compressed_sample)
                    temporary.replace(backup / _SIRIUS_SAMPLE)
                publish._write_json(provenance_path, {
                    **legacy_evidence, "status": current, "mass_sha256": _digest(previous_mass),
                })
            else:
                _verified_clone(canonical_archive, previous_archive)
                _verified_clone(canonical_mass, previous_mass)
                old_metrics = publish._read_json(out / "spectrum_metrics.json").get(str(h))
                publish._write_json(provenance_path, {
                    "source": old_source, "sample_sha256": old_manifest["sample_sha256"],
                    "status": current, "metrics": old_metrics,
                    "archive_sha256": _digest(previous_archive), "mass_sha256": _digest(previous_mass),
                })
        old = publish._read_json(provenance_path)
        if ((not legacy_sirius and _digest(previous_archive) != old["archive_sha256"])
                or _digest(previous_mass) != old["mass_sha256"]
                or old["sample_sha256"] != old_manifest["sample_sha256"]):
            raise ValueError(f"Original backup verification failed for {label}.")
        status[str(h)] = {**row, "sample_catalogue": expected_catalogue,
                          "sample_sha256": manifest["sample_sha256"]}
        # Render against the new masses first. Publish the completed, checked files under
        # the same lock used by the normal sweep. The status ledger is replaced last.
        with TemporaryDirectory(prefix=f".{label}-promotion-", dir=out) as directory:
            stage = Path(directory)
            _render_staged(out, stage, status, h, new_mass)
            updated = publish._read_json(stage / "spectrum_metrics.json")[str(h)]
            comparison_path = out / "resample_comparison.json"
            comparison = publish._read_json(comparison_path)
            comparison[str(h)] = {"previous": old["metrics"], "replacement": updated,
                                  "previous_catalogue": _catalogue(old_source),
                                  "replacement_catalogue": expected_catalogue}
            for source_file, destination in ((new_archive, canonical_archive), (new_mass, canonical_mass)):
                staged_file = stage / f".{destination.name}"
                _verified_clone(source_file, staged_file)
                staged_file.replace(destination)
            for name in ("spectrum.png", "spectrum.pdf", "spectrum_metrics.json", "figure4_comparison.md"):
                path = stage / name
                if path.is_file():
                    path.replace(out / name)
            publish._write_json(comparison_path, comparison)
            publish._write_json(status_path, status)
    return {**row, "promoted": True, "previous_metrics": old["metrics"], "replacement_metrics": updated}
