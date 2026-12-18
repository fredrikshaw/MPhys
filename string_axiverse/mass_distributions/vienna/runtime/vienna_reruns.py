"""Replace the selected Cornell spectra using verified Vienna query prefixes."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import random
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import run_sweep as sweep
from catalog import REVISION, _save_sample, _verified_records, catalogue_counts
from resample_publication import publish_resampled
from targeted import targeted_prepare

HODGE_NUMBERS = (54, 56, 57, 58)
LIMIT = 800
WORKERS = 8
ROOT = sweep.RUNTIME / "vienna_reruns"
STOP = ROOT / "stop"
CASES = ROOT / "cases"
ISOLATED = ROOT / "calculated"
STATE = ROOT / "progress.json"
QUEUE = ROOT / "queue.json"
INFILL = ROOT / "infill.json"


def status(**fields):
    sweep.atomic_json(STATE, dict(fields, updated=time.time()))


def saved_vienna_response(h, total):
    shared = sweep.RUNTIME / "catalog" / f"h{h}_l{LIMIT}.html"
    response = ROOT / f"h{h:03d}_vienna_prefix.html"
    for path in (response, shared):
        if path.is_file():
            records, complete = _verified_records(path, h, LIMIT, total)
            if len(records) != LIMIT or complete:
                raise ValueError(f"Expected a truncated {LIMIT}-record Vienna prefix for h11={h}.")
            if path != response:
                shutil.copyfile(path, response)
            return response, records, None
    errors = []
    with TemporaryDirectory(prefix="massdist-vienna-response-") as directory:
        download = Path(directory) / "result.html"
        for scheme in ("https", "http"):
            if STOP.exists():
                raise InterruptedError("Rerun paused.")
            url = f"{scheme}://quark.itp.tuwien.ac.at/cgi-bin/cy/cydata.cgi?h12={h}&L={LIMIT}"
            command = ["/usr/bin/curl", "--fail", "--silent", "--show-error", "--location",
                       "--connect-timeout", "8", "--max-time", "25", "--max-filesize", "2000000",
                       "-o", str(download), url]
            result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode:
                errors.append(f"{scheme}: {result.stderr.strip()}")
                continue
            try:
                records, complete = _verified_records(download, h, LIMIT, total)
                if len(records) != LIMIT or complete:
                    raise ValueError("Response does not contain exactly the requested query prefix.")
            except (OSError, ValueError) as error:
                errors.append(f"{scheme}: {error}")
                continue
            temporary = response.with_suffix(".download")
            shutil.copyfile(download, temporary)
            temporary.replace(response)
            return response, records, url
    raise OSError("Vienna query unavailable. " + " | ".join(errors))


def vienna_sample(run, h, row):
    from cytools import Polytope

    sample = run / "polytopes.json"
    if sample.is_file():
        metadata = sweep.read_json(run / "sample_source.json", {})
        document = sweep.read_json(sample)
        if (metadata.get("catalogue") != "Kreuzer–Skarke Vienna query"
                or metadata.get("limit") != LIMIT or metadata.get("downloaded_records") != LIMIT
                or document.get("request") != {"h11": h, "limit": 100, "seed": 0, "source": None}
                or len(document.get("vertices", ())) != 100):
            raise ValueError("Saved replacement sample is incompatible with the Vienna protocol.")
        return 100
    path, records, url = saved_vienna_response(h, row["total_polytopes"])
    indices = list(range(LIMIT))
    random.Random(0).shuffle(indices)
    vertices = []
    for i in indices:
        if Polytope(records[i]).is_favorable(lattice="N"):
            vertices.append(records[i])
            if len(vertices) == 100:
                break
    if len(vertices) != 100:
        raise ValueError(f"Vienna prefix for h11={h} supplied only {len(vertices)} favorable polytopes.")
    return _save_sample(sample, h, vertices, {
        "catalogue": "Kreuzer–Skarke Vienna query",
        "counts_revision": REVISION,
        "catalogue_total": row["total_polytopes"],
        "catalogue_favorable": row["favorable_polytopes_N"],
        "downloaded_records": LIMIT, "limit": LIMIT, "favorable_selected": 100,
        "complete_query": False, "query": {"h12": h, "L": LIMIT},
        "url": url or f"https://quark.itp.tuwien.ac.at/cgi-bin/cy/cydata.cgi?h12={h}&L={LIMIT}",
        "response_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    })


def promoted(h):
    row = sweep.read_json(sweep.STATUS, {}).get(str(h), {})
    return row.get("status") == "complete" and row.get("sample_catalogue") == "vienna"


def preserve_unplotted_cornell_archive(h):
    source = sweep.OUT / f"h{h:03d}_geometries.zip"
    if not source.is_file():
        return
    with ZipFile(source) as archive:
        metadata = json.loads(archive.read("sample_source.json"))
        if metadata.get("catalogue") == "Kreuzer–Skarke Vienna query":
            return
        if metadata.get("catalogue") != "KS Cornell full favorable N-lattice population":
            raise ValueError(f"Unrecognized geometry provenance for h11={h}.")
        if archive.testzip() is not None:
            raise ValueError(f"Invalid Cornell archive for h11={h}.")
        saved = sum(name.startswith("partial_geometries/") and Path(name).name.startswith("triangulation_")
                    and name.endswith(".npz") for name in archive.namelist())
    row = sweep.read_json(sweep.STATUS, {}).get(str(h), {})
    if row.get("mass_file"):
        raise ValueError(f"h11={h} already has a plotted result.")
    destination = sweep.OUT / "previous_samples" / "cornell" / source.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if destination.exists():
        with destination.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Different Cornell archive already preserved for h11={h}.")
        source.unlink()
    else:
        source.replace(destination)
    sweep.atomic_json(destination.parent / f"h{h:03d}_checkpoint_original.json",
                      {"source": metadata, "archive_sha256": digest, "saved_geometries": saved})


def run_case(h, row, run, *, replacement=True):
    archived = sweep.OUT / f"h{h:03d}_geometries.zip"
    if archived.is_file() and not (run / "polytopes.json").exists():
        with ZipFile(archived) as archive:
            source = json.loads(archive.read("sample_source.json"))
        if source.get("catalogue") == "Kreuzer–Skarke Vienna query":
            sweep.restore_archive(run, h)
    n = vienna_sample(run, h, row)
    view = sweep.local_view(run)
    try:
        if sweep.checkpoint_count(run) < 10 * n:
            sweep.prepare(view, h, n, WORKERS, durable=run)
        if not STOP.exists() and sweep.checkpoint_count(run) < 10 * n:
            targeted_prepare(view, h, WORKERS, STOP, sweep.can_write, timeout_scale=2)
    finally:
        sweep.persist_manifest(view, run)
        sweep.save_local_logs(view, run)
    if STOP.exists():
        return None
    status(state="publishing", h11=h, workers=WORKERS, checkpoint_directory=str(run))
    if replacement:
        result = publish_resampled(sweep.OUT, ISOLATED, run, h, [10] * n, WORKERS,
                                   expected_catalogue="vienna", allow_partial=True)
    else:
        from publish import publish_case, record_status
        if not sweep.checkpoint_count(run):
            raise ValueError(f"h11={h}: no Vienna checkpoints to publish.")
        preserve_unplotted_cornell_archive(h)
        result = publish_case(sweep.OUT, run, h, [10] * n, WORKERS)
        result["promoted"] = bool(result.get("mass_file"))
        if result["promoted"]:
            record_status(sweep.OUT, h, {"sample_catalogue": "vienna"})
    if result["promoted"] and result["status"] == "complete":
        canonical = sweep.OUT / f"h{h:03d}_geometries.zip"
        with ZipFile(canonical) as archive:
            assert archive.testzip() is None
            names = {item for item in archive.namelist() if item.startswith("partial_geometries/")
                     and Path(item).name.startswith("triangulation_") and item.endswith(".npz")}
        assert names == {file.relative_to(run).as_posix() for file in run.glob(
            "partial_geometries/polytope_*/triangulation_*.npz")}
        # The canonical verified archive preserves every checkpoint.
        shutil.rmtree(run)
        shutil.rmtree(view)
    return result


def configured_groups():
    groups = sweep.read_json(QUEUE, {"groups": [list(HODGE_NUMBERS)]})["groups"]
    cases = [h for group in groups for h in group]
    if not cases or len(cases) != len(set(cases)) or any(not isinstance(h, int) or not 1 <= h <= 491 for h in cases):
        raise ValueError("Invalid replacement queue.")
    return groups, cases



def missing_infill():
    last = sweep.read_json(INFILL, {"maximum_h11": 100})["maximum_h11"]
    rows = sweep.read_json(sweep.STATUS, {})
    plotted = sweep.read_json(sweep.OUT / "spectrum_metrics.json", {})
    return [h for h in range(1, last + 1)
            if str(h) not in plotted and rows.get(str(h), {}).get("status") != "no_favorable"]


def run_infill(counts):
    from publish import record_status
    while not STOP.exists():
        pending = missing_infill()
        if not pending:
            return
        for h in pending:
            if STOP.exists() or not sweep.can_write(sweep.ADMISSION_RESERVE):
                break
            if not counts[h]["favorable_polytopes_N"]:
                record_status(sweep.OUT, h, {"status": "no_favorable", "requested_polytopes": 0,
                                           "geometries": 0, "source": "pinned catalogue counts"})
                continue
            run = CASES / f"vienna_h{h:03d}"
            run.mkdir(exist_ok=True)
            status(state="infill running", h11=h, workers=WORKERS,
                   checkpoint_directory=str(run), pending=pending, catalogue="vienna")
            try:
                result = run_case(h, counts[h], run, replacement=False)
                if result is not None:
                    print(f"Vienna infill h11={h}: {result}", flush=True)
            except (OSError, ValueError, RuntimeError, AssertionError, subprocess.SubprocessError) as error:
                status(state="infill waiting to retry", h11=h, pending=pending,
                       error=str(error), checkpoint_directory=str(run))
                print(f"Vienna infill h11={h}: {error}", flush=True)
                if not (run / "polytopes.json").is_file():
                    break
        if missing_infill():
            for _ in range(36):
                if STOP.exists():
                    break
                time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-active", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    CASES.mkdir(exist_ok=True)
    with (sweep.RUNTIME / "sweep.lock").open("a") as lock:
        announced = False
        while not STOP.exists():
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not args.after_active:
                    raise
                if not announced:
                    print("Waiting for the active Vienna replacements to finish.", flush=True)
                    announced = True
                time.sleep(10)
        if STOP.exists():
            return
        if not sweep.STOP.exists():
            raise ValueError("Pause the main sweep before running the Vienna replacements.")
        sweep.STOP = STOP
        def stop(signum, frame):
            STOP.touch()
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        counts = catalogue_counts(sweep.OUT)
        last = sweep.read_json(STATE, {})
        resume_h = last.get("h11") if last.get("state") in ("running", "publishing") else None
        while not STOP.exists():
            groups, cases = configured_groups()
            pending_group = next((group for group in groups if any(not promoted(h) for h in group)), [])
            pending = [h for h in pending_group if not promoted(h)]
            if resume_h in pending:
                pending.remove(resume_h)
                pending.insert(0, resume_h)
            resume_h = None
            if not pending:
                if INFILL.is_file() and not STOP.exists():
                    run_infill(counts)
                status(state="paused" if STOP.exists() else "complete", h11=None,
                       completed=cases, missing_hodge_numbers=missing_infill() if INFILL.is_file() else [])
                return
            for h in pending:
                if STOP.exists():
                    break
                if not sweep.can_write(sweep.ADMISSION_RESERVE):
                    status(state="storage guard", h11=None, pending=pending)
                    break
                run = CASES / f"vienna_h{h:03d}"
                run.mkdir(exist_ok=True)
                status(state="running" if (run / "polytopes.json").exists() else "fetching Vienna",
                       h11=h, workers=WORKERS, checkpoint_directory=str(run), pending=pending)
                try:
                    result = run_case(h, counts[h], run)
                except (OSError, ValueError, RuntimeError, AssertionError, subprocess.SubprocessError) as error:
                    status(state="waiting to retry", h11=h, pending=pending, error=str(error),
                           checkpoint_directory=str(run))
                    print(f"h11={h}: {error}", flush=True)
                    # All four use this server. Retry the source before advancing.
                    if not (run / "polytopes.json").exists():
                        break
                else:
                    if result is not None:
                        status(state="published" if result["promoted"] else "partial; retained original curve",
                               h11=h, result=result, pending=pending)
                        print(f"h11={h}: {result}", flush=True)
            if any(not promoted(h) for h in pending_group):
                for _ in range(36):
                    if STOP.exists():
                        break
                    time.sleep(5)
        _, cases = configured_groups()
        status(state="paused", h11=None, pending=[h for h in cases if not promoted(h)])


if __name__ == "__main__":
    main()
