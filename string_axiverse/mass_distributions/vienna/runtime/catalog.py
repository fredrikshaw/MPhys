"""Fetch reproducible favorable polytope samples for the durable sweep."""
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, gettempdir
import time


REVISION = "79879a2ab3d0159f0a4ce668a73ec550f8c9dc8e"
DOWNLOAD_LIMITS = (800, 3200, 12800)
REQUEST_TIMEOUT = 180
CORNELL_TIMEOUT = 600


def catalogue_counts(out: Path) -> dict[int, dict]:
    document = json.loads((out / "inputs" / "kreuzer_skarke_polytope_counts.json").read_text())
    if document["source_revision"] != REVISION:
        raise ValueError("Kreuzer–Skarke catalogue revision differs from the recorded sweep.")
    rows = {row["h11"]: row for row in document["counts"]}
    if rows.keys() != set(range(1, 492)):
        raise ValueError("Kreuzer–Skarke catalogue counts do not cover h11=1–491.")
    return rows


def _request(inbox: Path, name: str, response: Path, timeout: int) -> Path:
    inbox.mkdir(parents=True, exist_ok=True)
    pending = inbox / f"pending_{name}"
    failed = inbox / f"failed_{name}"
    stop = inbox.parent / "stop"
    if response.is_file():
        return response
    if stop.exists():
        raise InterruptedError("Stopped before requesting the catalogue.")
    if not pending.exists():
        failed.unlink(missing_ok=True)
        pending.touch()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if stop.exists():
            raise InterruptedError("Stopped while waiting for the catalogue.")
        if response.is_file():
            return response
        if failed.is_file() and not pending.exists():
            raise OSError(f"Catalogue download {name} failed: {failed.read_text().strip()}")
        time.sleep(2)
    raise TimeoutError(f"No catalogue response for request {name}")


def download(out: Path, h: int, limit: int) -> Path:
    inbox = out.parent / "runtime" / "catalog"
    return _request(inbox, f"{h}_{limit}", inbox / f"h{h}_l{limit}.html", REQUEST_TIMEOUT)


def _verified_records(path: Path, h: int, limit: int, expected_total: int) -> tuple[list, bool]:
    from MassDistInputs import _ks_vertices

    body = path.read_text()
    if "<b>Result:</b>" not in body or "</pre>" not in body.lower():
        raise ValueError(f"Invalid catalogue response for h11={h}")
    records = list(_ks_vertices(body.splitlines(), h))
    trailer = re.search(r"#NF:\s*(\d+)", body)
    exceeded = re.search(r"Exceeded limit of\s*(\d+)", body)
    if not exceeded and trailer and len(records) == int(trailer[1]) == expected_total:
        return records, True
    if exceeded and len(records) == int(exceeded[1]) == limit <= expected_total:
        return records, False
    raise ValueError(
        f"Catalogue response for h11={h} could not be verified "
        f"({len(records)} records, pinned total {expected_total}, limit {limit})"
    )


def _save_json(path: Path, data) -> None:
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _save_sample(path: Path, h: int, vertices: list, metadata: dict) -> int:
    size = len(vertices)
    _save_json(path.with_name("sample_source.json"), metadata)
    _save_json(path, {
        "request": {"h11": h, "limit": size, "seed": 0, "source": None},
        "vertices": vertices,
    })
    return size


def sample_for(out: Path, run: Path, h: int, row: dict) -> int:
    from cytools import Polytope

    path = run / "polytopes.json"
    if path.exists():
        if os.environ.get("MASSDIST_ALLOW_CORNELL") != "1":
            source = json.loads((run / "sample_source.json").read_text())
            if source.get("catalogue") != "Kreuzer–Skarke Vienna query":
                raise ValueError(f"Saved sample for h11={h} is not from Vienna.")
        existing = json.loads(path.read_text())
        request = existing["request"]
        expected = {"h11": h, "limit": len(existing["vertices"]), "seed": 0, "source": None}
        if request != expected or not existing["vertices"]:
            raise ValueError(f"Invalid saved polytope sample for h11={h}")
        return request["limit"]

    needed = min(100, row["favorable_polytopes_N"])
    if not needed:
        return 0
    run.mkdir(parents=True, exist_ok=True)
    problem = None
    for limit in DOWNLOAD_LIMITS:
        try:
            response = download(out, h, limit)
            try:
                records, complete = _verified_records(response, h, limit, row["total_polytopes"])
            except (UnicodeError, ValueError):
                response.unlink(missing_ok=True)
                raise
        except InterruptedError:
            raise
        except (OSError, ValueError) as error:
            problem = error
            break
        indices = list(range(len(records)))
        random.Random(0).shuffle(indices)
        vertices = []
        for index in indices:
            if Polytope(records[index]).is_favorable(lattice="N"):
                vertices.append(records[index])
                if len(vertices) == needed:
                    break

        if len(vertices) == needed:
            return _save_sample(path, h, vertices, {
                "catalogue": "Kreuzer–Skarke Vienna query",
                "counts_revision": REVISION,
                "downloaded_records": len(records),
                "catalogue_total": row["total_polytopes"],
                "catalogue_favorable": row["favorable_polytopes_N"],
                "complete_query": complete,
                "limit": limit,
                "favorable_selected": needed,
            })
        if complete:
            problem = ValueError(
                f"Verified full catalogue for h11={h} supplied only {len(vertices)} "
                f"of the {needed} expected favorable polytopes."
            )
            break

    if problem is None:
        problem = ValueError(
            f"Verified catalogue prefixes did not supply {needed} favorable polytopes for h11={h}"
        )
    # This sweep uses only Vienna samples. Retain the old fallback for historical replays.
    if os.environ.get("MASSDIST_ALLOW_CORNELL") != "1":
        raise OSError(f"Vienna sample unavailable for h11={h}: {problem}") from problem
    print(f"Vienna sample unavailable for h11={h} ({problem}). Trying pinned KS Cornell.", flush=True)
    inbox = out.parent / "runtime" / "catalog"
    response = inbox / f"h{h}_cornell.json"
    try:
        result = json.loads(_request(inbox, f"{h}_cornell", response, 2 * CORNELL_TIMEOUT + 240).read_text())
    except InterruptedError:
        raise
    except (OSError, ValueError) as error:
        raise OSError(f"Vienna and KS Cornell were both unavailable for h11={h}: {problem}; {error}") from error
    vertices = result["vertices"]
    if (result["revision"] != REVISION or result["h11"] != h or
            len(vertices) != needed or len({json.dumps(points) for points in vertices}) != needed or
            not all(Polytope(points).is_favorable(lattice="N") for points in vertices)):
        response.unlink(missing_ok=True)
        raise ValueError(f"Unverified KS Cornell sample for h11={h}")
    return _save_sample(path, h, vertices, {
        "catalogue": "KS Cornell full favorable N-lattice population",
        "counts_revision": REVISION,
        "catalogue_total": row["total_polytopes"],
        "catalogue_favorable": row["favorable_polytopes_N"],
        "favorable_selected": needed,
        "complete_query": True,
    })


def _fetch_cornell(out: Path, h: int) -> None:
    from MassDistInputs import load_polytope_vertices
    from MassDistRemote import REVISION as remote_revision

    if remote_revision != REVISION:
        raise ValueError("Bundled KS Cornell version differs from the catalogue counts.")
    count = min(100, catalogue_counts(out)[h]["favorable_polytopes_N"])
    inbox = out.parent / "runtime" / "catalog"
    # SQLite needs local file locking. Keep the transient database off the
    # synced project folder and publish the selected vertices durably below.
    cache = Path(gettempdir()) / f"massdist-cornell-{os.getuid()}"
    cache.mkdir(exist_ok=True)
    index = f"ks_cornell_{REVISION[:12]}_h11_{h}_row_index.npz"
    older = inbox / "cornell_cache" / index
    if older.is_file() and not (cache / index).exists():
        shutil.copyfile(older, cache / index)
    vertices = load_polytope_vertices(h, count, seed=0, cache_dir=cache,
                                     online_sampling="full")
    if len(vertices) != count:
        raise ValueError(f"KS Cornell supplied {len(vertices)} of {count} requested favorable polytopes.")
    _save_json(inbox / f"h{h}_cornell.json", {"revision": REVISION, "h11": h, "vertices": vertices})


if __name__ == "__main__":
    action, directory, hodge = sys.argv[1:]
    out = Path(directory)
    if action == "--cornell-worker":
        _fetch_cornell(out, int(hodge))
    elif action == "--timed-cornell":
        command = [sys.executable, "-u", __file__, "--cornell-worker", directory, hodge]
        deadline = time.monotonic() + CORNELL_TIMEOUT
        with subprocess.Popen(command) as child:
            while child.poll() is None:
                if (out.parent / "runtime" / "stop").exists() or time.monotonic() >= deadline:
                    child.kill()
                    child.wait()
                    raise SystemExit("KS Cornell attempt reached its time limit or was stopped.")
                time.sleep(2)
            raise SystemExit(child.returncode)
    else:
        raise SystemExit(f"Unknown catalogue action {action}")
