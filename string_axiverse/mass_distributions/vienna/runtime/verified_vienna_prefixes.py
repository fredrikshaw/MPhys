"""Accept offline Vienna prefixes only after exact archive replay checks."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
from zipfile import ZipFile

from cytools import Polytope

from catalog import REVISION, _save_sample, catalogue_counts
from run_sweep import OUT, atomic_json
from vienna_reruns import CASES, HODGE_NUMBERS, LIMIT, ROOT

CONTROLS = (53, 55, 60)


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def draw(h, prefix):
    if len(prefix) != LIMIT or len({digest(item) for item in prefix}) != LIMIT:
        raise ValueError(f"h11={h}: expected {LIMIT} distinct ordered records.")
    order = list(range(LIMIT))
    random.Random(0).shuffle(order)
    selected = []
    for index in order:
        polytope = Polytope(prefix[index])
        if polytope.is_favorable(lattice="N"):
            if polytope.h11(lattice="N") != h:
                raise ValueError(f"h11={h}: a selected record has a different Hodge number.")
            selected.append(prefix[index])
            if len(selected) == 100:
                return selected
    raise ValueError(f"h11={h}: fewer than 100 favorable records in the prefix.")


def main(source, controls, targets):
    opener = gzip.open if Path(source).suffix == ".gz" else open
    with opener(source, "rt", encoding="utf-8") as stream:
        document = json.load(stream)
    prefixes = {int(h): value for h, value in document["prefixes"].items()}
    if not document.get("dataset_revision") or not document.get("ordering"):
        raise ValueError("Missing pinned dataset revision or reconstruction method.")
    checks = {}
    for h in controls:
        with ZipFile(OUT / f"h{h:03d}_geometries.zip") as archive:
            before = json.loads(archive.read("polytopes.json"))["vertices"]
            origin = json.loads(archive.read("sample_source.json"))
        if origin.get("catalogue") != "Kreuzer–Skarke Vienna query" or origin.get("limit") != LIMIT:
            raise ValueError(f"h11={h} is no longer a suitable archived control.")
        reconstructed = draw(h, prefixes[h])
        if reconstructed != before:
            raise ValueError(f"h11={h}: reconstructed selection differs from the archived Vienna sample.")
        checks[h] = {"selected_sample_sha256": digest(reconstructed),
                     "prefix_sha256": digest(prefixes[h]), "exact_ordered_matches": len(reconstructed)}
    selected = {h: draw(h, prefixes[h]) for h in targets}
    rows = catalogue_counts(OUT)
    ROOT.mkdir(exist_ok=True)
    CASES.mkdir(exist_ok=True)
    proof = ROOT / "vienna_prefix_verification.json"
    previous = json.loads(proof.read_text()) if proof.exists() else {}
    if previous and previous["dataset_revision"] != document["dataset_revision"]:
        raise ValueError("The recovered catalogue revision differs from the verified samples.")
    all_checks = {**previous.get("controls", {}), **{str(h): row for h, row in checks.items()}}
    atomic_json(proof, {"controls": all_checks, "dataset_revision": document["dataset_revision"],
                        "ordering": document["ordering"]})
    for h, vertices in selected.items():
        run = CASES / f"vienna_h{h:03d}"
        path = run / "polytopes.json"
        run.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if json.loads(path.read_text())["vertices"] != vertices:
                raise ValueError(f"h11={h}: existing input differs; stop instead of mixing samples.")
            continue
        _save_sample(path, h, vertices, {
            "catalogue": "Kreuzer–Skarke Vienna query",
            "retrieval_route": "Official TU Wien Parquet with reconstructed PALP Hodge-query ordering",
            "dataset_revision": document["dataset_revision"], "ordering": document["ordering"],
            "archive_replay_controls": list(controls),
            "counts_revision": REVISION, "catalogue_total": rows[h]["total_polytopes"],
            "catalogue_favorable": rows[h]["favorable_polytopes_N"],
            "downloaded_records": LIMIT, "limit": LIMIT, "favorable_selected": len(vertices),
            "complete_query": False, "query": {"h12": h, "L": LIMIT},
            "ordered_prefix_sha256": digest(prefixes[h]),
        })
        print(f"h11={h}: stored verified Vienna selection", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--controls", nargs="+", type=int, default=CONTROLS)
    parser.add_argument("--targets", nargs="+", type=int, default=HODGE_NUMBERS)
    args = parser.parse_args()
    main(args.source, args.controls, args.targets)
