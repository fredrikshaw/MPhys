"""Replay the five Vienna selections offline, or rebuild their 800-row prefixes.

    python runtime/reconstruct_prefixes.py
    python runtime/reconstruct_prefixes.py --group low --rebuild /tmp/check --parquet-dir /data/ks

The default replay only reads the released gzip files and geometry archives.
For a rebuild, use local Parquet shards (v05.parquet or the original names)
or explicitly pass --fetch for HTTP range reads of missing shards. The output
directory must be separate from the released inputs.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re
from zipfile import ZipFile

from verified_vienna_prefixes import LIMIT, digest, draw


DATA = Path(__file__).resolve().parent.parent / "data"
DATASET = "calabi-yau-data/polytopes-4d"
REVISION = "60c0e119a03608418df538191f65da3f43b5b819"


@dataclass(frozen=True)
class Group:
    controls: tuple[int, ...]
    targets: tuple[int, ...]
    low_max: int
    companion_max: int | None = None

    @property
    def heights(self):
        return sorted(self.controls + self.targets)


GROUPS = {
    "original": Group((53, 55, 60), (54, 56, 57, 58), 9),
    "h30": Group((29, 31), (30,), 10),
    "high": Group((80, 85, 86, 87), (88, 100), 13),
    "infill": Group((53, 60, 85, 87), (
        59, 61, 62, 63, 64, 66, 67, 68, 69, 71, 72, 73, 74, 76, 77, 78,
        79, 81, 82, 83, 84, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99,
    ), 15),
    "low": Group((9, 11, 14, 16, 24, 26), (10, 15, 25), 16, 36),
}


def verify(document, group, data):
    """Compare every ordered favourable draw, including the original controls."""
    if document["dataset"] != DATASET or document["dataset_revision"] != REVISION:
        raise ValueError("Unexpected catalogue or revision.")
    if sorted(map(int, document["prefixes"])) != group.heights:
        raise ValueError("Unexpected set of Hodge numbers.")
    if sorted(map(int, document["controls"])) != list(group.controls):
        raise ValueError("Unexpected set of controls.")
    for h in group.heights:
        key = str(h)
        prefix = document["prefixes"][key]
        if digest(prefix) != document["prefix_sha256"][key]:
            raise ValueError(f"h={h} prefix checksum differs.")
        # draw checks 800 distinct records, shuffles at seed 0 before filtering,
        # then checks the N-lattice Hodge number of each favourable polytope.
        selected = draw(h, prefix)
        if "sample_sha256" in document and digest(selected) != document["sample_sha256"][key]:
            raise ValueError(f"h={h} sample checksum differs.")
        with ZipFile(data / f"h{h:03d}_geometries.zip") as archive:
            origin = json.loads(archive.read("sample_source.json"))
            expected = json.loads(archive.read("polytopes.json"))["vertices"]
        if origin.get("catalogue") != "Kreuzer–Skarke Vienna query" or origin.get("limit") != LIMIT:
            raise ValueError(f"h={h} archive has incompatible provenance.")
        if selected != expected:
            raise ValueError(f"h={h} ordered selection differs from the saved archive.")
        print(f"h={h} {'control' if h in group.controls else 'target'} matched all {len(selected)}", flush=True)


def shards(group, directory, fetch):
    """Map source vertex counts to local paths or validated range-reader inputs."""
    sources = {}
    if directory:
        for path in directory.glob("*.parquet"):
            match = re.fullmatch(r"v(\d+)\.parquet|polytopes-4d-(\d+)-vertices\.parquet", path.name)
            if match:
                sources[int(match[1] or match[2])] = path
    needed = range(5, group.low_max + 5)
    if fetch and not set(needed).issubset(sources):
        import requests

        response = requests.get(f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}", timeout=20)
        response.raise_for_status()
        for item in response.json():
            match = re.fullmatch(r"polytopes-4d-(\d+)-vertices\.parquet", item["path"])
            if match:
                url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{item['path']}"
                sources.setdefault(int(match[1]), (url, item["size"]))
    missing = sorted(set(needed) - sources.keys())
    if missing:
        raise FileNotFoundError(f"Missing Parquet shards for vertex counts {missing}.")
    return {v: sources[v] for v in needed}


@contextmanager
def parquet(source):
    import pyarrow.parquet as pq

    if isinstance(source, Path):
        with pq.ParquetFile(source, pre_buffer=False) as file:
            yield file
    else:
        from MassDistParquetHttp import RangeReader

        with RangeReader(*source) as reader, pq.ParquetFile(reader, pre_buffer=False) as file:
            yield file


def scan(v, source, group):
    """Read only Hodge labels and facet counts until the prefix rows are known."""
    import numpy as np

    rows = defaultdict(list)
    heights = group.heights
    with parquet(source) as file:
        columns = [file.schema.names.index(label) for label in ("h11", "h12")]
        for rg in range(file.num_row_groups):
            info = file.metadata.row_group(rg)
            stats = [info.column(c).statistics for c in columns]
            if all(s and s.has_min_max for s in stats):
                if min(s.min for s in stats) > group.low_max:
                    continue
                if not any(s.min <= h <= s.max for s in stats for h in heights):
                    continue
            table = file.read_row_group(rg, columns=["h11", "h12", "facet_count"], use_threads=False)
            m, n, facets = (table[key].to_numpy() for key in ("h11", "h12", "facet_count"))
            eligible = (facets >= v) & (np.minimum(m, n) <= group.low_max)
            if group.companion_max:
                eligible &= np.maximum(m, n) <= group.companion_max
            for i in np.flatnonzero(eligible & (np.isin(m, heights) | np.isin(n, heights))).tolist():
                bucket = rows[int(m[i]), int(n[i]), v, int(facets[i])]
                if len(bucket) < LIMIT:
                    bucket.append((v, rg, i))
    return rows


def ordered_rows(rows, h, group):
    # The original M-lattice query fixed h12. PALP sorts by the smaller
    # Hodge number then the difference, including h11 > h12 at low h.
    result = []
    companions = range((group.companion_max or group.low_max) + 1)
    for k in sorted(companions, key=lambda k: (min(h, k), abs(h - k))):
        bucket = []
        for (m, n, v, facets), indices in rows.items():
            if (m, n) == (k, h):
                bucket.extend((index, False) for index in indices)
            # Both orientations can occur at equal Hodge numbers. Equal
            # vertex/facet counts already include both sides in the shard.
            if (m, n) == (h, k) and v < facets:
                bucket.extend((index, True) for index in indices)
        result.extend(sorted(bucket))
        if len(result) >= LIMIT:
            return result[:LIMIT]
    raise ValueError(f"h={h} has only {len(result)} records within the preset bounds.")


def rebuild(group, directory, fetch, workers):
    from cytools import Polytope

    sources = shards(group, directory, fetch)
    rows = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(lambda v: scan(v, sources[v], group), sources):
            rows.update(part)
    order = {h: ordered_rows(rows, h, group) for h in group.heights}
    requests = defaultdict(lambda: defaultdict(set))
    for indices in order.values():
        for (v, rg, i), dual in indices:
            requests[v][rg].add(i)

    def read(v, estimate=False):
        with parquet(sources[v]) as file:
            if estimate:
                # Vertices occupy the first leaf column in the pinned schema.
                return sum(file.metadata.row_group(rg).column(0).total_compressed_size for rg in requests[v])
            result = {}
            for rg, ids in requests[v].items():
                table = file.read_row_group(rg, columns=["vertices"], use_threads=False)
                indices = sorted(ids)
                values = table.take(indices)["vertices"].to_pylist()
                result.update({(v, rg, i): value for i, value in zip(indices, values)})
            return result

    vertices = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if sum(pool.map(lambda v: read(v, estimate=True), requests)) > 2_000_000_000:
            raise RuntimeError("Compressed candidate vertex columns exceed the 2 GB per-group budget.")
        for part in pool.map(read, requests):
            vertices.update(part)
    return {
        str(h): [Polytope(vertices[idx]).dual().normal_form(backend="palp").tolist()
                 if dual else vertices[idx] for idx, dual in indices]
        for h, indices in order.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", choices=["all", *GROUPS], default="all")
    parser.add_argument("--data", type=Path, default=DATA, help="Folder containing hNNN_geometries.zip")
    parser.add_argument("--inputs", type=Path, help="Released prefixes (default DATA/inputs/vienna)")
    parser.add_argument("--rebuild", type=Path, help="Write checked reconstructions into this directory")
    parser.add_argument("--parquet-dir", type=Path, help="Local Parquet shards at the pinned revision")
    parser.add_argument("--fetch", action="store_true", help="Allow network reads for missing shards")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent Parquet readers")
    args = parser.parse_args()
    if bool(args.rebuild) != bool(args.parquet_dir or args.fetch) or args.workers < 1:
        parser.error("Use --rebuild with --parquet-dir or --fetch, and a positive worker count.")
    inputs = args.inputs or args.data / "inputs" / "vienna"
    if args.rebuild and inputs.resolve() == args.rebuild.resolve():
        parser.error("Rebuild into a separate directory to preserve the released inputs.")
    for name in (GROUPS if args.group == "all" else [args.group]):
        group = GROUPS[name]
        suffix = "" if name == "original" else f"_{name}"
        filename = f"verified_vienna{suffix}_prefixes.json.gz"
        with gzip.open(inputs / filename, "rt", encoding="utf-8") as file:
            document = json.load(file)
        if args.rebuild:
            # Keep the released checksums and protocol so any disagreement
            # in the new source ordering is caught before saving a result.
            document["prefixes"] = rebuild(group, args.parquet_dir, args.fetch, args.workers)
        verify(document, group, args.data)
        if args.rebuild:
            args.rebuild.mkdir(parents=True, exist_ok=True)
            with gzip.open(args.rebuild / filename, "xt", encoding="utf-8") as file:
                json.dump(document, file, separators=(",", ":"))
        print(f"{name} passed ({len(group.controls)} controls, {len(group.targets)} targets)")


if __name__ == "__main__":
    main()
