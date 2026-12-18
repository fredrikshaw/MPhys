"""Finish the unvisited portion of a standard geometry pass after a restart."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from threading import Event

from massdist_array import geometry_job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("h11", type=int)
    parser.add_argument("workers", type=int)
    parser.add_argument("attempt_seconds", type=int)
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    sample = json.loads((args.run / "polytopes.json").read_text())["vertices"]
    sample_hash = hashlib.sha256(json.dumps(sample, separators=(",", ":")).encode()).hexdigest()
    if (manifest["h11"] != args.h11 or manifest["sample_sha256"] != sample_hash
            or len(sample) != manifest["polytopes"] or manifest["precision_dps"] != 140):
        raise ValueError("Cannot resume: the saved geometry manifest does not match its sample.")
    target = manifest["triangulations"]
    jobs = []
    for i in range(len(sample)):
        directory = args.run / "partial_geometries" / f"polytope_{i:04d}"
        saved = sum(1 for _ in directory.glob("triangulation_*.npz"))
        counter = directory / "next_attempt.txt"
        attempted = int(counter.read_text()) if counter.is_file() else 0
        if saved < target and attempted < 3:
            jobs.append((attempted, i))
    print(f"Resuming standard preparation for {len(jobs)} polytopes. "
          "Previously exhausted polytopes will go to targeted retries.", flush=True)
    if not jobs:
        return
    stopped = Event()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(geometry_job, args.run, i, args.attempt_seconds, stopped): i
                   for _, i in sorted(jobs)}
        try:
            for future in as_completed(futures):
                i = futures[future]
                try:
                    saved = future.result()
                    print(f"Polytope {i}: {saved}/{target} saved", flush=True)
                except (OSError, ValueError, RuntimeError) as error:
                    print(f"Polytope {i}: {error}", flush=True)
        except KeyboardInterrupt:
            stopped.set()
            for future in futures:
                future.cancel()
            raise SystemExit("Preparation interrupted; geometry checkpoints retained.")


if __name__ == "__main__":
    main()
