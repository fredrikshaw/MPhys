"""Restore the scattering tables from the exact Axion_SR release used by the solver."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "rates_data" / "self_interactions"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?",
                        default=ROOT / "external/Axion_SR/src/rate_sve/Rates.zip")
    parser.add_argument("--output", type=Path, default=DATA / "rates")
    args = parser.parse_args()
    source = json.loads((DATA / "provenance.json").read_text())
    if not args.archive.is_file():
        parser.error("Supply Rates.zip or run python rates/julia/prepare_figure5.py first.")
    with args.archive.open("rb") as archive:
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
    if digest != source["archive_sha256"]:
        parser.error("Rates.zip does not match the revision recorded in provenance.json")
    args.output.mkdir(exist_ok=True, parents=True)
    count = 0
    with ZipFile(args.archive) as tables:
        for name, checksum in source["files"].items():
            if Path(name).name != name or not name.endswith(".dat"):
                parser.error(f"Unexpected table name in provenance.json: {name}")
            data = tables.read(name)
            if hashlib.sha256(data).hexdigest() != checksum:
                parser.error(f"Unexpected checksum for {name}")
            target = args.output / name
            if target.exists():
                if target.read_bytes() != data:
                    parser.error(f"Local changes to {target}. Use --output to extract to another folder.")
            else:
                with target.open("xb") as stream:
                    stream.write(data)
                count += 1
    print(f"Verified {len(source['files'])} tables, restored {count} under {args.output}")


if __name__ == "__main__":
    main()
