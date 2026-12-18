"""Recreate the Vienna mass spectra exclusively from the saved arrays."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile, is_zipfile

import numpy as np

from runtime import publish

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def require(condition, h, message):
    if not condition:
        raise ValueError(f"h11={h} — {message}")


def verify_case(h, row, solver_hash):
    """Check the identity and coverage of one sample, including older small cases."""
    archive = DATA / f"h{h:03d}_geometries.zip"
    require(is_zipfile(archive), h, f"Missing or invalid {archive.name}. Check Git LFS.")
    with ZipFile(archive) as z, np.load(DATA / row["mass_file"], allow_pickle=False) as mass:
        corrupt = z.testzip()
        require(corrupt is None, h, f"Bad ZIP entry {corrupt}")
        manifest = json.loads(z.read("manifest.json"))
        vertices = json.loads(z.read("polytopes.json"))["vertices"]
        sample_hash = hashlib.sha256(json.dumps(vertices, separators=(",", ":")).encode()).hexdigest()
        require(sample_hash == manifest["sample_sha256"] == mass["sample_sha256"].item(),
                h, "The sample hashes differ")
        require(manifest["code_sha256"] == solver_hash, h, "The archived solver has changed")
        require(json.loads(z.read("sample_source.json"))["catalogue"] == "Kreuzer–Skarke Vienna query",
                h, "Unexpected catalogue")
        require(h == mass["h11"].item() == manifest["h11"], h, "Wrong Hodge number")
        for key in ("precision_dps", "planck_mass_ev", "kinetic_mass_factor", "W0"):
            require(mass[key].item() == manifest[key], h, f"Inconsistent {key}")
        names = [k for k in z.namelist() if k.endswith(".npz")]
        require(len(names) == len(set(names)) == row["geometries"], h, "Wrong checkpoint count")
        require(mass["masses_ev"].size == h * len(names), h, "Wrong mass array length")
        counts = mass["geometries_per_polytope"]
        require(len(vertices) == len(counts), h, "Sample size differs from the count table")
        by_polytope = Counter(Path(name).parent.name for name in names)
        expected = Counter({f"polytope_{i:04d}": int(n) for i, n in enumerate(counts) if n})
        require(by_polytope == expected, h, "Per-polytope counts differ")
        if "checkpoint_paths" in mass:
            require(sorted(mass["checkpoint_paths"].tolist()) == sorted(names), h, "Checkpoint IDs differ")
        return len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--verify", action="store_true",
                        help="Check all current Git LFS archives and compare the regenerated metrics.")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out == DATA or DATA in out.parents:
        parser.error("Choose a directory outside data/ to preserve the saved results.")
    status = json.loads((DATA / "status.json").read_text())
    if args.verify:
        if set(status) != {str(i) for i in range(1, 101)}:
            raise ValueError("Expected Hodge numbers 1 through 100")
        solver = ROOT / "runtime/bundle/massdist_sirius_h75_checkpointed/MassDist.py"
        solver_hash = hashlib.sha256(solver.read_bytes()).hexdigest()
        count = sum(verify_case(int(h), row, solver_hash) for h, row in status.items())
        print(f"Verified {count:,} geometry checkpoints across {len(status)} samples.")
    publish._render_plot(DATA, status, out)
    metrics = json.loads((out / "spectrum_metrics.json").read_text())
    if args.verify:
        original = json.loads((DATA / "spectrum_metrics.json").read_text())
        if original.keys() != metrics.keys() or metrics.keys() != status.keys():
            raise ValueError("The saved and regenerated sets of curves differ")
        for h, row in original.items():
            for key, value in row.items():
                require(math.isclose(metrics[h][key], value, rel_tol=1e-12, abs_tol=1e-14),
                        h, f"Regenerated value differs for {key}")
        print("All regenerated spectrum metrics match the saved values.")
    print(f"Wrote {len(metrics)} curves to {out} (PNG, PDF and JSON).")


if __name__ == "__main__":
    main()
