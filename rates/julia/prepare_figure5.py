"""Prepare the pinned Axion_SR solver and the 15 eigenvalue tables for Figure 5."""
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = ROOT / "external" / "Axion_SR"
TABLES = ROOT / "rates_data" / "julia" / "figure5"
UPSTREAM = "https://github.com/SamWitte/Axion_SR.git"
REVISION = "076959e7df7133f1c256677c681b99d772d0158a"
MODES = ("211", "322", "411", "422", "433")


def prepare_checkout(repo):
    if not (repo / ".git").exists():
        raise SystemExit(f"Expected an Axion_SR Git checkout at {repo}")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if revision != REVISION:
        raise SystemExit(f"Figure 5 uses {REVISION}, but {repo} is at {revision}. "
                         "Move the existing checkout aside and rerun setup.")
    for name in ("source_changes.patch", "eigenvalue_paths.patch"):
        apply_patch(repo, HERE / name)
    extract_tables(repo)


def apply_patch(repo, patch):
    applied = subprocess.run(["git", "apply", "--reverse", "--check", patch],
                             cwd=repo, stderr=subprocess.DEVNULL)
    if applied.returncode:
        subprocess.run(["git", "apply", "--check", patch], cwd=repo, check=True)
        subprocess.run(["git", "apply", patch], cwd=repo, check=True)



def extract_tables(repo):
    TABLES.mkdir(exist_ok=True, parents=True)
    rate_dir = repo / "src" / "rate_sve"
    with ZipFile(rate_dir / "Eigs.zip") as tables:
        for mode in MODES:
            for name in (f"Imag_zeroC_{mode}.dat", f"Imag_ergC_pos_{mode}.npz",
                         f"Imag_ergC_neg_{mode}.npz"):
                data = tables.read(name)
                dest = TABLES / name
                if dest.exists() and dest.read_bytes() != data:
                    raise SystemExit(f"{dest} differs from Eigs.zip. Move the file aside to restore it.")
                if not dest.exists():
                    dest.write_bytes(data)


def main():
    REPO.parent.mkdir(parents=True, exist_ok=True)
    if REPO.exists():
        prepare_checkout(REPO)
    else:
        # Finish preparing a new checkout before making it visible to the runner.
        with tempfile.TemporaryDirectory(dir=REPO.parent) as temp:
            repo = Path(temp) / "Axion_SR"
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "remote", "add", "origin", UPSTREAM], cwd=repo, check=True)
            subprocess.run(["git", "fetch", "--depth=1", "origin", REVISION], cwd=repo, check=True)
            subprocess.run(["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=repo, check=True)
            prepare_checkout(repo)
            repo.rename(REPO)
    print(f"Prepared Axion_SR {REVISION} and the Figure 5 eigenvalue tables in {TABLES}")


if __name__ == "__main__":
    main()
