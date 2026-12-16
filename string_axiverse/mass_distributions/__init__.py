"""Mass distributions from Calabi–Yau geometries and reference data."""

import os
from pathlib import Path

# Keep this workflow usable outside the superradiance environment.
_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_RUNS = _ROOT / "runs" if (_ROOT / "pyproject.toml").is_file() else Path.cwd() / "runs"
RUNS_DIR = Path(os.environ.get("MPHYS_RUNS_DIR", _DEFAULT_RUNS)).expanduser().resolve()
OUTPUT_DIR = RUNS_DIR / "string_axiverse" / "mass_distributions"


def _limit_threads():
    # Match the standalone scripts before NumPy and CYTools load in each worker.
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
    ):
        os.environ.setdefault(name, "1")


def main():
    """Run a single spectrum without passing its Python result to sys.exit."""
    _limit_threads()
    from .MassDist import main as run

    run()


def sweep():
    """Run the multi-Hodge-number pilot."""
    _limit_threads()
    from .MassDistSweep import main as run

    return run()
