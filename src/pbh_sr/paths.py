"""Locations shared by commands and libraries, independent of the calling directory."""
import os
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
_SOURCE = _PACKAGE.parent.name == "src" and (_PACKAGE.parents[1] / "pyproject.toml").is_file()
PROJECT_ROOT = _PACKAGE.parents[1] if _SOURCE else Path.cwd()
_ASSETS = PROJECT_ROOT if _SOURCE else _PACKAGE
RATES_DATA = _ASSETS / "rates_data"
DATA_DIR = _ASSETS / "data"
RUNS_DIR = Path(os.environ.get("MPHYS_RUNS_DIR", PROJECT_ROOT / "runs")).expanduser().resolve()
