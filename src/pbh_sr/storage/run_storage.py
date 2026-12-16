"""Paths for simulation outputs. All run files live directly in a mass folder."""
import math
import re
from decimal import Decimal
from pathlib import Path

from pbh_sr.paths import RUNS_DIR

DATA_ROOT = RUNS_DIR


def number(value):
    """A readable decimal that round-trips to the same float."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Expected a finite numeric parameter")
    decimal = Decimal(repr(value)).normalize()
    if value and (abs(value) >= 1e4 or abs(value) < 1e-3):
        mantissa, exponent = format(decimal, "e").split("e")
        return f"{mantissa}e{int(exponent)}"
    return format(decimal, "f")


def run_prefix(root, *, alpha, mass_solar, fa_gev, model="fixed", max_n, spin, tag=None):
    """Build a filename stem, without modifying the filesystem.

    fa_gev is the decay scale used by the quartic rate model. For QCD runs
    the physical decay constant is also recorded in the run metadata.
    """
    if model not in ("fixed", "qcd"):
        raise ValueError("model must be 'fixed' or 'qcd'")
    if not float(fa_gev) > 0 or (model == "qcd" and not math.isfinite(fa_gev)):
        raise ValueError("Expected a positive model decay scale")
    if not float(alpha) > 0 or (mass_solar is not None and not float(mass_solar) > 0):
        raise ValueError("Expected positive alpha and mass")
    strength = "inf" if math.isinf(fa_gev) else number(fa_gev)
    coupling = "QCD_axion" if model == "qcd" else f"fixed_fa_{strength}GeV"
    mass = "M_unassigned" if mass_solar is None else f"M_{number(mass_solar)}Msun"
    stem = f"alpha_{number(alpha)}_{'QCD_' if model == 'qcd' else ''}fa_{strength}GeV_{mass}_n{int(max_n)}_spin{number(spin)}"
    if tag is not None:
        if not re.fullmatch(r"[A-Za-z0-9_.+\-]+", str(tag)):
            raise ValueError("Run tags must be a single filename component")
        stem += "_" + str(tag)
    return Path(root) / coupling / mass / stem


def artifact(prefix, name):
    """Append the artifact name without treating decimal points as extensions."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Expected a simple artifact filename")
    return prefix.with_name(prefix.name + "_" + name)
