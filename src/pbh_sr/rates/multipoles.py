"""Hydrogenic GW rates for m = ell. See rates/gw/DERIVATION.md."""
import csv
from functools import lru_cache

import numpy as np

from pbh_sr.paths import RATES_DATA

MODELS = ("multipole", "paper", "quadrupole", "all-leading", "same-l", "legacy")
TABLE = RATES_DATA / "gw" / "transitions_n8.csv"
_SPEC = "spdfghik"


@lru_cache(None)
def _coefficients(model):
    if model not in MODELS:
        raise ValueError(f"Choose one of {MODELS}, got {model!r}")
    rates = {}
    with TABLE.open(newline="") as file:
        for row in csv.DictReader(file):
            hi, lo = row["upper"], row["lower"]
            key = tuple(map(int, hi[:2] + lo[:2]))
            if model in ("legacy", "same-l"):
                include = key[1] == key[3]
            elif model == "quadrupole":
                include = float(row["C_I2"]) > 0
            elif model == "paper":
                include = row["default"] == "1" or (hi, lo) == ("433", "322")
            else:
                include = row["default"] == "1" or model == "all-leading"
            if include:
                if key in rates:
                    raise ValueError(f"Double counted transition {hi}->{lo}")
                rates[key] = (float(row["T_prefactor"]), int(row["power_alpha"]))
    return rates


def available(ni, li, nj, lj, model="multipole"):
    """Whether a pair belongs to the chosen downward transition network."""
    return (ni, li, nj, lj) in _coefficients(model)


def dimensionless_rate(ni, li, nj, lj, alpha0, q, model="multipole"):
    """T = G M0² Γ/μ. Occupations and the multiplicity of the pair are excluded."""
    prefactor, p = _coefficients(model)[ni, li, nj, lj]
    if model == "legacy":
        from .ParamCalculator import calc_transition_rate
        if np.ndim(q) or np.ndim(alpha0):
            return np.vectorize(lambda a, mass: dimensionless_rate(
                ni, li, nj, lj, a, mass, model), otypes=[float])(alpha0, q)
        alpha = alpha0*q
        omega = alpha0*alpha**2 / 2.0 * (1.0/nj**2 - 1.0/ni**2)
        rate = calc_transition_rate(f"{ni}{_SPEC[li]} {nj}{_SPEC[lj]}", alpha, omega, G_N=1., r_g=q)
        return float(rate) / alpha0
    return prefactor * alpha0**p * q**(p-2)


def physical_rate(ni, li, nj, lj, alpha, rg, G_N, model="multipole"):
    """Γ = P/(ω N_i N_j) with hbar=c=1 and rg the instantaneous gravitational radius."""
    prefactor, p = _coefficients(model)[ni, li, nj, lj]
    if model == "legacy":
        from .ParamCalculator import calc_transition_rate
        if np.ndim(rg) or np.ndim(alpha):
            return np.vectorize(lambda a, radius: physical_rate(
                ni, li, nj, lj, a, radius, G_N, model), otypes=[float])(alpha, rg)
        omega = alpha**3/(2*rg)*(1/nj**2 - 1/ni**2)
        return calc_transition_rate(f"{ni}{_SPEC[li]} {nj}{_SPEC[lj]}", alpha, omega, G_N, rg)
    return G_N * prefactor * alpha**(p+1) / rg**3
