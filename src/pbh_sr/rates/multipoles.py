"""Hydrogenic GW rates for m = ell. See rates/gw/DERIVATION.md."""
import csv
from functools import lru_cache

import numpy as np

from pbh_sr.paths import RATES_DATA
from . import spectrum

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


def leading_rate(ni, li, nj, lj, alpha0, q, model="multipole"):
    """T = G M0² Γ/μ. Occupations and the multiplicity of the pair are excluded."""
    prefactor, p = _coefficients(model)[ni, li, nj, lj]
    if model == "legacy":
        from .ParamCalculator import calc_transition_rate
        if np.ndim(q) or np.ndim(alpha0):
            return np.vectorize(lambda a, mass: leading_rate(
                ni, li, nj, lj, a, mass, model), otypes=[float])(alpha0, q)
        alpha = alpha0*q
        omega = alpha0*alpha**2 / 2.0 * (1.0/nj**2 - 1.0/ni**2)
        rate = calc_transition_rate(f"{ni}{_SPEC[li]} {nj}{_SPEC[lj]}", alpha, omega, G_N=1., r_g=q)
        return float(rate) / alpha0
    return prefactor * alpha0**p * q**(p-2)


@lru_cache(None)
def _octupole_weights():
    # For an odd-parity line the two angular moments have different
    # frequency powers. Keep their relative contributions separate.
    weights = {}
    with TABLE.open(newline="") as stream:
        for row in csv.DictReader(stream):
            c3 = float(row["C_I3"])
            total = float(row["C_I2"]) + float(row["C_J2"]) + c3
            key = tuple(map(int, row["upper"][:2] + row["lower"][:2]))
            weights[key] = c3 / total
    return weights


def octupole_weight(ni, li, nj, lj, model="multipole"):
    """Fraction of the leading rate from the mass octupole, or -1 for legacy."""
    return -1. if model == "legacy" else _octupole_weights()[ni, li, nj, lj]


def phase_correction(ni, li, nj, lj, alpha, model="multipole"):
    """Signed (new rate)/(Bohr rate) from the multipole phase space."""
    k = .5*(1./nj**2 - 1./ni**2)
    r = 1. + alpha*alpha*((spectrum.fine(ni, li)-spectrum.fine(nj, lj))/k)
    if model == "legacy":
        # Existing expressions give the power, so only the divisor changes.
        return 1./r
    w = octupole_weight(ni, li, nj, lj, model)
    return r**5 * ((1.-w) + w*r*r)


def dimensionless_rate(ni, li, nj, lj, alpha0, q, model="multipole", order=4):
    """Signed T referenced to the tabulated order. Negative means j -> i."""
    leading = leading_rate(ni, li, nj, lj, alpha0, q, model)
    if order == 2:
        return leading
    if order != 4:
        raise ValueError("Spectrum order must be 2 or 4")
    return leading*phase_correction(ni, li, nj, lj, alpha0*q, model)


def physical_rate(ni, li, nj, lj, alpha, rg, G_N, model="multipole", order=4):
    """Signed per-pair rate in natural units, with instantaneous rg = G M."""
    return G_N*alpha/rg**3 * dimensionless_rate(ni, li, nj, lj, alpha, 1., model, order)


def correct_bundle(rates, levels, pairs, alpha0, q, model="multipole"):
    """Convert a leading-power native fit to the fourth-order spectrum.

    Rates must be ordered by level then by pair along axis zero.
    Multidimensional arrays allow time-dependent mass ratios.
    """
    out = np.array(rates, dtype=float, copy=True)
    if out.shape[0] != len(levels)+len(pairs):
        raise ValueError("Inconsistent number of GW channels")
    alpha = alpha0*np.asarray(q)
    for i, (n, l, _) in enumerate(levels):
        out[i] *= spectrum.energy(n, l, alpha, 2)/spectrum.energy(n, l, alpha)
    for k, pair in enumerate(pairs, start=len(levels)):
        i, j = pair[:2]
        out[k] *= phase_correction(*levels[i][:2], *levels[j][:2], alpha, model)
    return out
