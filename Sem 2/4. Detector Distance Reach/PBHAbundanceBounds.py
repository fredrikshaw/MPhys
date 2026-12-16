"""Allowed PBH dark-matter fractions from Kavanagh's PBHbounds review envelopes.

Evaluate on the component PBH mass in solar masses. The input curves represent
the observational models selected for PBHbounds' review plot. For an extended
population evaluated at its central mass, this gives a representative-mass
benchmark. The source-specific mass-distribution likelihoods are not folded.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

DATA = (Path(__file__).resolve().parents[2] / 'Primordial Black Hole Superradiance' /
        'Plotting Code' / 'data' / 'PBHbounds')
CATEGORIES = ('Evaporation', 'Microlensing', 'Accretion', 'GWs', 'Dynamical')


@lru_cache(maxsize=1)
def _review_curves():
    provenance = json.loads((DATA/'provenance.json').read_text())
    digests = {item['path']:item['sha256'] for item in provenance['files']}
    curves = {}
    for category in CATEGORIES:
        relative = 'bounds/' + category + '.txt'
        path = DATA/relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != digests[relative]:
            raise ValueError(f'PBHbounds checksum mismatch: {path}')
        m, f = np.loadtxt(path, unpack=True)
        if (not np.all(np.isfinite(m)) or not np.all(np.isfinite(f))
                or np.any(m <= 0) or np.any(f <= 0) or np.any(np.diff(m) <= 0)):
            raise ValueError(f'Invalid tabulated PBH abundance curve: {path}')
        curves[category] = (np.log(m), np.log(f))
    return curves


def max_pbh_fraction(mass_solar, *, return_source=False):
    """Pointwise strongest applicable review upper bound, capped at a fraction of one.

    Positive scalar and array-like masses are supported. Use return_source=True
    for the active category, or 'physical_cap' when no bound is below one.
    The endpoint values of finite tables are never extrapolated.
    """
    m = np.asarray(mass_solar, dtype=float)
    if np.any(~np.isfinite(m)) or np.any(m <= 0):
        raise ValueError('PBH component masses must be positive and finite')
    logm = np.log(m)
    curves = _review_curves()
    values = [np.zeros_like(logm)]
    for x, y in curves.values():
        values.append(np.interp(logm, x, y, left=np.inf, right=np.inf))
    values = np.stack(values)
    f = np.exp(np.min(values, axis=0))
    if f.ndim == 0:
        f = float(f)
    if not return_source:
        return f
    labels = np.asarray(('physical_cap', *curves))[np.argmin(values, axis=0)]
    return f, str(labels) if m.ndim == 0 else labels
