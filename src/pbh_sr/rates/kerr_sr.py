"""Signed Kerr growth rates in units of mu, matching native/common/kerr_sr.hpp."""
import math
from pathlib import Path
from functools import lru_cache

import numpy as np
from pbh_sr.paths import RATES_DATA


def _stencil(pos, first, last):
    start = min(max(int(pos)-1, first), last-3)
    t = pos-start
    weights = np.array([-(t-1)*(t-2)*(t-3)/6, t*(t-2)*(t-3)/2,
                        -t*(t-1)*(t-3)/2, t*(t-1)*(t-2)/6])
    return start, weights


class KerrScalarRates:
    """Interpolate the signed occupation rate and real horizon energy at one state."""
    def __init__(self, levels, path=None):
        path = Path(path or RATES_DATA/"superradiance"/"kerr"/"growth.bin")
        with path.open("rb") as inp:
            if inp.read(8) != b"KERRSR01":
                raise ValueError("Expected KERRSR01 growth table")
            modes = np.fromfile(inp, dtype="<i4", count=64).reshape(32, 2)
            crit = np.fromfile(inp, dtype="<f8", count=121*32*2).reshape(121, 32, 2)
            offset = inp.tell()
        grid = np.memmap(path, dtype="<f8", mode="r", offset=offset, shape=(121,100,32,2))
        slots = {(n,l,l): j for j,(n,l) in enumerate(modes)}
        try:
            self.ids = np.array([slots[tuple(level)] for level in levels], dtype=int)
        except KeyError as e:
            raise ValueError(f"No scalar Kerr table for level {e.args[0]}") from e
        self.m = modes[self.ids, 1]
        self.critical = crit[:, self.ids]
        self.grid = grid

    def threshold(self, alpha):
        """Critical horizon angular velocity divided by mu."""
        if not .007 <= alpha <= 1.20:
            raise ValueError("Kerr table requires 0.007 <= alpha <= 1.20")
        j = min(int(100*alpha), 119)
        h = .01 if j else .003
        t = (alpha-(j/100 if j else .007))/h
        u,du = self.critical[j].T
        v,dv = self.critical[j+1].T
        d = (v-u)/h
        return u+h*t*(du+t*((3*d-2*du-dv)+t*(du+dv-2*d)))

    def evaluate(self, alpha, spin):
        """Return arrays (Gamma_N / mu, omega_R / mu) in the requested basis."""
        if not 0 <= spin <= .99:
            raise ValueError("Kerr table requires 0 <= spin <= 0.99")
        cut = self.threshold(alpha)
        si, sw = _stencil(100*spin, 0, 99)
        if alpha < .01:
            t = (alpha-.007)/.003
            xi, xw = 0, np.array([1-t,t,0.,0.])
        else:
            xi, xw = _stencil(100*alpha, 1, 120)
        logk, energy = np.einsum("i,j,ijld->dl", xw, sw, self.grid[xi:xi+4, si:si+4])[:, self.ids]
        v = spin / (2*(1+math.sqrt(1-spin**2))*alpha)
        rate = np.exp(logk+(4*self.m+5)*math.log(alpha))*self.m*(v-cut)
        return rate, energy


@lru_cache(maxsize=32)
def _one(n, l, m):
    return KerrScalarRates([(n,l,m)])


def gamma_tilde_sr(alpha, spin, n=2, l=1, m=1):
    """Signed occupation growth in dimensionless time tau=mu*t."""
    return float(_one(n,l,m).evaluate(alpha, spin)[0][0])
