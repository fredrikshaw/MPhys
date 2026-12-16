"""Hydrogenic GW transition powers, using Benabou (2612.23131) and
Cannizzaro, Spieksma & Witte (2611.15865). See DERIVATION.md for conventions.
"""
from argparse import ArgumentParser
from csv import DictWriter
from fractions import Fraction
from functools import lru_cache
from math import comb, factorial, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre, sph_harm_y

DEFAULT = Path(__file__).resolve().parents[2] / "rates_data/gw/transitions_n8.csv"


@lru_cache(None)
def radial(n, l):
    """Factor R = sqrt(norm) exp(-x/n) sum_j p_j x^(l+j)."""
    norm = Fraction(4 * factorial(n-l-1), n**4 * factorial(n+l))
    p = tuple((-1)**j * comb(n+l, n-l-1-j) * Fraction(2, n)**(l+j) / factorial(j)
              for j in range(n-l))
    return norm, p


def moment(a, b, power):
    """Integrate the Laguerre product exactly before taking its square root factor."""
    na, la = a
    nb, lb = b
    beta = Fraction(1, na) + Fraction(1, nb)
    u, pa = radial(*a)
    v, pb = radial(*b)
    total = Fraction(0)
    for i, x in enumerate(pa):
        for j, y in enumerate(pb):
            s = power + la + lb + i + j
            total += x*y * factorial(s) / beta**(s+1)
    return float(total) * sqrt(float(u*v))


@lru_cache(None)
def angular(la, lb, L, current, order):
    """Spherical harmonics use the Condon–Shortley convention. m_a=l_a etc."""
    m = la - lb
    if abs(m) > L or L > la + lb or (la+lb+L) % 2 != int(current):
        return 0.
    nodes, weights = roots_legendre(order)
    if not current:
        theta = np.arccos(nodes)
        a, b, out = (sph_harm_y(l, k, theta, 0.).real
                     for l, k in ((la, la), (lb, lb), (L, m)))
        return 2*pi * float(weights @ (a*b*out))
    # Eq. C18 uses dtheta rather than d(cos theta). Include pi/L here.
    theta = (nodes+1)*pi/2
    def wave(l, k):
        val, grad = sph_harm_y(l, k, theta, 0., diff_n=1)
        return val.real, grad[:, 0].real
    a, da = wave(la, la)
    b, db = wave(lb, lb)
    out, dout = wave(L, m)
    integrand = m*(a*db-b*da)*out - (la+lb)*a*b*dout
    return (pi/L)*(pi/2)*float(weights @ integrand)


def coefficient(a, b, L, current=False, order=64):
    """Return C multiplying G mu^4 N_a N_b alpha^p in the emitted power."""
    if a[0] <= b[0]:
        raise ValueError("The transition requires n_a > n_b at hydrogenic order")
    k = (1/b[0]**2 - 1/a[0]**2)/2
    ang = angular(a[1], b[1], L, current, order)
    if not ang:
        return 0.
    overlap = moment(a, b, L+1 if current else L+2) * ang
    odd_fact = factorial(2*L+1) // (2**L * factorial(L))
    factor = 16*pi*L*(L+2)/((L-1)*(L+1)) if current else 4*pi*(L+1)*(L+2)/((L-1)*L)
    return 2*factor/odd_fact**2 * k**(2*L+2) * overlap**2


def rows(nmax=8, order=64):
    levels = [(n, l) for n in range(2, nmax+1) for l in range(1, n)]
    for a in levels:
        for b in levels:
            if a[0] <= b[0] or abs(a[1]-b[1]) > 3:
                continue
            c2 = coefficient(a, b, 2, order=order)
            j2 = coefficient(a, b, 2, current=True, order=order)
            c3 = coefficient(a, b, 3, order=order)
            if not c2+j2+c3:
                continue
            k = (1/b[0]**2 - 1/a[0]**2)/2
            yield dict(upper=f"{a[0]}{a[1]}{a[1]}", lower=f"{b[0]}{b[1]}{b[1]}",
                       delta_m=a[1]-b[1], k=k, C_I2=c2, C_J2=j2, C_I3=c3,
                       power_alpha=8 if c2 else 10, T_prefactor=(c2+j2+c3)/k,
                       default=int(bool(c2) or (a, b) == ((3, 2), (2, 1))))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    data = list(rows())
    reference = list(rows(order=96))
    errors = [abs(row[key]/check[key]-1) for row, check in zip(data, reference, strict=True)
              for key in ("C_I2", "C_J2", "C_I3") if check[key]]
    print(f"64 vs 96 angular nodes, maximum relative difference {max(errors):.3g}")
    for field in ("C_I2", "C_J2", "C_I3", "default"):
        print(field, sum(bool(row[field]) for row in data))
    leading = next(row for row in data if (row['upper'], row['lower']) == ('322', '211'))
    print("322 -> 211", leading)
    if max(errors) > 1e-10 or not np.isclose(leading['C_J2']+leading['C_I3'], 3.637e-7, rtol=2e-4, atol=0):
        raise ArithmeticError("Check angular integration or Eq. (13) normalization")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as out:
        writer = DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
