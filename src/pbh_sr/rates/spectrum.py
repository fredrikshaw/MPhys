"""Real scalar bound-state energies in units of the axion rest mass.

Baumann et al., arXiv:1908.10370, Eqs. (2.28)–(2.29). Spin splitting
starts at fifth order. No quartic or cloud gravitational shifts here.
"""


def fine(n, l):
    return (15./8. - 3.*n/(l + .5)) / n**4


def energy(n, l, alpha, order=4):
    """omega_nlm / mu, evaluated at instantaneous alpha = alpha0 M/M0."""
    if order not in (2, 4):
        raise ValueError("Spectrum order must be 2 or 4")
    a2 = alpha*alpha
    base = 1. - a2/(2.*n*n)
    return base if order == 2 else base + a2*a2*fine(n, l)


def denergy(n, l, alpha, order=4):
    """Derivative of the dimensionless energy with respect to alpha."""
    if order not in (2, 4):
        raise ValueError("Spectrum order must be 2 or 4")
    base = -alpha/(n*n)
    return base if order == 2 else base + 4.*alpha**3*fine(n, l)


def gap(ni, li, nj, lj, alpha, order=4):
    """Signed splitting, avoiding cancellation of the common rest mass."""
    if order not in (2, 4):
        raise ValueError("Spectrum order must be 2 or 4")
    k = .5*(1./nj**2 - 1./ni**2)
    a2 = alpha*alpha
    return a2*k if order == 2 else a2*(k + a2*(fine(ni, li)-fine(nj, lj)))
