"""One-event radii about the Sun for cosmological PBH binary merger-rate densities.

Franciolini, Maharana & Muia (2022), arXiv:2205.02153, Sec. 2.3, Eqs. 2.24–2.27.
Lengths are kpc; rates are per kpc^3 per year. Use on homogeneous merger rates.
"""
import numpy as np
from scipy.optimize import brentq

R_SUN_KPC = 8.0
R_SCALE_KPC = 15.6
RHO_SUN = 7.9e-3 * 1e9  # Msun/kpc^3
RHO_MEAN = 0.12 * 2.77536627e11 / 1e9  # Omega_c h^2 times rho_crit/h^2, Msun/kpc^3

LOCAL_OVERDENSITY = RHO_SUN / RHO_MEAN
_X_SUN = R_SUN_KPC / R_SCALE_KPC
_NFW_NORM = LOCAL_OVERDENSITY * _X_SUN * (1.0 + _X_SUN)**2
# Return to the homogeneous density where the NFW profile reaches the cosmic mean.
_X_JOIN = brentq(lambda x: x * (1.0 + x)**2 - _NFW_NORM, 0.0, np.cbrt(_NFW_NORM))
R_JOIN_KPC = R_SCALE_KPC * _X_JOIN


def _nfw_mass(x):
    return np.log1p(x) - x / (1.0 + x)


def _halo_volume_factor(r):
    """Return 3/(4 pi) times the effective volume for R_sun <= r <= R_join."""
    return (LOCAL_OVERDENSITY * R_SUN_KPC**3
            + 3.0 * _NFW_NORM * R_SCALE_KPC**3
            * (_nfw_mass(r/R_SCALE_KPC) - _nfw_mass(_X_SUN)))


_EXCESS_VOLUME_FACTOR = _halo_volume_factor(R_JOIN_KPC) - R_JOIN_KPC**3


def effective_volume_kpc3(distance_kpc):
    """Return the cumulative density-weighted volume entering the Poisson mean."""
    r = np.asarray(distance_kpc, dtype=float)
    if np.any(r < 0):
        raise ValueError("distance must be nonnegative")
    factor = np.where(r <= R_SUN_KPC, LOCAL_OVERDENSITY*r**3,
                      np.where(r >= R_JOIN_KPC, r**3 + _EXCESS_VOLUME_FACTOR,
                               _halo_volume_factor(r)))
    volume = 4.0*np.pi/3.0 * factor
    return float(volume) if volume.ndim == 0 else volume


def homogeneous_radius_to_galactic_kpc(uniform_radius_kpc):
    """Solve the weighted-volume equation for a previously homogeneous event radius."""
    uniform = np.asarray(uniform_radius_kpc, dtype=float)
    radii = np.full(uniform.shape, np.nan)
    local_limit = R_SUN_KPC * np.cbrt(LOCAL_OVERDENSITY)
    halo_limit = np.cbrt(_halo_volume_factor(R_JOIN_KPC))
    local = (uniform >= 0.0) & (uniform <= local_limit)
    radii[local] = uniform[local] / np.cbrt(LOCAL_OVERDENSITY)
    far = uniform >= halo_limit
    radii[far] = uniform[far] * np.cbrt(1.0 - (np.cbrt(_EXCESS_VOLUME_FACTOR) / uniform[far])**3)
    for idx in np.flatnonzero((uniform > local_limit) & (uniform < halo_limit)):
        target = uniform.flat[idx]**3
        radii.flat[idx] = brentq(lambda r: _halo_volume_factor(r) - target, R_SUN_KPC, R_JOIN_KPC)
    return float(radii) if radii.ndim == 0 else radii


def rate_density_to_distance_kpc(rate_density_kpc, exposure_years=1.0):
    """Distance enclosing one expected merger in the specified exposure."""
    if not np.isfinite(exposure_years) or exposure_years <= 0:
        raise ValueError("exposure_years must be finite and positive")
    rate = np.asarray(rate_density_kpc, dtype=float)
    uniform = np.full(rate.shape, np.nan)
    valid = np.isfinite(rate) & (rate > 0)
    uniform[valid] = np.cbrt(3.0/(4.0*np.pi)) / np.cbrt(rate[valid]) / np.cbrt(exposure_years)
    return homogeneous_radius_to_galactic_kpc(uniform)
