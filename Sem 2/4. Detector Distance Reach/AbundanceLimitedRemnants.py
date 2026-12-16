"""Galactic one-event radii for spin-selected early-binary PBH remnants."""
import csv
from pathlib import Path
import sys

import numpy as np

from GalacticMergerRate import rate_density_to_distance_kpc
from PBHAbundanceBounds import max_pbh_fraction

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '6. PBH spin and mass distribution'))
from MergerRate import nu_threshold_from_spin_threshold, rate_grid


def remnant_bound_rows(masses_solar, *, paper_normalized=True):
    """Evaluate the comparison's lognormal population at the upper abundance benchmark.

    The abundance is evaluated at the individual component number median M_rem/2.
    The cosmological rate still integrates over the full width in each component.
    """
    masses = np.asarray(masses_solar, dtype=float)
    if masses.ndim != 1 or not np.all(np.isfinite(masses) & (masses > 0)):
        raise ValueError('Expected positive finite remnant masses')
    central_masses = masses / 2
    fractions, sources = max_pbh_fraction(central_masses, return_source=True)
    nu_cut = nu_threshold_from_spin_threshold(a_star_threshold=.6, model='matched')
    sigma = .5
    def cosmic_rate(central, fraction):
        component = np.geomspace(central*np.exp(-5*sigma), central*np.exp(5*sigma), 90)
        m1,m2,differential = rate_grid(component, component, m_c=central, sigma=sigma,
                                       fpbh=float(fraction), t_over_t0=1., nu_threshold=nu_cut)
        if paper_normalized:
            differential = differential*m1*m2  # psi_log = m*p(m), once per component
        return 1e-18*np.trapezoid(np.trapezoid(differential, x=component, axis=1), x=component)

    rows = []
    for remnant, central, fraction, source in zip(masses, central_masses, fractions, sources, strict=True):
        rate = cosmic_rate(central, fraction)
        radius = rate_density_to_distance_kpc(rate)
        fixed_radii = []
        for fixed_fraction in (1., 1e-4):
            fixed_rate = rate if fraction == fixed_fraction else cosmic_rate(central, fixed_fraction)
            fixed_radii.append(rate_density_to_distance_kpc(fixed_rate))
        if not np.all(np.isfinite([radius, *fixed_radii])) or min(radius, *fixed_radii) <= 0:
            raise ValueError(f'Invalid merger radius at M_rem={remnant}')
        rows.append(dict(remnant_mass_solar=remnant, component_median_solar=central,
                         sigma_lnM=sigma, f_pbh_max=fraction, limiting_category=source,
                         cosmological_spin_selected_rate_kpc3_yr=rate, galactic_radius_kpc=radius,
                         radius_f1_kpc=fixed_radii[0], radius_f1em4_kpc=fixed_radii[1]))
    return rows


def save_remnant_bound_rows(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
