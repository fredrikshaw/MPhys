"""One-merger-per-year inspiral boundary for monochromatic, equal-mass early binaries.

The two HFGW shark-fin distance tables already include the local halo. At fixed
symmetric mass ratio, changing f_PBH is exactly equivalent to changing the mass
in the cosmic early-binary rate. Applying this identity to the tabulated radius
retains the original Galactic profile. See Aggarwal et al., arXiv:2501.11723,
Fig. 3 and Eq. (51), and Franciolini et al., arXiv:2205.02153, Eqs. (2.6–2.9).
"""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RATE_MASS_POWER = 32. / 37.


@lru_cache(maxsize=4096)
def _weight(fraction, detector_dir):
    # A monochromatic population has <m²>/<m>²=1 and Mtot/<m>=2.
    merger_dir = str(Path(detector_dir).parent / "6. PBH spin and mass distribution")
    if merger_dir not in sys.path:
        sys.path.insert(0, merger_dir)
    from MergerRate import suppression_s1, suppression_s2

    return float(fraction**(53./37.) * suppression_s1(2., 1., 1., fraction)
                 * suppression_s2(1., fraction))


def _load_reference(detector_dir, code):
    table = detector_dir / "data" / "shark_fin" / f"dyr_fPBH={code}_STDRate.txt"
    mass, radius = np.loadtxt(table, unpack=True)
    if (not np.all(np.isfinite(mass) & np.isfinite(radius) & (mass > 0) & (radius > 0))
            or not np.all(np.diff(mass) > 0) or not np.all(np.diff(radius) > 0)):
        raise ValueError(f"Invalid inspiral merger-radius reference: {table}")
    return mass, radius


def inspiral_event_radius_kpc(chirp_mass_solar, fpbh, detector_dir=HERE):
    """Return the one-year event radius, using the supplied chirp-mass convention."""
    detector_dir = Path(detector_dir).resolve()
    mass, fraction = np.broadcast_arrays(np.asarray(chirp_mass_solar, float), np.asarray(fpbh, float))
    if np.any(~np.isfinite(mass) | (mass <= 0) | ~np.isfinite(fraction) | (fraction <= 0) | (fraction > 1)):
        raise ValueError("Require positive finite chirp masses and 0 < f_PBH <= 1")

    unique_f, inv = np.unique(fraction, return_inverse=True)
    g1 = _weight(1., detector_dir)
    log_ratio = np.array([np.log(g1 / _weight(f, detector_dir)) for f in unique_f])
    # Rbar(M_c,f)=Rbar(M_c,1)*g(f)/g(1), and Rbar(M_c,1) scales as M_c^(-32/37).
    log_equiv_mass = np.log(mass.ravel()) + log_ratio[inv.ravel()] / RATE_MASS_POWER

    ref_mass, ref_radius = _load_reference(detector_dir, "1")
    other_mass, other_radius = _load_reference(detector_dir, "1em3")
    other_mass = other_mass * (g1 / _weight(1e-3, detector_dir))**(1./RATE_MASS_POWER)
    tail = other_mass > ref_mass[-1]
    mass_grid = np.concatenate((ref_mass, other_mass[tail]))
    radius_grid = np.concatenate((ref_radius, other_radius[tail]))
    if np.any(np.diff(radius_grid) <= 0):
        raise ValueError("Published inspiral radius tables disagree at the join")
    log_mass_grid = np.log(mass_grid)
    result = np.exp(np.interp(log_equiv_mass, log_mass_grid, np.log(radius_grid)))

    # Outside the joint tabulation, use its physical asymptotes, anchored at the
    # edge. The far-field effective volume includes the enclosed halo excess.
    below = log_equiv_mass < log_mass_grid[0]
    if below.any():
        from GalacticMergerRate import R_SUN_KPC
        if radius_grid[0] >= R_SUN_KPC:
            raise ValueError("Low-end inspiral radius is outside the local-density branch")
        result[below] = radius_grid[0] * np.exp((log_equiv_mass[below] - log_mass_grid[0]) * RATE_MASS_POWER/3.)
    above = log_equiv_mass > log_mass_grid[-1]
    if above.any():
        from GalacticMergerRate import R_JOIN_KPC, effective_volume_kpc3, homogeneous_radius_to_galactic_kpc
        if radius_grid[-1] <= R_JOIN_KPC:
            raise ValueError("High-end inspiral radius is still within the Galactic density transition")
        uniform_edge = np.cbrt(3*effective_volume_kpc3(radius_grid[-1]) / (4*np.pi))
        uniform = uniform_edge * np.exp((log_equiv_mass[above]-log_mass_grid[-1])*RATE_MASS_POWER/3.)
        result[above] = homogeneous_radius_to_galactic_kpc(uniform)
    return float(result[0]) if mass.ndim == 0 else result.reshape(mass.shape)


def inspiral_bound_curve(detector_dir=HERE, chirp_range=(1e-14, 1.)):
    """Return chirp mass, event radius in kpc and maximal monochromatic abundance."""
    from PBHAbundanceBounds import max_pbh_fraction

    detector_dir = Path(detector_dir).resolve()
    if not (0 < chirp_range[0] < chirp_range[1]):
        raise ValueError("Expected a positive increasing chirp-mass range")
    ref_mass, _ = _load_reference(detector_dir, "1")
    interior = ref_mass[(ref_mass > chirp_range[0]) & (ref_mass < chirp_range[1])]
    mc = np.unique(np.r_[chirp_range[0], interior, chirp_range[1]])
    component = 2**.2 * mc
    fraction = np.asarray(max_pbh_fraction(component),float)
    return mc, inspiral_event_radius_kpc(mc, fraction, detector_dir), fraction


def write_reference_csv(output, detector_dir=HERE):
    """Export a numerical audit of the mass mapping and the plotted inspiral curves."""
    import csv
    from PBHAbundanceBounds import max_pbh_fraction

    detector_dir = Path(detector_dir).resolve()
    mass, radius, fraction = inspiral_bound_curve(detector_dir)
    component = 2**.2 * mass
    _, sources = max_pbh_fraction(component, return_source=True)
    weight = np.array([_weight(f, detector_dir)/_weight(1., detector_dir) for f in fraction])
    ref1 = inspiral_event_radius_kpc(mass, 1., detector_dir)
    ref1em4 = inspiral_event_radius_kpc(mass, 1e-4, detector_dir)
    fixed_mass, fixed_radius = _load_reference(detector_dir, '1em3')
    fixed = np.exp(np.interp(np.log(mass), np.log(fixed_mass), np.log(fixed_radius)))
    with Path(output).open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['chirp_mass_solar','component_mass_solar','f_pbh_max','binding_bound',
                         'cosmic_rate_relative_to_f1','equivalent_f1_chirp_mass_solar',
                         'radius_fmax_kpc','radius_f1_kpc','supplied_radius_1em3_kpc','radius_f1em4_kpc'])
        writer.writerows(zip(mass,component,fraction,sources,weight,mass/weight**(1./RATE_MASS_POWER),radius,ref1,fixed,ref1em4,strict=True))


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--detector-dir', type=Path, default=HERE)
    args = parser.parse_args()
    write_reference_csv(args.output, args.detector_dir)
