"""Reproduce the DetectorReach.py one-merger-per-year comparison curves.

Both norms use matched post-merger spin >= 0.6, cosmic time t/t0=1, and a
lognormal component distribution of log-width 0.5 centered at M_post/2.
The published normalization uses psi(m) per d ln m in Hütsi et al. Eq. 2.1
(https://arxiv.org/pdf/2012.02786). The project helper supplies a probability
density per dm. The legacy and paper-normalized radii both include the Galactic density
boost. The explicitly uniform columns preserve their homogeneous counterparts.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def read_merger_reference(path):
    """Load either version of the reference table and apply the current halo model once."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from GalacticMergerRate import homogeneous_radius_to_galactic_kpc, rate_density_to_distance_kpc

    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if "rate_kpc3_yr" in row:
            # The fine mass grid stores the actual, mass-function-normalised cosmic rate.
            rate = float(row["rate_kpc3_yr"])
            if not np.isfinite(rate) or rate <= 0:
                raise ValueError(f"Invalid positive merger rate in {path}: {rate}")
            row["uniform_radius_kpc"] = np.cbrt(3.0 / (4.0 * np.pi * rate))
            row["paper_normalized_radius_kpc"] = rate_density_to_distance_kpc(rate)
            continue
        for key in ("legacy_radius_kpc", "paper_normalized_radius_kpc"):
            uniform_key = "uniform_" + key
            uniform = float(row.get(uniform_key, row[key]))
            row[uniform_key] = uniform
            row[key] = homogeneous_radius_to_galactic_kpc(uniform)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector_dir", type=Path, help="Directory containing DetectorReach.py")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.detector_dir.resolve()))
    from DetectorReach import compute_merger_reach_curve
    from GalacticMergerRate import rate_density_to_distance_kpc
    from MergerRate import nu_threshold_from_spin_threshold, rate_grid

    grid_points = 90
    sigma = 0.5
    spin_cut = nu_threshold_from_spin_threshold(a_star_threshold=0.6, model="matched")
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["post_merger_mass_solar", "f_pbh", "legacy_radius_kpc", "paper_normalized_radius_kpc",
                         "uniform_legacy_radius_kpc", "uniform_paper_normalized_radius_kpc"])
        for fraction in (1.0, 0.1, 0.001):
            masses, legacy, _ = compute_merger_reach_curve(
                post_merger_mass_range=(1e-11, 1e2), num_points=60,
                a_star_threshold=0.6, spin_model="matched", mass_sigma=sigma,
                fpbh=fraction, t_over_t0=1.0, rate_grid_points=grid_points,
            )
            for mass, legacy_radius in zip(masses, legacy, strict=True):
                central_mass = 0.5 * mass
                minimum = central_mass * np.exp(-5 * sigma)
                maximum = central_mass * np.exp(5 * sigma)
                component = np.geomspace(minimum, maximum, grid_points)
                m1, m2, differential = rate_grid(
                    component, component, m_c=central_mass, sigma=sigma,
                    fpbh=fraction, t_over_t0=1.0, nu_threshold=spin_cut,
                )
                def density(differential_rate):
                    per_m2 = np.trapezoid(differential_rate, x=component, axis=1)
                    rate_kpc3_yr = 1e-18 * np.trapezoid(per_m2, x=component)
                    return rate_kpc3_yr

                legacy_rate = density(differential)
                if not np.isclose(rate_density_to_distance_kpc(legacy_rate), legacy_radius, rtol=5e-12, atol=0):
                    raise RuntimeError(f"Merger reference failed its radius cross-check at M={mass}")
                # psi per d ln m is m times the density per dm, for each component.
                published_rate = density(differential * m1 * m2)
                uniform_radii = np.cbrt(3.0/(4.0*np.pi*np.array([legacy_rate, published_rate])))
                writer.writerow([mass, fraction, legacy_radius,
                                 rate_density_to_distance_kpc(published_rate), *uniform_radii])


if __name__ == "__main__":
    main()
