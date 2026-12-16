"""Regression checks for the Galactic contribution to the PBH one-event radius."""
import unittest

import numpy as np
from scipy.integrate import quad

from pbh_sr.pbh.GalacticMergerRate import (
    LOCAL_OVERDENSITY, R_JOIN_KPC, R_SCALE_KPC, R_SUN_KPC,
    effective_volume_kpc3, homogeneous_radius_to_galactic_kpc, rate_density_to_distance_kpc,
)


class GalacticMergerRateTest(unittest.TestCase):
    def test_local_and_cosmological_limits(self):
        distances = np.array([.01, 1., 100.])
        np.testing.assert_allclose(homogeneous_radius_to_galactic_kpc(distances),
                                   distances / np.cbrt(LOCAL_OVERDENSITY))
        self.assertAlmostEqual(homogeneous_radius_to_galactic_kpc(1e6)/1e6, 1., places=7)
        self.assertTrue(np.isnan(rate_density_to_distance_kpc([0., -1., np.nan])).all())

    def test_inverse_against_independent_shell_integral(self):
        x_sun = R_SUN_KPC / R_SCALE_KPC

        def density_ratio(r):
            x = max(r, R_SUN_KPC) / R_SCALE_KPC
            return max(1., LOCAL_OVERDENSITY*x_sun*(1+x_sun)**2 / (x*(1+x)**2))

        for radius in (.1, R_SUN_KPC, 40., 400., R_JOIN_KPC, 6000.):
            cuts = [r for r in (R_SUN_KPC, R_JOIN_KPC) if r < radius]
            v = quad(lambda r: 4*np.pi*r*r*density_ratio(r), 0., radius,
                     points=cuts, epsabs=0., epsrel=1e-10)[0]
            self.assertAlmostEqual(effective_volume_kpc3(radius)/v, 1., places=10)
            for exposure in (.3, 1., 6.):
                self.assertAlmostEqual(rate_density_to_distance_kpc(1/(exposure*v), exposure)/radius,
                                       1., places=10)


if __name__ == '__main__':
    unittest.main()
