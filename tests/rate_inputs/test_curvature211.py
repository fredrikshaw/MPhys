"""Physical units, event counting and state selection for the 211 flux."""
import math
import unittest

import numpy as np
from numpy.testing import assert_allclose

from pbh_sr.evolution import self_interacting_superradiance, superradiance_simulation
from pbh_sr.rates import ParamCalculator as pc


class TestCurvedAnnihilation(unittest.TestCase):
    def test_schwarzschild_power_and_particle_counting(self):
        # Brito, Cardoso & Pani (2015), Eq. (13), with M_cloud = mu N.
        G, M, N = .007, 13., 97.
        alpha = np.array([.013, .1, .19])
        mu = alpha/(G*M)
        expected = (484 + 9*math.pi**2)/(23040*G) * (mu*N/M)**2 * alpha**14
        assert_allclose(pc.power_211_per_n2(alpha, G, G*M)*N**2, expected, rtol=2.e-14)
        omega_gw = 2*mu*(1 - alpha**2/8 - 17*alpha**4/128)
        loss = pc.calc_annihilation_rate("2p", alpha, omega_gw, G, G*M)
        assert_allclose(omega_gw * loss * N**2 / 2, expected, rtol=2.e-14)

    def test_dimensionless_rate_tracks_instantaneous_mass(self):
        for a0 in (.01, .19, .5):
            for q in (.76, .91, 1.):
                a = a0*q
                energy = 1 - a*a/8 - 17*a**4/128
                expected = (484 + 9*math.pi**2)/23040 * a0**14 * q**12 / energy
                for sim in (superradiance_simulation, self_interacting_superradiance):
                    actual = sim.dimensionless_annihilation_rate(2, 1, a0, q)
                    assert_allclose(actual, expected, rtol=2.e-14)

    def test_only_2p_changes_and_flat_reference_is_retained(self):
        for level in ("2p", "3p", "3d", "4d"):
            args = (level, .1, .199)
            flat = pc.calc_total_power_ann(level, .1)/(2*.199)
            self.assertEqual(pc.calc_annihilation_rate(*args, curvature_211=False), flat)
            current = pc.calc_annihilation_rate(*args)
            if level == "2p":
                self.assertGreater(current, flat)
            else:
                self.assertEqual(current, flat)
