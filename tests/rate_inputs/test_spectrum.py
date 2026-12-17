"""Checks on scalar fine structure, phase space and crossings."""
import unittest
import numpy as np
from numpy.testing import assert_allclose
from pbh_sr.rates import spectrum as sp, multipoles as mp


class SpectrumTests(unittest.TestCase):
    def test_scalar_energies(self):
        a = np.array([0., .1, .34, .6])
        assert_allclose(sp.energy(2, 1, a), 1 - a*a/8 - 17*a**4/128)
        assert_allclose(sp.energy(3, 2, a), 1 - a*a/18 - 23*a**4/1080)
        assert_allclose(sp.denergy(2, 1, a), -a/4 - 17*a**3/32)
        self.assertNotEqual(sp.energy(4, 1, .2), sp.energy(4, 3, .2))
        assert_allclose(sp.gap(3, 2, 2, 1, a),
                        sp.energy(3, 2, a)-sp.energy(2, 1, a), atol=1e-15)
        self.assertGreater(sp.gap(3, 2, 2, 1, 1.e-10), 0.)

    def test_mixed_line(self):
        key = (3, 2, 2, 1)
        w = mp.octupole_weight(*key)
        self.assertGreater(w, 0.)
        self.assertLess(w, 1.)
        r = sp.gap(*key, .34)/sp.gap(*key, .34, 2)
        assert_allclose(mp.phase_correction(*key, .34), (1-w)*r**5+w*r**7)
        assert_allclose(mp.phase_correction(5, 4, 3, 2, .34),
                        (sp.gap(5,4,3,2,.34)/sp.gap(5,4,3,2,.34,2))**5)

    def test_direction_and_physical_rate(self):
        # A formal crossing at high alpha in the truncated series. This
        # tests the sign convention, not physical accuracy at alpha > 1.
        for key in ((8, 1, 7, 3), (8, 1, 7, 4)):
            a = np.array([.95, 1.2])
            t = mp.dimensionless_rate(*key, a, 1., "all-leading")
            self.assertGreater(t[0], 0)
            self.assertLess(t[1], 0)
            assert_allclose(mp.physical_rate(*key, a, 1., 1., "all-leading"), a*t)

    def test_native_bundle_correction(self):
        q = np.array([1., .985, .92])
        a = .36
        levels = [(2,1,1), (3,2,2), (5,4,4)]
        pairs = [(1,0), (2,1)]
        coeff = np.ones((5,3))
        coeff[3] = mp.leading_rate(3,2,2,1,a,q)
        coeff[4] = mp.leading_rate(5,4,3,2,a,q)
        result = mp.correct_bundle(coeff, levels, pairs, a, q)
        assert_allclose(result[0], sp.energy(2,1,a*q,2)/sp.energy(2,1,a*q))
        assert_allclose(result[3], mp.dimensionless_rate(3,2,2,1,a,q))
        assert_allclose(result[4], mp.dimensionless_rate(5,4,3,2,a,q))
