"""Analytic, table and detector eligibility checks for downward transitions."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from rates.gw.generate_multipoles import coefficient, moment, rows
from pbh_sr.rates import multipoles as mp
from pbh_sr.detectors.channel_reach import read_signals


class TestMultipoles(unittest.TestCase):
    def test_radial_normalization_and_parity(self):
        for n in range(2, 9):
            for l in range(1, n):
                a = (n, l)
                self.assertAlmostEqual(moment(a, a, 2), 1., places=13)
        self.assertEqual(coefficient((3, 2), (2, 1), 2), 0.)
        self.assertEqual(coefficient((5, 4), (2, 1), 2), 0.)
        self.assertGreater(coefficient((5, 4), (2, 1), 3), 0.)
        self.assertGreater(coefficient((5, 1), (4, 3), 2), 0.)

    def test_reference_power(self):
        a, b = (3, 2), (2, 1)
        c = coefficient(a, b, 2, current=True) + coefficient(a, b, 3)
        self.assertAlmostEqual(c/3.637e-7, 1., places=4)
        self.assertAlmostEqual(coefficient((5, 4), (3, 2), 2) / 1.93119049072266e-6,
                               1., places=11)

    def test_table_matches_higher_order_quadrature(self):
        with mp.TABLE.open() as f:
            saved = list(csv.DictReader(f))
        self.assertEqual(len(saved), 267)
        for row, check in zip(saved, rows(order=96), strict=True):
            for key, value in check.items():
                np.testing.assert_allclose(float(row[key]), float(value), atol=0, rtol=1e-11)
        for model, expected in zip(mp.MODELS, (127,128,126,267,56,56), strict=True):
            self.assertEqual(len(mp._coefficients(model)), expected)

    def test_physical_units_and_mass_evolution(self):
        alpha0, q, G, M0 = 0.28, 0.93, 0.2, 4.
        mu = alpha0/(G*M0)
        for key, p in [((3, 2, 2, 1), 10), ((6, 4, 5, 4), 8)]:
            physical = mp.physical_rate(*key, alpha0*q, G*M0*q, G)
            T = mp.dimensionless_rate(*key, alpha0, q)
            self.assertAlmostEqual(physical*G*M0**2/(mu*T), 1., places=13)
            # Pure power-law scaling is exact for the leading (Bohr) model.
            T = mp.leading_rate(*key, alpha0, q)
            self.assertAlmostEqual(T/mp.leading_rate(*key, alpha0, 1.), q**(p-2))
            self.assertAlmostEqual(T/mp.leading_rate(*key, alpha0/2, q), 2.**p)

    def test_partial_observations(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"signals.csv"
            path.write_text(
                "fa,ia,k,channel,h,f,width,peak,lc,rc,last,count,status,end\n"
                "inf,10,0,211,1e-24,27,1,1,0,0,0,10,complete,1e9\n"
                "inf,11,0,322,1e-22,27,1,1,0,0,0,10,repeated_bursts,100\n"
                "inf,12,0,433,1e-22,27,1,1,0,0,0,10,wall_time_limit,100\n"
                "inf,13,0,544,1e-22,27,.3,1,0,1,0,10,repeated_bursts,100\n"
                "inf,14,0,655,1e-22,27,1,1,0,1,1,10,repeated_bursts,100\n")
            self.assertEqual([s.channel for s in read_signals([path], free=True)[0]], ["211"])
            allowed = read_signals([path], free=True, include_burst_peaks=True)
            self.assertEqual([s.channel for s in allowed[0]], ["211", "322"])
