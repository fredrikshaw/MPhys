"""Regression checks for published detector bands using only their saved extrema."""
import csv
import math
from collections import defaultdict
import unittest

import numpy as np

from pbh_sr.detectors.channel_reach import Signal, rank
from pbh_sr.paths import DATA_DIR
from pbh_sr.pbh.AbundanceLimitedRemnants import remnant_bound_rows
from pbh_sr.pbh.InspiralRateRadius import inspiral_event_radius_kpc

REFERENCE = DATA_DIR / "reference" / "reach"


def read_rows(path):
    with (REFERENCE / path).open(newline="") as handle:
        return list(csv.DictReader(handle))


class ReachTables(unittest.TestCase):
    def test_saved_extrema_reproduce_channel_and_both_edges(self):
        for case in ("free", "interacting"):
            sample = defaultdict(list)
            for row in read_rows(f"{case}/edge_sources.csv"):
                k = round(8*math.log10(float(row["mass_solar"])))
                fa = math.inf if case == "free" else round(math.log10(float(row["coupling"])))
                peak = Signal(fa, round(100*float(row["alpha"])), k, row["channel"],
                              float(row["h_peak_1kpc"]), float(row["f_peak_hz"]),
                              float(row["duration_yr"]), float(row["t_peak_yr"]),
                              int(row["left_censored"]), int(row["right_censored"]),
                              int(row["peak_at_last"]), int(row["samples_above_half"]),
                              row["run_status"], float(row["end_yr"]))
                self.assertTrue(peak.resolved())
                sample[k].append(peak)
            edges, _, _ = rank(sample, free=case == "free",
                               reference=REFERENCE / "fixed_channel" / "band_edges.csv")
            for result, saved in zip(edges, read_rows(f"{case}/band_edges.csv"), strict=True):
                self.assertEqual(result["channel"], saved["channel"])
                self.assertEqual(result["detector"], saved["detector"])
                for field in ("min_kpc", "max_kpc"):
                    if not saved[field]:
                        self.assertIsNone(result[field])
                    else:
                        np.testing.assert_allclose(result[field], float(saved[field]), rtol=1e-10)

    def test_remnant_and_inspiral_event_radii(self):
        sample = read_rows("pbhbounds_remnant_event_radius.csv")[::140]
        rows = remnant_bound_rows([float(r["remnant_mass_solar"]) for r in sample])
        np.testing.assert_allclose([r["galactic_radius_kpc"] for r in rows],
                                   [float(r["galactic_radius_kpc"]) for r in sample], rtol=1e-8)
        sample = read_rows("inspiral_max_fraction_reference.csv")[::150]
        masses = [float(r["chirp_mass_solar"]) for r in sample]
        fractions = [float(r["f_pbh_max"]) for r in sample]
        np.testing.assert_allclose(inspiral_event_radius_kpc(masses, fractions),
                                   [float(r["radius_fmax_kpc"]) for r in sample], rtol=1e-8)
