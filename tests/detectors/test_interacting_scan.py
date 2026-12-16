"""Matched-grid tests for the interacting reach comparison."""
import csv
import tempfile
from pathlib import Path
import unittest

from scripts.sweeps.reach_grid import neighbour_grid
from scripts.reach.check_interacting_scan import complete, contrast
from pbh_sr.detectors.channel_reach import Signal


class InteractingComparison(unittest.TestCase):
    def test_endpoint_selection(self):
        self.assertTrue(complete("complete", 999999999.9999999))
        self.assertFalse(complete("complete", 1.e10))
        self.assertFalse(complete("repeated_bursts", 1.e9))
        self.assertFalse(complete("wall_time_limit", 1.e9))

    def test_neighbours_are_new_and_do_not_duplicate(self):
        jobs = [("interacting", 20, 16, 0, 5), ("interacting", 19, 15, -1, 5),
                ("interacting", 20, 16, -2, 5)]
        with tempfile.TemporaryDirectory() as tmp:
            table = Path(tmp) / "best_reach_by_mass.csv"
            with table.open("w") as f:
                out = csv.writer(f)
                out.writerow(["alpha", "mass_solar", "fa_GeV", "max_kpc"])
                out.writerow([.20, 1., 1e16, 10])
                out.writerow([.20, 10**(-2/8), 1e16, 11])
            self.assertEqual(neighbour_grid(jobs, [table, table]),
                             [("interacting", 20, 16, -1, 5.)])

    def test_no_ratio_for_missing_peak(self):
        signal = Signal(16, 34, 0, "544->322", 9.e-24, 45, .012, 28, 0, 0, 0, 100,
                        "complete", 1e9)
        revised = {(0, None): (97., "ligo_o4a", signal)}
        result = contrast(0, None, {}, revised)
        self.assertIsNone(result["ratio"])
        self.assertEqual(result["new_kpc"], 97.)
        self.assertEqual(result["new_fa_GeV"], 1e16)
