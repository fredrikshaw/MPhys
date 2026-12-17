"""The updated reach is compared against the same pre-update GW network."""
import unittest

import numpy as np

from scripts.figures.reach.plot_physics_update import (
    NETWORKS, STEMS, band_arrays, baseline, load_grid, pair_grids, summary,
)


class PhysicsUpdate(unittest.TestCase):
    curve = ([1e-14, 1.], [.01, 1e4], "bound")

    def test_reference_grids_and_peak_provenance(self):
        for case in STEMS:
            for model in NETWORKS:
                with self.subTest(case=case, model=model):
                    cells = load_grid(baseline(case, model), case)
                    _, detectors, mass = pair_grids(cells, cells, self.curve)
                    self.assertEqual(len(detectors), 1130)
                    self.assertEqual(len(mass), 113)
                    results = summary(mass)
                    self.assertEqual(results["median_ratio"], 1.)
                    self.assertEqual(results["paired"], 113)
                    self.assertEqual(results["ratio_of_grid_maxima"], 1.)
                    self.assertGreater(results["both_winners_complete"], 0)
                    for row in mass:
                        for field in ("h_peak", "frequency_hz", "peak_yr", "duration_yr",
                                      "coupling", "run_status", "samples_above_half"):
                            self.assertTrue(row["new_"+field])
                            self.assertEqual(row["old_"+field], row["new_"+field])

    def test_changed_winner_and_eligibility_gap(self):
        cells = load_grid(baseline("interacting", "multipole"), "interacting")
        new = cells.copy()
        target = (1., "ligo_o4a")
        new[target] = dict(cells[target], kpc=2*cells[target]["kpc"], h_peak=2*cells[target]["h_peak"],
                           run_status="repeated_bursts", end_yr=50.)
        # An explicit empty row is a valid loss of eligibility.
        other = next(k for k, value in cells.items() if value and k[0] != 1.)
        new[other] = None
        _, detectors, mass = pair_grids(cells, new, self.curve)
        lost = next(r for r in detectors if (r["mass_solar"], r["detector"]) == other)
        self.assertEqual(lost["status"], "lost")
        self.assertIsNone(lost["reach_ratio"])
        self.assertEqual(mass[-1]["reach_ratio"], 2.)
        self.assertEqual(mass[-1]["new_run_status"], "repeated_bursts")
        self.assertEqual(mass[-1]["old_run_status"], "complete")

    def test_partial_scan_marks_unsampled_cells(self):
        cells = load_grid(baseline("free", "all-leading"), "free")
        new = cells.copy()
        del new[1., "ligo_o4a"]
        with self.assertRaisesRegex(ValueError, "Different detector"):
            pair_grids(cells, new, self.curve)
        padded, detectors, mass = pair_grids(cells, new, self.curve, allow_missing=True)
        self.assertEqual(mass[-1]["status"], "missing")
        self.assertIsNone(mass[-1]["new_kpc"])
        self.assertIsNone(mass[-1]["reach_ratio"])
        self.assertIsNotNone(mass[-1]["old_kpc"])
        self.assertEqual(summary(mass)["paired"], 112)
        self.assertEqual(summary(detectors)["missing"], 1)
        self.assertEqual(summary(mass)["ratio_of_grid_maxima"], 1.)
        _, bands = band_arrays(padded)
        self.assertTrue(np.isnan(bands["ligo_o4a"][:, -1]).all())
