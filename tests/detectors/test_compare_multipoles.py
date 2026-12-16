"""Reach comparison uses the best eligible source independently in each scan."""
from pathlib import Path
import tempfile
import unittest

from scripts.figures.reach.compare_multipoles import compare, read_edges, summarise, REFERENCE


def peak(detector, channel, alpha, kpc):
    return dict(detector=detector, channel=channel, alpha=alpha, kpc=kpc)


class CompareMultipoles(unittest.TestCase):
    curve = ([.01, 1.], [1., 100.], "bound")

    def test_switching_detector_and_alpha(self):
        old = {(.1, "dali_ii"): peak("dali_ii", "322", .3, 2.),
               (.1, "mago_broad"): peak("mago_broad", "211", .1, 1.)}
        new = {(.1, "dali_ii"): None,
               (.1, "mago_broad"): peak("mago_broad", "544->322", .4, 3.)}
        per_detector, envelope = compare(old, new, self.curve)
        self.assertEqual(per_detector[0]["status"], "lost")
        self.assertIsNone(per_detector[0]["reach_ratio"])
        self.assertEqual(per_detector[1]["reach_ratio"], 3.)
        self.assertEqual(envelope[0]["reach_ratio"], 1.5)
        self.assertAlmostEqual(envelope[0]["new_to_radius"], .3)
        summary = summarise(envelope)
        for name in ("alpha_changes", "channel_changes", "detector_changes"):
            self.assertEqual(summary[name], 1)

    def test_missing_and_zero_reach_do_not_enter_ratios(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "edges.csv"
            path.write_text("mass_solar,detector,channel,max_alpha,max_kpc\n"
                            ".01,dali_ii,,,\n.1,dali_ii,,,0\n1,dali_ii,322,.3,1\n")
            old = read_edges(path)
            new = dict(old)
            new[.1, "dali_ii"] = peak("dali_ii", "211", .1, 2.)
            new[1., "dali_ii"] = None
            _, envelope = compare(old, new, self.curve)
            s = summarise(envelope)
            self.assertEqual(s["eligibility"], {"neither": 1, "gained": 1, "lost": 1})
            self.assertIsNone(s["median_ratio"])
            self.assertEqual(s["ratio_of_grid_maxima"], 2.)
            del new[.01, "dali_ii"]
            with self.assertRaisesRegex(ValueError, "different"):
                compare(old, new, self.curve)

    def test_reference_against_itself(self):
        cells = read_edges(REFERENCE / "free" / "band_edges.csv")
        _, envelope = compare(cells, cells, ([1e-14, 1.], [1., 1.], "test"))
        self.assertEqual(len(envelope), 113)
        self.assertTrue(all(row["reach_ratio"] == 1 for row in envelope))
        self.assertEqual(summarise(envelope)["channel_changes"], 0)
