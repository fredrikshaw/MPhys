"""Grid, level and retry selection checks for the reduced detector scans."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.reach.retry_reduced import select
from scripts.sweeps.reach_grid import CONFIG, cartesian_grid, grid, project_levels
from pbh_sr.paths import RATES_DATA


class ReducedReach(unittest.TestCase):
    def test_cartesian(self):
        jobs = list(grid(json.loads((CONFIG / "interacting.json").read_text())))
        all_jobs = cartesian_grid(jobs)
        self.assertEqual(len(jobs), 3217)
        self.assertEqual(all_jobs[:len(jobs)], jobs)
        self.assertEqual(all_jobs[len(jobs):], cartesian_grid(jobs, extra_only=True))
        expected = {(a, f, k) for a in range(1, 121) for f in range(13, 17) for k in range(-112, 1)}
        self.assertEqual({r[1:4] for r in all_jobs}, expected)
        self.assertEqual(len(all_jobs), 54240)

    def test_projection(self):
        levels = [(n, l, l) for l in range(1, 8) for n in range(l+1, 9)]
        levels += [(9,8,8), (11,10,10), (13,12,12), (15,14,14)]
        for case, size in (("free", 20), ("interacting", 29)):
            keep, omit = project_levels(levels, case, True)
            self.assertEqual(len(keep), size)
            self.assertIn((6,1,1), omit)
            self.assertNotIn((5,2,2), omit)
            self.assertEqual((7,3,3) in omit, case == "free")
            self.assertEqual(28 in keep, case == "interacting")
            self.assertEqual(project_levels(levels, case, False), (set(range(32)), set()))
        path = RATES_DATA / "self_interactions" / "channels_nmax_8.json"
        channels = json.loads(path.read_text())["channels"]
        _, omit = project_levels(levels, "interacting", True)
        removed = {"".join(map(str,s)) for s in omit}
        self.assertEqual(sum(not removed.intersection(c["states"]) for c in channels), 2180)

    def test_replace_whole_run_by_endpoint_only(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for tag, time, h in (("original",1,100), ("retry",2,1)):
                scan=root/tag
                scan.mkdir()
                (scan/"scan.json").write_text('{"cells":1,"executable_sha256":{"fixture":"test"}}')
                (scan/"s.log").write_text(f"16 38 0 wall_time_limit {time} 12 0\n")
                (scan/"s.jobs").write_text("38 16 0 1 15\n")
                (scan/"s.csv").write_text(f"fa,ia,k,h\n16,38,0,{h}\n")
            (root/"original/tighter.csv").write_text("fa,ia,k,h\n13,5,0,20\n")
            select(root/"original",root/"retry",root/"out")
            self.assertEqual((root/"out/selected.csv").read_text(),"fa,ia,k,h\n16,38,0,1\n")
