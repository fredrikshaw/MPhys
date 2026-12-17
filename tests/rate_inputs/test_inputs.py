"""Integrity checks on the tables read by both simulation pipelines."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from pbh_sr.paths import RATES_DATA

ROOT = Path(__file__).resolve().parents[2]


class TestInputs(unittest.TestCase):
    def test_rate_manifests(self):
        data = RATES_DATA / "self_interactions"
        source = json.loads((data / "provenance.json").read_text())
        tables = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (data / "rates").glob("*.dat")}
        self.assertEqual(len(tables), source["file_count"])
        self.assertEqual(tables, source["files"])
        for n in range(2, 9):
            info = json.loads((data / f"channels_nmax_{n}.json").read_text())
            self.assertEqual(info["max_n"], n)
            for channel in info["channels"]:
                self.assertEqual(tables[channel["file"]], channel["sha256"])

    def test_gw_formula_export(self):
        script = ROOT / "rates/wolfram/gw/MathematicaToPythonConverter.py"
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "regenerated.py"
            subprocess.run([sys.executable, script, "--output", output], cwd=temp,
                           stdout=subprocess.DEVNULL, check=True)
            self.assertEqual(output.read_text(), (ROOT / "src/pbh_sr/rates/ConvertedFunctions.py").read_text())

    def test_reach_inputs(self):
        for case in ("free", "interacting", "multipoles", "interacting_multipoles", "energy4", "curvature211", "reduced_escape", "kerr_sr", "interacting_kerr"):
            config = json.loads((ROOT / f"configs/reach/{case}.json").read_text())
            for name, checksum in config["sha256"].items():
                with self.subTest(case=case, name=name):
                    self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), checksum)
