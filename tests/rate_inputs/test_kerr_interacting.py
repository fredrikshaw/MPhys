"""Validation of model selection, signed Kerr rates and rerun provenance."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pbh_sr.evolution import self_interacting_superradiance as si
from pbh_sr.rates.kerr_sr import KerrScalarRates
from scripts.reach.retry_reduced import sr_environment, select
from scripts.sweeps.reach_grid import winners


class InteractingGrowth(unittest.TestCase):
    def test_signed_rates_and_archive(self):
        cfg=dict(a_star_0=.69,alpha_0=.38,max_n=3,M_BH_solar=1.,
                 fa_GeV=1e16,tau_end=50.,samples_per_decade=0)
        result=si.run_dimensionless(sr_model="kerr",**cfg)
        self.assertTrue(np.isfinite(result.eps_all).all())
        self.assertGreater(len(result.si_channel_labels),0)
        rates,_=KerrScalarRates(result.LEVELS).evaluate(.38,.69)
        np.testing.assert_allclose(result.g_sr_all[:,0],rates,rtol=1e-10,atol=0.)
        self.assertLess(rates[0],0)
        self.assertGreater(rates[result.LEVELS.index((3,2,2))],0)
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"states.npz"
            si.save_dimensionless(result,path)
            recovered=si.load_dimensionless(path)
            self.assertEqual(recovered.sr_model,"kerr")
            np.testing.assert_array_equal(recovered.g_sr_all,result.g_sr_all)
        off=si.run_dimensionless(sr_model="kerr",include_absorption=False,**cfg)
        np.testing.assert_allclose(off.g_sr_all[:,0],np.maximum(0.,rates),rtol=1e-10,atol=0.)
        old=si.run_dimensionless(**cfg)
        number=si.run_dimensionless(sr_model="analytic-number",**cfg)
        np.testing.assert_allclose(number.g_sr_all[:,0],2*old.g_sr_all[:,0],rtol=1e-12,atol=0.)

    def test_outside_table(self):
        for params in (dict(alpha_0=1.21),dict(a_star_0=.995),dict(alpha_0=.009)):
            with self.assertRaisesRegex(ValueError,"Kerr"):
                si.run_dimensionless(tau_end=10.,M_BH_solar=1.,sr_model="kerr",**params)

    def test_interacting_winner_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"rows.csv"
            p.write_text("mass_solar,fa_GeV,alpha,max_kpc\n1e-6,1e14,0.57,1.2\n1.,1e16,0.36,10.\n")
            self.assertEqual(winners(p),[("interacting",36,16,0,20.),("interacting",57,14,-48,20.)])
            p.write_text("mass_solar,fa_GeV,alpha,max_kpc\n1.,1e15,0.555,1.2\n")
            with self.assertRaises(ValueError):
                winners(p)

    def test_retry_requires_same_rates(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            grid=root/"grid.bin"
            grid.write_bytes(b"example")
            digest=hashlib.sha256(grid.read_bytes()).hexdigest()
            meta=dict(sr_model="kerr",sr_sha256=digest,cells=0,executable_sha256={})
            self.assertEqual(sr_environment(meta,grid)["PBH_KERR_GRID"],str(grid.resolve()))
            grid.write_bytes(b"different")
            with self.assertRaises(ValueError):
                sr_environment(meta,grid)
            a,b=root/"a",root/"b"
            a.mkdir()
            b.mkdir()
            (a/"scan.json").write_text(json.dumps(meta))
            (b/"scan.json").write_text(json.dumps(dict(meta,sr_model="analytic")))
            with self.assertRaisesRegex(ValueError,"Incompatible"):
                select(a,b,root/"output")
