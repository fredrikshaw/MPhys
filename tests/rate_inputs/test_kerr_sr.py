import tempfile
from pathlib import Path
import unittest
import numpy as np

from pbh_sr.rates.kerr_sr import KerrScalarRates, gamma_tilde_sr
from pbh_sr.paths import RATES_DATA
from pbh_sr.evolution import superradiance_simulation as sim


class KerrGrowth(unittest.TestCase):
    def test_full_table(self):
        with np.load(RATES_DATA/"superradiance/kerr/eigenvalues.npz") as z:
            self.assertEqual(z["GM_omega_real"].shape,(121,100,32))
            self.assertTrue(np.max(z["refinement_error"]) < 1e-4)
            rates=KerrScalarRates([(n,l,l) for n,l in z["levels"]])
            for i,j in [(1,0),(1,69),(10,69),(38,95),(61,69),(88,69),(120,99)]:
                x=z["alpha"][i]
                sr,en=rates.evaluate(x,z["spin"][j])
                np.testing.assert_allclose(sr,2*z["GM_omega_imag"][i,j]/x,rtol=1e-8,atol=0.)
                np.testing.assert_allclose(en,z["GM_omega_real"][i,j]/x,rtol=1e-12)
            x=.007
            for j in [0,4,69,99]:
                sr,en=rates.evaluate(x,j/100)
                np.testing.assert_allclose(sr,2*z["GM_omega_imag"][0,j]/x,rtol=.10,atol=0.)

    def test_signed_and_threshold(self):
        self.assertLess(gamma_tilde_sr(.38,.69,2,1,1),0)
        self.assertGreater(gamma_tilde_sr(.38,.69,3,2,2),0)
        sr=KerrScalarRates([(2,1,1)])
        h=.16*sr.threshold(.16)[0]
        a=4*h/(1+4*h*h)
        self.assertLess(gamma_tilde_sr(.16,a-1e-7),0.)
        self.assertGreater(gamma_tilde_sr(.16,a+1e-7),0.)
        with self.assertRaises(ValueError):
            sr.evaluate(.005,.69)

    def test_free_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            result=sim.run_dimensionless(alpha_0=.38,a_star_0=.69,max_n=3,M_BH_solar=1.,
                                         tau_end=100.,sr_model="kerr")
            self.assertTrue(result.g_sr_all[0,0]<0)
            filename=sim.save_dimensionless(result,Path(tmp)/"check.npz")
            self.assertEqual(sim.load_dimensionless(filename).sr_model,"kerr")
