"""Final-state Bose factors in the logarithmic population equations."""
import unittest
import numpy as np
from numpy.testing import assert_allclose

from pbh_sr.evolution import self_interacting_superradiance as sim
from pbh_sr.evolution import superradiance_simulation as reference
from pbh_sr.evolution.transition_terms import TransitionNetwork


class TestBoseFactors(unittest.TestCase):
    def test_gw_flux_empty_daughter_and_jacobian(self):
        network = TransitionNetwork([(2, 1, 1), (3, 2, 2)], "multipole", 1.e-12)
        states = np.array([2.e-30, .02])
        rates = np.array([3.e-10])
        flow = np.zeros(2)
        network.add_log_drift(flow, states, rates)
        expected = rates[0] * states[1] * (states[0]+1.e-12)
        assert_allclose(flow*states, [expected, -expected], rtol=1e-14)
        jac = np.zeros((2, 2))
        network.add_log_jacobian(jac, states, rates)
        assert_allclose(jac[0], [-rates[0]*states[1]*1.e-12/states[0], flow[0]], rtol=1e-14)
        assert_allclose(jac[1], [-rates[0]*states[0], 0.], rtol=1e-14)

    def test_forward_channels_and_signed_horizon(self):
        levels = sim._si_level_list(5, True)
        one = 1.e-9
        si = sim.SelfInteractionRates(levels, 5, 1.e16, one_axion_epsilon=one)
        eps = np.linspace(1.e-10, 2.e-9, len(levels))
        i, j, k = si.indices.T
        mask = (~si.is_horizon) | (si.m_out == 0)
        self.assertTrue(np.any(mask) and np.any(~mask))
        event = si.coefficients(.2*.97,.97,.85) * eps[i] * eps[j] * (eps[k]+one*mask)
        logs = np.log(eps)
        drift, flux, jac, bh = si.terms(logs, .97, .85, .2, True)
        assert_allclose(eps*drift, si.S @ event, rtol=3e-12, atol=max(abs(event))*1e-14)
        assert_allclose(flux[1], (si.m_out*si.is_horizon) @ event, rtol=1e-12)
        # Probe both BH and occupation derivatives near a one-particle daughter.
        numerical = []
        for d in np.eye(len(eps))*1.e-5:
            plus = si.terms(logs+d, .97, .85, .2)
            minus = si.terms(logs-d, .97, .85, .2)
            numerical.append((np.r_[plus[0], plus[1][:2]] - np.r_[minus[0], minus[1][:2]]) / 2.e-5)
        numerical = np.array(numerical).T
        for x, y in zip(np.vstack((jac, bh)), numerical):
            assert_allclose(x, y, rtol=1e-6, atol=max(abs(x))*2e-9)

    def test_occupation_unit_is_independent_of_the_seed(self):
        for module in (sim, reference):
            args = dict(a_star_0=.69, alpha_0=.1, epsilon_seed=1.e-60, M_BH_solar=1.e-6,
                        max_n=3, tau_end=10.)
            if module is sim:
                args["fa_GeV"] = np.inf
            result = module.run_dimensionless(**args)
            self.assertAlmostEqual(result.one_axion_epsilon*(1.e-6*sim.M_SUN_PLANCK)**2, 1.)
            self.assertNotEqual(result.epsilon_seed, result.one_axion_epsilon)
            with self.assertRaises(ValueError):
                module.to_physical(result, 1.)
            source = result.epsilon_seed*(result.epsilon_seed+result.one_axion_epsilon)
            assert_allclose(result.h_dimless_tr[:, 0]**2,
                            source*8*result.tr_coeff_matrix[:, 0]/result.omega_tr_over_mu[:, 0])
