"""Order-alpha^4 evolution, including the direction of a crossed transition."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from pbh_sr.evolution import self_interacting_superradiance as sim
from pbh_sr.evolution import superradiance_simulation as reference
from pbh_sr.evolution.transition_terms import (
    TransitionNetwork, transition_fluxes, transition_strain,
)
from pbh_sr.rates import spectrum


class TestEnergyEvolution(unittest.TestCase):
    def test_reversed_line(self):
        levels = [(8, 1, 1), (7, 3, 3)]
        one = 1e-12
        tr = TransitionNetwork(levels, "multipole", one)
        eps = np.array([one/10, 1.e-3])
        rate = tr.rates(1.2, 1.)
        self.assertLess(rate[0], 0.)
        self.assertGreater(tr.rates(1.2, .9)[0], 0.)
        drift = np.zeros(2)
        tr.add_log_drift(drift, eps, rate)
        expected = abs(rate[0])*eps[1]*(eps[0]+one)
        assert_allclose(eps*drift, [expected, -expected])
        jac = np.zeros((2, 2))
        tr.add_log_jacobian(jac, eps, rate)
        assert_allclose(jac[0,0], -abs(rate[0])*eps[1]*one/eps[0])
        # A rate becoming less negative is not equivalent to swapping the daughter.
        dlog = np.zeros(2)
        tr.add_log_drift(dlog, eps, -rate, direction=rate)
        assert_allclose(dlog, -drift)
        frequency = abs(spectrum.gap(8, 1, 7, 3, 1.2))
        h = transition_strain(*eps, rate, frequency, one)
        assert_allclose(h**2, 8*expected/frequency)
        self.assertEqual(transition_strain(*eps, 0., 0., one), 0.)
        state = SimpleNamespace(tau=np.array([0.]), alpha_0=1.2, tr_pairs_idx=tr.pairs,
                                tr_coeff_matrix=rate[:,None], LEVELS=levels, eps_all=eps[:,None],
                                one_axion_epsilon=one, omega_tr_over_mu=np.array([[frequency]]))
        power, angular = transition_fluxes(state)
        assert_allclose(power, 1.2*expected*frequency)
        assert_allclose(angular, 2*expected)

    def test_sr_splits_equal_m_thresholds(self):
        a = .19
        h = a*(spectrum.energy(2, 1, a)+spectrum.energy(3, 1, a))/2
        spin = 4*h/(1+4*h*h)
        self.assertGreater(sim.gamma_tilde_sr(a,spin,2,1,1), 0.)
        self.assertLess(sim.gamma_tilde_sr(a,spin,3,1,1), 0.)
        self.assertEqual(reference.gamma_tilde_sr(a,spin,3,1,1), 0.)
        assert_allclose(reference.gamma_tilde_sr(a,spin,2,1,1),
                        sim.gamma_tilde_sr(a,spin,2,1,1),rtol=1e-12)

    def test_horizon_energy_and_jacobian(self):
        class Checked(Exception):
            pass
        for module in (sim, reference):
            def inspect(fun, interval, initial, **kwargs):
                state = np.array([np.log(.03),np.log(.01),np.log(.02),.98,.64])
                q = state[-2]
                alpha = .15*q
                levels = [(2,1,1),(3,1,1),(3,2,2)]
                E = np.array([spectrum.energy(n,l,alpha) for n,l,m in levels])
                sr = np.array([module.gamma_tilde_sr(alpha,state[-1],*level) for level in levels])
                derivative = fun(0.,state)
                assert_allclose(derivative[-2],-.15*np.dot(sr*E,np.exp(state[:3])))
                jac = kwargs["jac"](0.,state)
                for i in (3,4):
                    step = np.eye(5)[i]*2.e-6
                    approx = (fun(0.,state + step)-fun(0.,state - step))/4.e-6
                    assert_allclose(jac[:,i], approx, rtol=5e-7, atol=max(abs(approx))*2e-12)
                raise Checked
            opts = dict(a_star_0=.69,alpha_0=.15,max_n=3,M_BH_solar=1.e-6,tau_end=100.)
            if module is sim:
                opts.update(include_truncation_levels=False,fa_GeV=np.inf)
            with patch.object(module,"solve_ivp",inspect),self.assertRaises(Checked):
                module.run_dimensionless(**opts)
