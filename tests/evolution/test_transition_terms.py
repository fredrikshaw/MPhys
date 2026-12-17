"""Population, energy and angular-momentum checks for GW emission by transitions."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from pbh_sr.evolution import self_interacting_superradiance as sim
from pbh_sr.evolution.transition_terms import TransitionNetwork
from pbh_sr.rates import spectrum


class TransitionTests(TestCase):
    def test_basis(self):
        levels = sim._si_level_list(8, True)
        for model, count in (("multipole", 127), ("quadrupole", 126), ("legacy", 56)):
            pairs = TransitionNetwork(levels, model).pairs
            self.assertEqual(len(pairs), count)
            self.assertEqual(len({(i, j) for i, j, *_ in pairs}), count)
            self.assertTrue(all(8 >= ni > nj for _, _, ni, _, nj, _ in pairs))
        with self.assertRaises(ValueError):
            TransitionNetwork([(3, 2, 1)], "multipole")

    def test_population_and_flux_signs(self):
        # The upper state can have either a larger or a smaller m.
        for ni, li, nj, lj in ((5, 4, 3, 2), (5, 1, 4, 3), (3, 2, 2, 1)):
            levels = [(nj, lj, lj), (ni, li, li)]
            network = TransitionNetwork(levels, "multipole")
            eps = np.array([.024, .032])
            coeff = network.rates(.43, .95)
            flux = coeff[0] * np.prod(eps)
            self.assertGreater(flux, 0.)
            drift = np.zeros_like(eps)
            network.add_log_drift(drift, eps, coeff)
            deps = eps * drift
            assert_allclose(deps, [flux, -flux], rtol=2e-15)
            assert_allclose(np.array([lj, li]) @ deps, -(li-lj)*flux, rtol=2e-15)
            reduced_energy = spectrum.energy(np.array([nj, ni]), np.array([lj, li]), .43*.95)
            assert_allclose(reduced_energy @ deps, -np.diff(reduced_energy)[0]*flux, rtol=1e-12)

    def test_coupled_jacobian(self):
        levels = sim._si_level_list(5, False)
        network = TransitionNetwork(levels, "multipole")
        rates = network.rates(.3, .97)
        logs = np.linspace(-9, -5, len(levels))
        jac = np.zeros((len(logs), len(logs)))
        network.add_log_jacobian(jac, np.exp(logs), rates)

        def drift(y):
            result = np.zeros_like(y)
            network.add_log_drift(result, np.exp(y), rates)
            return result

        steps = np.eye(len(logs)) * 1e-5
        numerical = np.column_stack([(drift(logs+d)-drift(logs-d))/2e-5 for d in steps])
        assert_allclose(jac, numerical, rtol=1e-7, atol=np.max(abs(jac))*1e-10)

    def test_transition_has_no_direct_horizon_term(self):
        # Probe the actual solver RHS before integration. The two models differ
        # only by 322 -> 211 in the strict n <= 3 basis.
        class Inspected(Exception):
            pass

        parts = {}
        for model in ("multipole", "quadrupole"):
            def probe(rhs, interval, state, **kwargs):
                y = np.array([np.log(.05), np.log(.02), np.log(.03), .98, .69])
                parts[model] = rhs(0., y), kwargs["jac"](0., y)
                raise Inspected

            with patch.object(sim, "solve_ivp", probe), self.assertRaises(Inspected):
                sim.run_dimensionless(alpha_0=.3, a_star_0=.69, max_n=3,
                                      include_truncation_levels=False,
                                      fa_GeV=np.inf, epsilon_seed=1.e-60,
                                      tau_end=100., transition_model=model)

        rhs, jac = (a - b for a, b in zip(parts["multipole"], parts["quadrupole"]))
        rate = sim.dimensionless_transition_rate(3, 2, 2, 1, .3, .98)
        expected = np.array([rate*.03, 0., -rate*.05, 0., 0.])
        assert_allclose(rhs, expected, rtol=5e-6)
        step = 1e-6
        slope = (sim.dimensionless_transition_rate(3, 2, 2, 1, .3, .98+step) -
                 sim.dimensionless_transition_rate(3, 2, 2, 1, .3, .98-step))/(2*step)
        assert_allclose(jac[:, 3], slope*expected/rate, rtol=5e-6)
        assert_allclose(jac[3:], 0.)

    def test_new_and_historical_archives(self):
        for model in ("multipole", "legacy"):
            result = sim.run_dimensionless(alpha_0=.1, a_star_0=.69, max_n=2,
                                           M_BH_solar=1.e-6, tau_end=1.e4, fa_GeV=np.inf,
                                           transition_model=model, samples_per_decade=0)
            with TemporaryDirectory() as root:
                path = Path(sim.save_dimensionless(result, output_dir=root))
                if model == "legacy":
                    with np.load(path) as data:
                        old = {k: data[k] for k in data.files if k != "transition_model"}
                    np.savez(path, **old)
                restored = sim.load_dimensionless(path)
            self.assertEqual(restored.transition_model, model)
            energy, angular = restored.transition_fluxes()
            if model == "legacy":
                self.assertEqual(restored.tr_pairs_idx, [])
                assert_allclose(energy, 0.)
                assert_allclose(angular, 0.)
            else:
                self.assertEqual(restored.tr_pairs_idx, [(1, 0, 3, 2, 2, 1)])
                self.assertTrue(np.all(angular > 0))
                omega = spectrum.gap(3, 2, 2, 1, restored.alpha)
                assert_allclose(energy, restored.alpha_0*omega*angular)
                assert_allclose(restored.h_dimless_tr[0]**2, 8*angular/omega)
