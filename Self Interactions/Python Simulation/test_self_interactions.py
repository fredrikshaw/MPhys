"""Physics/normalization regression checks; run: python3 -m unittest -v test_self_interactions.py"""
import importlib.util
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import self_interacting_superradiance as si


class ScatteringTests(unittest.TestCase):
    def test_physical_count_seed_scales_with_mass(self):
        for mass in [1e-20,1e-6,1.0,22.2,1e9]:
            eps,mode,reference,count=si.resolve_initial_seed(M_BH_solar=mass)
            self.assertEqual(mode,'axion_count')
            self.assertEqual(reference,mass)
            self.assertEqual(count,1)
            self.assertAlmostEqual(eps*(mass*si.M_SUN_PLANCK)**2,1,places=12)
        a=si.resolve_initial_seed(M_BH_solar=1.0)[0]
        b=si.resolve_initial_seed(M_BH_solar=10.0)[0]
        self.assertAlmostEqual(a/b,100,places=10)
        eps,_,_,count=si.resolve_initial_seed(M_BH_solar=1e-6,initial_axions=10)
        self.assertAlmostEqual(eps*(1e-6*si.M_SUN_PLANCK)**2,10,places=11)

    def test_seed_modes_are_unambiguous(self):
        with self.assertRaises(ValueError):
            si.resolve_initial_seed()
        with self.assertRaises(ValueError):
            si.resolve_initial_seed(M_BH_solar=1,epsilon_seed=1e-60,initial_axions=1)
        eps,mode,mass,count=si.resolve_initial_seed(epsilon_seed=1e-60)
        self.assertEqual((eps,mode,mass,count),(1e-60,'fixed_epsilon',0.0,0.0))

    def test_one_axion_evolution_and_mass_bound_archive(self):
        for mass in [1e-6,22.2]:
            result=si.run_dimensionless(M_BH_solar=mass,a_star_0=.69,alpha_0=.1,
                                       max_n=2,tau_end=1e5,fa_GeV=1e16)
            physical=si.to_physical(result,mass)
            assert_allclose(physical.N_all[:,0],np.ones(result.N_LEVELS),rtol=1e-12)
            self.assertEqual(result.seed_mode,'axion_count')
            with self.assertRaises(ValueError):
                si.to_physical(result,mass*2)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'one_axion.npz'
                si.save_dimensionless(result,path)
                loaded=si.load_dimensionless(path)
                self.assertEqual(loaded.seed_mass_solar,mass)
                self.assertEqual(loaded.initial_axions_per_level,1)
                assert_allclose(si.to_physical(loaded,mass).N_all[:,0],1,rtol=1e-12)
                with self.assertRaises(ValueError):
                    si.rescale_to_mass(path,mass*2)

    def test_run_simulation_uses_mass_dependent_seed(self):
        physical=si.run_simulation(M_BH_solar=1e-6,a_star_0=.69,alpha_0=.1,
                                  max_n=2,tau_end=1e5,fa_GeV=1e16)
        assert_allclose(physical.N_all[:,0],1,rtol=1e-12)

    def test_all_local_manifests_load(self):
        for n in range(2,9):
            rates=si.SelfInteractionRates(si._si_level_list(n,True),n,1e16)
            self.assertGreater(rates.n_channels,0)
        self.assertEqual(rates.n_channels,2934)

    def test_two_level_population_equations(self):
        rates=si.SelfInteractionRates(si._si_level_list(2,True),2,1e16)
        eps=np.array([1e-3,2e-4])
        kd,kr=rates.coefficients(.1,1,.69)
        d=kd*eps[0]**2*eps[1]; r=kr*eps[1]**2*eps[0]
        drift,flux,_,_=rates.terms(np.log(eps),1,.69,.1)
        assert_allclose(drift*eps,[-2*d+r,d-2*r],rtol=2e-14)
        self.assertAlmostEqual(flux[1],0)
        assert_allclose(flux[3],3*r,rtol=2e-14)

    def test_fa_and_initial_mass_normalization(self):
        a=si.SelfInteractionRates(si._si_level_list(2,True),2,1e16)
        b=si.SelfInteractionRates(si._si_level_list(2,True),2,2e16)
        assert_allclose(a.coefficients(.1,1,.69),16*b.coefficients(.1,1,.69),rtol=1e-14)
        assert_allclose(a.coefficients(.1,.8,.69),a.coefficients(.1,1,.69)/.8**4,rtol=1e-14)

    def test_energy_and_angular_momentum_per_scattering(self):
        levels=si._si_level_list(4,True)
        rates=si.SelfInteractionRates(levels,4,1e17)
        logs=np.linspace(-14,-8,len(levels))
        drift,flux,_,_=rates.terms(logs,.97,.85,.2)
        deps=drift*np.exp(logs)
        m=np.array([s[2] for s in levels])
        w=1-(.2*.97)**2/(2*np.array([s[0] for s in levels])**2)
        scale=max(np.sum(abs(m*deps)),abs(flux[1])+abs(flux[3]),1e-100)
        self.assertLess(abs(m@deps+flux[1]+flux[3])/scale,1e-13)
        scale=max(np.sum(abs(w*deps)),(abs(flux[0])+abs(flux[2]))/.2,1e-100)
        self.assertLess(abs(w@deps+(flux[0]+flux[2])/.2)/scale,1e-13)

    def test_population_and_horizon_jacobian(self):
        levels=si._si_level_list(4,True)
        rates=si.SelfInteractionRates(levels,4,1e16)
        logs=np.linspace(-13,-9,len(levels))
        _,_,jac,bh=rates.terms(logs,.97,.85,.2,True)
        numerical=np.zeros_like(jac); numerical_bh=np.zeros_like(bh)
        for k in range(len(logs)):
            left=logs.copy();right=logs.copy()
            left[k]-=1e-5;right[k]+=1e-5
            dl,fl,_,_=rates.terms(left,.97,.85,.2)
            dr,fr,_,_=rates.terms(right,.97,.85,.2)
            numerical[:,k]=(dr-dl)/2e-5
            numerical_bh[:,k]=(fr[:2]-fl[:2])/2e-5
        assert_allclose(jac,numerical,rtol=3e-7,atol=np.max(abs(jac))*1e-9)
        assert_allclose(bh,numerical_bh,rtol=3e-7,atol=np.max(abs(bh))*1e-9)

    def test_strict_coverage_and_signed_absorption(self):
        rates=si.SelfInteractionRates(si._si_level_list(2,True),2,1e16,bounds='strict')
        with self.assertRaises(ValueError):
            rates.check_coverage(.001)
        self.assertLess(si.gamma_tilde_sr(.1,.1,allow_absorption=True),0)
        self.assertEqual(si.gamma_tilde_sr(.1,.1,allow_absorption=False),0)

    def test_log_samples_reproduce_exact_early_growth(self):
        from scipy.integrate import solve_ivp
        seed=1e-60
        solution=solve_ivp(lambda t,y: [0.01,0.0,0.0], (0.0,1e4),
                           [np.log(seed),1.0,.69], method='BDF',
                           rtol=1e-9,atol=1e-12,dense_output=True)
        times,states=si.sample_continuous_solution(solution,1,1e-3,
                        samples_per_decade=100,max_log10_change=.1,epsilon_seed=seed)
        assert_allclose(states[0],np.log(seed)+.01*times,rtol=0,atol=1e-10)
        for exponent in range(-3,3):
            self.assertGreaterEqual(np.sum((times>=10.**exponent)&(times<10.**(exponent+1))),99)
        self.assertLessEqual(np.max(abs(np.diff(states[0])))/np.log(10),.100001)
        self.assertTrue(np.all(np.isin(solution.t,times)))

    def test_dense_refinement_resolves_spin_without_cloud_growth(self):
        from scipy.integrate import solve_ivp
        solution=solve_ivp(lambda t,y: [0.0,0.0,-.001*t], (0.0,10.0),
                           [np.log(1e-60),1.0,.69], method='Radau',
                           rtol=1e-9,atol=1e-12,dense_output=True)
        times,states=si.sample_continuous_solution(solution,1,.01,
                        samples_per_decade=10,max_spin_change=1e-3)
        assert_allclose(states[2],.69-.0005*times**2,rtol=0,atol=1e-12)
        self.assertLessEqual(np.max(abs(np.diff(states[2]))),.001001)

    def test_free_limit_matches_original_evolution(self):
        path=si._MPHYS_ROOT/'Sem 2/8. Numerical Simulations/superradiance_simulation.py'
        spec=importlib.util.spec_from_file_location('original_superradiance_for_test',path)
        original=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=original
        spec.loader.exec_module(original)
        kwargs=dict(a_star_0=.69,alpha_0=.1,max_n=3,epsilon_seed=1e-60,tau_end=1e13)
        old=original.run_dimensionless(**kwargs)
        new=si.run_dimensionless(**kwargs,fa_GeV=np.inf,include_absorption=False,include_truncation_levels=False)
        assert_allclose(new.eps_all[:,-1],old.eps_all[:,-1],rtol=5e-6,atol=1e-60)
        assert_allclose([new.Mtil[-1],new.astar[-1]],[old.Mtil[-1],old.astar[-1]],rtol=1e-7)

    def test_interacting_run_roundtrip_and_rescaling(self):
        result=si.run_dimensionless(a_star_0=.69,alpha_0=.1,max_n=2,
                                   epsilon_seed=1e-60,tau_end=1e13,fa_GeV=1e16)
        self.assertEqual(result.termination_reason,'completed')
        self.assertEqual(result.tau[-1],1e13)
        self.assertTrue(np.all(np.isfinite(result.ln_eps_all)))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'test.npz'
            si.save_dimensionless(result,path)
            loaded=si.load_dimensionless(path)
        assert_allclose(result.eps_all,loaded.eps_all)
        self.assertEqual(loaded.fa_GeV,1e16)
        a=si.to_physical(loaded,10)
        b=si.to_physical(loaded,20)
        assert_allclose(b.t_yr,2*a.t_yr)
        assert_allclose(b.h_all,2*a.h_all)
        assert_allclose(b.f_gw_hz,a.f_gw_hz/2)


if __name__=='__main__':
    unittest.main()
