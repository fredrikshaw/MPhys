"""The 211 annihilation law must follow a trajectory through reanalysis."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from pbh_sr.evolution import self_interacting_superradiance as interacting
from pbh_sr.evolution import superradiance_simulation as free
from pbh_sr.evolution.native_grid import physics, sweep_tag
from pbh_sr.evolution.qcd_alpha_scan_n8 import qcd_prefix
from pbh_sr.observables.measure_signal_peaks import archive_peaks, regeneration_options
from pbh_sr.rates import ParamCalculator, spectrum
from scripts.simulations.plot_qcd_alpha_scan import peak_strains


class CurvatureArchiveTests(TestCase):
    def test_saved_rates_and_strains_follow_the_evolution_model(self):
        for sim in (free, interacting):
            with self.subTest(module=sim.__name__), TemporaryDirectory() as folder:
                options = dict(M_BH_solar=1.e-6, alpha_0=.1, max_n=2, tau_end=10.)
                if sim is interacting:
                    options['fa_GeV'] = 1.e16
                new = sim.run_dimensionless(**options)
                flat = sim.run_dimensionless(**options, curvature_211=False)
                self.assertGreater(new.ann_coeff_all[0, 0], flat.ann_coeff_all[0, 0])
                for result, curved in ((new, True), (flat, False)):
                    if sim is interacting:
                        path = Path(sim.save_dimensionless(result, output_dir=folder))
                    else:
                        path = Path(folder) / sim._dimensionless_filename(result)
                        sim.save_dimensionless(result, path)
                    self.assertEqual('_curv211' in path.name, curved)
                    if not curved:
                        # Simulate a pre-correction archive without an explicit flag.
                        with np.load(path) as saved:
                            fields = {k: saved[k] for k in saved.files if k != 'curvature_211'}
                        np.savez(path, **fields)
                    restored = sim.load_dimensionless(path)
                    self.assertIs(restored.curvature_211, curved)
                    assert_array_equal(restored.ann_coeff_all, result.ann_coeff_all)
                    assert_array_equal(restored.h_dimless_all, result.h_dimless_all)
                # P/N² = (omega_211/mu) * A * alpha_0² in G=M_initial=1 units.
                energy = new.omega_ann_over_mu[0] / 2.
                power = ParamCalculator.power_211_per_n2(new.alpha, r_g=new.Mtil)
                assert_allclose(new.ann_coeff_all[0]*energy*new.alpha_0**2, power, rtol=1.e-12)
                assert_allclose(new.h_dimless_all[0]**2,
                                4.*new.eps_all[0]**2*new.ann_coeff_all[0]/energy, rtol=1.e-12)

    def test_qcd_reanalysis_and_tag(self):
        old = qcd_prefix(Path('.'), .1, 1.e-6, tag='check', curvature_211=False)
        new = qcd_prefix(Path('.'), .1, 1.e-6, tag='check')
        self.assertEqual(new.name, old.name + '_curv211')
        levels = [(2, 1, 1), (3, 2, 2), (6, 4, 4), (5, 4, 4)]
        q, a0 = np.array([1., .99]), .1
        run = dict(q=q, alpha=a0, levels=levels, M0=1.e-6*interacting.M_SUN_PLANCK,
                   mass_solar=1.e-6, F_QCD_GeV=1.e12, fa_GeV=2.e12, t=np.array([0., 1.]),
                   order=4, model='multipole', bose=True, full=True, status='complete',
                   e=np.log(np.tile([1.e-15, 1.e-5], (len(levels), 1))))
        flat = peak_strains(run)
        curved = peak_strains(dict(run, curvature_211=True))
        self.assertEqual(flat[1:], curved[1:])
        for peaks, mode in ((flat, False), (curved, True)):
            rate = interacting.dimensionless_annihilation_rate(2, 1, a0, q[-1], curvature_211=mode)
            omega = 2.*spectrum.energy(2, 1, a0*q[-1], 4)
            h = 1.e-5*np.sqrt(8.*rate/omega)*run['M0']/interacting.KPC_PLANCK
            assert_allclose(peaks[0]['maximum_strain_1kpc'], h, rtol=1.e-12)

    def test_native_archive_selection(self):
        self.assertFalse(physics({})['curvature_211'])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / 'fixed_fa_infGeV' / 'M_1e-6Msun'
            target.mkdir(parents=True)
            for bose, curved, flags in [(False, False, ['--historical']),
                                        (True, False, ['--flat-211']), (True, True, [])]:
                tag = sweep_tag('multipole', bose_enhancement=bose, spectrum_order=4 if bose else 2,
                                curvature_211=curved)
                (target / f'alpha_0.1_{tag}_populations.npz').touch()
                self.assertEqual(regeneration_options(root), ('multipole', flags))
            self.assertEqual(regeneration_options(root, flat_211=True), ('multipole', ['--flat-211']))
            self.assertEqual(regeneration_options(root, historical=True), ('multipole', ['--historical']))
            # A mismatched table must be rejected before any peaks are measured.
            archive = target / 'wrong.npz'
            levels = [(2, 1, 1)]
            np.savez(archive, alpha_0=.1, fa_GeV=np.inf, LEVELS=levels,
                     actual_status='complete', initial_spin=.69)
            with self.assertRaisesRegex(ValueError, 'Physics mismatch'):
                next(archive_peaks(archive, 'inf', .1, (levels, [], 0., 1.), interacting,
                                   options=physics(dict(curvature_211=True))))
