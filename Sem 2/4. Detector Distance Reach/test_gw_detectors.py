"""Check physical unit conversions, curve domains and combined plot coverage.

Run: MPLBACKEND=Agg python3 -m unittest discover -s <detector directory>.
"""
import unittest
from pathlib import Path
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import GWDetectors as gw


class DetectorCurveTests(unittest.TestCase):
    def test_imported_files_match_recorded_hashes(self):
        root = Path(gw.__file__).parent / 'data'
        manifest = json.loads((root / 'provenance.json').read_text())
        for filename, expected in manifest['sha256'].items():
            with self.subTest(filename=filename):
                self.assertEqual(hashlib.sha256((root / filename).read_bytes()).hexdigest(), expected)

    def test_eight_physical_families_and_ten_horizons(self):
        self.assertEqual(len(gw.TABULATED_DETECTORS), 15)
        self.assertEqual(len({d.family for d in gw.TABULATED_DETECTORS.values()}), 8)
        self.assertEqual(len(gw.SHARK_FIN_DETECTORS), 10)
        for det in gw.SHARK_FIN_DETECTORS.values():
            self.assertEqual(len(det.horizon_samples[0]), 901)

    def test_tabulated_noise_and_horizons_do_not_extrapolate(self):
        for det in gw.TABULATED_DETECTORS.values():
            with self.subTest(detector=det.name):
                low, high = det.frequency_band
                noise = det.noise_psd([low / 2, low, high, high * 2, 0, -1, np.nan])
                self.assertTrue(np.isnan(noise[[0, 3, 4, 5, 6]]).all())
                self.assertTrue(np.isfinite(noise[[1, 2]]).all())
                if det.horizon_file is not None:
                    m, distance = det.horizon_samples
                    np.testing.assert_allclose(det.binary_horizon_pc(m), distance, rtol=1e-13)
                    self.assertTrue(np.isnan(det.binary_horizon_pc([m[0] / 2, m[-1] * 2])).all())
                else:
                    with self.assertRaisesRegex(ValueError, 'No binary horizon data'):
                        det.binary_horizon_pc(1e-6)

    def test_photon_conversion_asd_units_endpoints_and_midpoints(self):
        # Published frequency [Hz] and ASD [Hz^-1/2] values, not PSD inputs.
        reference = {
            'alps_ii': (3e14, 1e15, 8.61812e-36, 2.58544e-36),
            'jura': (3e14, 1e15, 1.67989e-37, 5.03966e-38),
            'osqar_ii': (3e14, 1e15, 2.17198e-33, 6.51593e-34),
            'cast': (5.01187e17, 1.58489e18, 3.06305e-37, 9.68622e-38),
            'iaxo': (2.51189e17, 1.99526e18, 2.55272e-38, 3.21368e-39),
        }
        self.assertEqual(set(gw.PHOTON_REGENERATION_DETECTORS), set(reference))
        for key, (f0, f1, a0, a1) in reference.items():
            with self.subTest(detector=key):
                result = gw.detector_noise_psd(key, [f0, np.sqrt(f0*f1), f1])
                np.testing.assert_allclose(result, [a0*a0, a0*a1, a1*a1], rtol=1e-13)

    def test_mago_angular_frequency_conversion(self):
        # First published sample is omega=1096.5983.., ASD_omega=9.62915e-18.
        det = gw.TABULATED_DETECTORS['mago_broad']
        frequency = 1096.5983223359426 / (2 * np.pi)
        expected_psd = 9.62915213463117e-18 ** 2 / (2 * np.pi)
        self.assertAlmostEqual(float(det.noise_psd(frequency)) / expected_psd, 1, places=12)

    def test_sparse_tables_follow_published_power_laws(self):
        # Two-point DMRadio ASD scales as f^-2, hence PSD scales as f^-4.
        for key in ('dmradio_m3_broad', 'dmradio_gut_broad'):
            det = gw.TABULATED_DETECTORS[key]
            f0 = det.frequency_band[0]
            # Published endpoints are rounded to six significant figures.
            np.testing.assert_allclose(det.noise_psd(2 * f0) / det.noise_psd(f0),
                                       1 / 16, rtol=2e-5)
        # DALI ASD scales as f^-1/2, hence PSD scales as f^-1 (rounded endpoints).
        det = gw.TABULATED_DETECTORS['dali_ii']
        np.testing.assert_allclose(det.noise_psd(1.2e10) / det.noise_psd(6e9),
                                   0.5, rtol=1e-4)
        np.testing.assert_allclose(gw.detector_noise_psd('holometer', [1e6, 5e6, 1.3e7]), 2.5e-39, rtol=1e-13)

    def test_existing_ligo_data_are_already_psd(self):
        expected = 6.97545e-44
        self.assertAlmostEqual(float(gw.detector_noise_psd('ligo_data', 20)) / expected, 1, places=12)

    def test_default_plot_excludes_photon_conversion_and_covers_remaining_bands(self):
        fig, ax = gw.plot_all_noise_psds(n_pts=80, show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(len(ax.lines), len(gw.ALL_DETECTORS) - len(gw.PHOTON_REGENERATION_DETECTORS))
        excluded_names = {d.name for d in gw.PHOTON_REGENERATION_DETECTORS.values()}
        self.assertTrue(excluded_names.isdisjoint(line.get_label() for line in ax.lines))
        analytic_max = max(d.frequency_band[1] for d in gw.SHARK_FIN_DETECTORS.values())
        for line in ax.lines:
            if '(analytic)' in line.get_label():
                self.assertLessEqual(max(line.get_xdata()), analytic_max)
        self.assertIn('PSD', ax.get_ylabel())
        xmin, xmax = ax.get_xlim()
        for det in gw.SHARK_FIN_DETECTORS.values():
            self.assertLessEqual(xmin, det.frequency_band[0])
            self.assertGreaterEqual(xmax, det.frequency_band[1])
        # Native resonances must survive even when n_pts is small.
        for det in gw.MWB_DETECTORS:
            line = next(line for line in ax.lines if line.get_label() == f'{det.name} (analytic)')
            self.assertIn(det.f_mech, line.get_xdata())

    def test_asd_is_square_root_of_psd_and_limits_are_honoured(self):
        fig1, ax1 = gw.plot_all_noise_psds(1e3, 1e7, n_pts=100, show=False)
        fig2, ax2 = gw.plot_all_noise_psds(1e3, 1e7, n_pts=100, quantity='asd', show=False)
        self.addCleanup(plt.close, fig1)
        self.addCleanup(plt.close, fig2)
        self.assertEqual(ax1.get_xlim(), (1e3, 1e7))
        for line1, line2 in zip(ax1.lines, ax2.lines):
            np.testing.assert_allclose(line1.get_ydata(), line2.get_ydata() ** 2, rtol=1e-13)

    def test_bad_plot_settings_raise(self):
        for kwargs in ({'f_min': 0}, {'f_max': 1}, {'quantity': 'strain'}, {'n_pts': 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                gw.plot_all_noise_psds(show=False, **kwargs)


if __name__ == '__main__':
    unittest.main()
