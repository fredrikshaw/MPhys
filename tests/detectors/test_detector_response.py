"""Check physical timing conventions, declared hypotheses, and reach integration."""
import ast
import math
from pathlib import Path
import unittest
import warnings
import numpy as np
from pbh_sr.detectors import GWDetectors as gw
from pbh_sr.detectors.DetectorResponse import ResponseComponent, SteadyStateResponseWarning


class ResponseTests(unittest.TestCase):
    def test_every_plotted_detector_has_a_positive_scoped_component_time(self):
        self.assertEqual(set(gw.PLOTTED_DETECTOR_KEYS),set(gw.DETECTOR_RESPONSE_MODELS))
        self.assertEqual(len(gw.PLOTTED_DETECTOR_KEYS),14)
        for key in gw.PLOTTED_DETECTOR_KEYS:
            with self.subTest(detector=key):
                model=gw.detector_response(key)
                self.assertGreater(gw.ALL_DETECTORS[key].ring_up_time(),0)
                self.assertTrue(math.isfinite(model.ring_up_time()))
                self.assertNotEqual(model.ring_up_time(),1.0)
                self.assertFalse(model.calibrated_full_transfer)
                self.assertTrue(all(c.source.startswith('https://') and c.scope for c in model.components))

    def test_mechanical_amplitude_convention_and_live_configuration(self):
        self.assertAlmostEqual(gw.ADMX_EFR.ring_up_time(),1e6/(math.pi*1400))
        self.assertAlmostEqual(gw.DMRADIO_GUT.ring_up_time(),1e7/(math.pi*1000))
        self.assertAlmostEqual(gw.TABULATED_DETECTORS['mwb_dmr_broad'].ring_up_time(),1e7/(math.pi*1000))
        original=gw.ADMX_EFR.Q_mech
        try:
            gw.ADMX_EFR.Q_mech=2*original
            self.assertAlmostEqual(gw.ADMX_EFR.ring_up_time(),2*original/(math.pi*1400))
        finally:
            gw.ADMX_EFR.Q_mech=original

    def test_optional_lc_is_separate_from_broadband_mechanical_mode(self):
        original=gw.DMRADIO_GUT.use_LC
        try:
            gw.DMRADIO_GUT.use_LC=True
            tau=gw.DMRADIO_GUT.ring_up_time('lc_mode')
            self.assertAlmostEqual(tau,gw.DMRADIO_GUT.Q_EM/(math.pi*gw.DMRADIO_GUT.f_LC))
        finally:
            gw.DMRADIO_GUT.use_LC=original

    def test_hypothetical_receiver_is_causal_and_has_declared_bandwidth(self):
        for key in ('lev_sc_1g','lev_sc_30kg','dmradio_m3_broad',
                    'dmradio_gut_broad','madmax_broad','dali_ii'):
            with self.subTest(detector=key):
                model=gw.detector_response(key)
                component=model.component('receiver_envelope')
                self.assertEqual(component.origin,'hypothetical')
                self.assertAlmostEqual(component.amplitude_time_s,1/(2*math.pi*1e6))
                tau=component.amplitude_time_s
                np.testing.assert_allclose(component.envelope_step([-tau,0,tau,10*tau]),
                                          [0,0,1-math.exp(-1),1-math.exp(-10)])
                self.assertAlmostEqual(abs(component.envelope_transfer(1e6)),1/math.sqrt(2))

    def test_ligo_pole_and_hf_comb_are_not_legacy_asd_anchor(self):
        expected=1/(2*math.pi*450)
        self.assertAlmostEqual(gw.IFO_DETECTORS['ligo_data'].ring_up_time(),expected)
        self.assertAlmostEqual(gw.TABULATED_DETECTORS['ligo_o4a'].ring_up_time(),expected)
        hf=gw.detector_response('adv_ligo')
        self.assertEqual(hf.component('comb_tooth').origin,'hypothetical')
        self.assertAlmostEqual(hf.ring_up_time(),1/(math.pi*1000))
        self.assertAlmostEqual(gw.IFO_DETECTORS['adv_ligo'].physical_fsr_hz,37500)
        self.assertEqual(gw.IFO_DETECTORS['adv_ligo'].f_FSR,1000)  # Existing ASD anchor retained.

    def test_holometer_delay_and_electronic_ringup_are_distinct(self):
        model=gw.detector_response('holometer')
        window=model.component('optical_window')
        self.assertAlmostEqual(window.propagation_window_s,2*39.2/299792458)
        self.assertIsNone(window.amplitude_time_s)
        self.assertAlmostEqual(model.ring_up_time(),2/(math.pi*1.5e6))
        self.assertNotAlmostEqual(model.ring_up_time(),1/(2*math.pi*350))
        with self.assertRaises(ValueError): model.ring_up_time('optical_window')

    def test_mago_uses_loaded_not_intrinsic_quality_factor(self):
        model=gw.detector_response('mago_broad')
        self.assertAlmostEqual(model.ring_up_time(),2e-4)
        self.assertAlmostEqual(model.ring_up_time('mechanical_mode'),200)
        self.assertEqual(model.component('signal_em_mode').parameters['quality_factor'],1e5)
        self.assertAlmostEqual(model.component('signal_em_mode').gw_resonance_hz(1600),1e4/(2*math.pi))
        with self.assertWarns(SteadyStateResponseWarning):
            issues=model.check_steady_state(1600,0.0001)
        self.assertTrue(any('selected component' in issue for issue in issues))

    def test_changed_parameters_are_explicit_overrides(self):
        original=gw.detector_response('ligo_o4a')
        updated=original.with_component_parameters('darm_pole',pole_hz=500)
        self.assertEqual(updated.component('darm_pole').origin,'configured_override')
        self.assertTrue(updated.assumptions)
        self.assertEqual(original.component('darm_pole').parameters['pole_hz'],450)
        with self.assertRaises(ValueError): original.with_component_parameters('typo',pole_hz=500)

    def test_all_receiver_poles_and_propagation_are_checked(self):
        with self.assertRaisesRegex(ValueError,'optical_window'):
            gw.detector_response('holometer').check_steady_state(13e6,1e-7,strict=True)
        with self.assertWarns(SteadyStateResponseWarning):
            issues=gw.detector_response('mwb_efr').check_steady_state(1e8,1e-8)
        self.assertTrue(any('receiver_envelope' in issue for issue in issues))

    def test_assumptions_and_short_signals_can_be_rejected_explicitly(self):
        model=gw.detector_response('mwb_efr')
        with self.assertWarns(SteadyStateResponseWarning):
            issues=model.check_steady_state(1400,0.1)
        self.assertTrue(any('steady-state' in s for s in issues))
        with self.assertRaisesRegex(ValueError,'steady-state'):
            model.check_steady_state(1400,0.1,strict=True)
        with self.assertWarns(SteadyStateResponseWarning):
            far=model.check_steady_state(1e7,0.1)
        self.assertFalse(any('source may not reach' in s for s in far))


class ReachResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the actual functions without importing unrelated source-rate,
        # merger-rate and plotting dependencies or running an expensive sweep.
        path=Path(gw.__file__).parent/'DetectorReach.py'
        tree=ast.parse(path.read_text())
        names={'_get_noise','_get_det_config','compute_point'}
        functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
        namespace=dict(vars(gw),np=np)
        exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),'exec'),namespace)
        cls.compute=staticmethod(namespace['compute_point'])

    def test_short_source_is_not_silently_declared_undetectable(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            f,d,h,T,sn=self.compute(1,lambda M:1400,lambda f,M:1e-15,
                                   lambda f,M:0.1,gw.ADMX_EFR,(100,1e7))
        self.assertGreater(d,0)
        self.assertAlmostEqual(d,h*np.sqrt(T/sn)/gw.KPC_TO_M)
        self.assertTrue(any(issubclass(w.category,SteadyStateResponseWarning) for w in caught))

    def test_strict_response_checks_raise_instead_of_returning_zero_reach(self):
        with self.assertRaisesRegex(ValueError,'steady-state'):
            self.compute(1,lambda M:1400,lambda f,M:1e-15,
                         lambda f,M:0.1,gw.ADMX_EFR,(100,1e7),strict_response=True)

    def test_tabulated_detector_dispatch_and_year_cap(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',SteadyStateResponseWarning)
            f,d,h,T,sn=self.compute(1,lambda M:1e7,lambda f,M:1e-15,
                                   lambda f,M:1e10,'dmradio_m3_broad',(1e6,1e8))
        self.assertGreater(d,0)
        self.assertAlmostEqual(d,h*np.sqrt(365.25*86400/sn)/gw.KPC_TO_M)


if __name__=='__main__': unittest.main()
