"""Cache regression checks; no Wolfram installation is needed."""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from rates.wolfram.gw import run_axion_rates as runner


class ResultsCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.path = self.directory / 'differential_power.wl'
        self.old_label = 'annihilation: (2,1,1)'
        self.old_expression = '(GN*Nocc^2*\\[Alpha]^20)/(Pi*rg^4)'
        runner.write_results(self.path, {self.old_label: self.old_expression})

    def invoke(self, *arguments):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return runner.main([*arguments, '--output', str(self.directory)])

    def test_cached_level_needs_neither_notebook_nor_kernel(self):
        before = self.path.read_bytes()
        with patch.object(runner, 'evaluate', side_effect=AssertionError('must not evaluate')):
            code = self.invoke('annihilation', '--level', '2', '1', '1',
                               '--notebook-dir', '/nonexistent', '--wolframscript', '/nonexistent')
        self.assertEqual(code, 0)
        self.assertEqual(self.path.read_bytes(), before)

    def test_new_level_appends_full_expression_and_then_skips(self):
        fixture_dir = self.directory / 'notebooks'
        fixture_dir.mkdir()
        (fixture_dir / runner.NOTEBOOKS['annihilation']).touch()
        expression = '(123456789123456789*GN*Nocc^2*\\[Alpha]^24*(1+Cos[4*\\[Theta]k]))/(987654321*Pi*rg^4)'
        with patch.object(runner, 'evaluate', return_value={'status': 'success', 'differential_power_inputform': expression, 'elapsed_seconds': 1}) as call:
            arguments = ('annihilation', '--level', '3', '2', '2', '--notebook-dir', str(fixture_dir))
            self.assertEqual(self.invoke(*arguments), 0)
            self.assertEqual(self.invoke(*arguments), 0)
            self.assertEqual(call.call_count, 1)
        self.assertEqual(runner.read_results(self.path), {
            self.old_label: self.old_expression, 'annihilation: (3,2,2)': expression})
        self.assertEqual(sorted(p.name for p in self.directory.iterdir()), ['differential_power.wl', 'notebooks'])

    def test_transition_keys_include_both_states_and_direction(self):
        a = runner.process_label('transition', {'initial': [3, 1, 1], 'final': [2, 1, 1]})
        b = runner.process_label('transition', {'initial': [4, 1, 1], 'final': [2, 1, 1]})
        self.assertEqual(a, 'transition: (3,1,1) -> (2,1,1)')
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, self.old_label)
        entries = {self.old_label: self.old_expression, a: '0', b: 'GN/(Pi*rg^4)'}
        runner.write_results(self.path, entries)
        self.assertEqual(runner.read_results(self.path), entries)

    def test_cached_parameters_evaluate_only_saved_expression(self):
        before = self.path.read_bytes()
        with patch.object(runner, 'evaluate', return_value={
                'differential_power_inputform': self.old_expression, 'substituted_value_inputform': '1.0'}) as call:
            self.assertEqual(self.invoke('annihilation', '--level', '2', '1', '1', '--alpha', '0.1',
                                         '--notebook-dir', '/nonexistent'), 0)
        request = call.call_args.args[0]
        self.assertEqual(request['cached_expression'], self.old_expression)
        self.assertNotIn('notebook', request)
        self.assertEqual(self.path.read_bytes(), before)

    def test_failed_or_timed_out_new_calculation_preserves_cache(self):
        (self.directory / runner.NOTEBOOKS['annihilation']).touch()
        before = self.path.read_bytes()
        for error, expected in [(ValueError('failed'), 1), (TimeoutError('timeout'), 124)]:
            with self.subTest(error=type(error)), patch.object(runner, 'evaluate', side_effect=error):
                self.assertEqual(self.invoke('annihilation', '--level', '3', '2', '2',
                                             '--notebook-dir', str(self.directory)), expected)
                self.assertEqual(self.path.read_bytes(), before)

    def test_incomplete_cache_is_not_used_or_overwritten(self):
        self.path.write_text(runner.CACHE_HEADER + '<|\n  "annihilation: (2,1,1)" -> Cos[\n|>\n')
        before = self.path.read_bytes()
        with patch.object(runner, 'evaluate', side_effect=AssertionError('must not evaluate')):
            self.assertEqual(self.invoke('annihilation', '--level', '2', '1', '1'), 1)
        self.assertEqual(self.path.read_bytes(), before)

    def test_duplicate_label_is_rejected(self):
        self.path.write_text(runner.CACHE_HEADER + '<|\n  "annihilation: (2,1,1)" -> 1,\n  "annihilation: (2,1,1)" -> 2\n|>\n')
        with self.assertRaisesRegex(ValueError, 'Duplicate process'):
            runner.read_results(self.path)

    def test_failed_atomic_replace_preserves_cache(self):
        before = self.path.read_bytes()
        with patch.object(runner.os, 'replace', side_effect=OSError('failed write')):
            with self.assertRaises(OSError):
                runner.write_results(self.path, {self.old_label: '99'})
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.directory.iterdir()), [self.path])

    @unittest.skipUnless(sys.platform != 'win32', 'POSIX concurrency check')
    def test_simultaneous_identical_requests_calculate_once(self):
        (self.directory / runner.NOTEBOOKS['annihilation']).touch()
        calls = self.directory / 'calls'
        code = r'''
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import run_axion_rates as runner
def evaluate(request, args):
    with Path(sys.argv[3]).open('a') as stream:
        stream.write('called\n')
    time.sleep(0.5)
    return {'differential_power_inputform': '223*GN/(4*Pi*rg^4)', 'elapsed_seconds': 0.5}
runner.evaluate = evaluate
raise SystemExit(runner.main(['annihilation', '--level', '3', '2', '2', '--notebook-dir', sys.argv[2], '--output', sys.argv[2]]))
'''
        command = [sys.executable, '-c', code, str(Path(runner.__file__).parent), str(self.directory), str(calls)]
        processes = [subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
        for proc in processes:
            stdout, stderr = proc.communicate(timeout=15)
            self.assertEqual(proc.returncode, 0, stdout + stderr)
        self.assertEqual(calls.read_text().splitlines(), ['called'])
        self.assertEqual(len(runner.read_results(self.path)), 2)
        self.assertEqual(runner.read_results(self.path)[self.old_label], self.old_expression)


if __name__ == '__main__':
    unittest.main()
