"""Offline STQ comparison checks; no native executable or model is opened."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import stq_compare, stq_launch


def reply(width=0, *, windows=1, columns=0, ids=(1, 2), actual=None):
    counts = [0] * 9
    if width:
        counts[width if actual is None else actual] = windows
    return dict(ids=list(ids), text="test", windows=windows if width else 0,
                columns=columns, width_counts=counts, target_ms=10)


class PrefixCheckTests(unittest.TestCase):
    def check(self, make, *, sampled=False):
        with (patch.object(stq_compare, 'run', side_effect=lambda p, **req: make(req)),
              contextlib.redirect_stdout(io.StringIO())):
            return stq_compare.prefix_check(None, 128, sampled)

    def test_matching_ids_without_a_draft_window_are_inconclusive(self):
        result = self.check(lambda req: reply(req['verify_rows'], windows=0))
        self.assertEqual(len(result['records']), 16)
        self.assertTrue(all(r['first_divergence'] is None for r in result['records']))
        self.assertEqual([r['schedule_check'] for r in result['records']].count('insufficient'), 14)

    def test_actual_requested_width_is_required_in_the_measured_run(self):
        result = self.check(lambda req: reply(req['verify_rows'], windows=int(req['max_tokens'] == 16)))
        self.assertEqual([r['schedule_check'] for r in result['records']].count('insufficient'), 14)

    def test_column_or_wrong_width_is_unexpected_even_when_ids_match(self):
        result = self.check(lambda req: reply(req['verify_rows'],
                            columns=int(req['verify_rows'] == 2), actual=3))
        self.assertEqual([r['schedule_check'] for r in result['records']].count('unexpected'), 12)

    def test_column_only_and_contaminated_ar_cannot_count_as_dflash(self):
        self.assertEqual(stq_compare.schedule_check(reply(4, windows=0, columns=2), 4), 'unexpected')
        self.assertEqual(stq_compare.schedule_check(reply(4), 0), 'unexpected')
        inconsistent = reply(4)
        inconsistent['windows'] += 1
        self.assertEqual(stq_compare.schedule_check(inconsistent, 4), 'unexpected')

    def test_exact_width_and_seeded_divergence_are_independent(self):
        def make(req):
            self.assertEqual(req['seed'], 4721)
            self.assertFalse(req['reuse'])
            return reply(req['verify_rows'], ids=(1, 2 + int(req['verify_rows'] == 8)))
        result = self.check(make, sampled=True)
        self.assertTrue(all(r['schedule_check'] == 'match' for r in result['records']))
        self.assertEqual([r['first_divergence'] for r in result['records']].count(1), 2)

    def test_paused_host_does_not_launch_process(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'report.json'
            with (patch('sys.argv', ['stq_compare', 'engine', 'weights', '--out', str(out)]),
                  patch('tools.local_service.check_benchmark_host', side_effect=RuntimeError('paused')),
                  patch.object(stq_compare.subprocess, 'Popen') as launch):
                with self.assertRaisesRegex(RuntimeError, 'paused'):
                    stq_compare.main()
                launch.assert_not_called()
                self.assertFalse(out.exists())

    def test_compare_reports_all_failures_after_writing_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'report.json'
            def make(proc, **req):
                width = req.get('verify_rows', 0)
                return reply(width, windows=0, ids=(1, 2 + int(width == 8)))
            args = ['stq_compare', 'engine', 'weights', '--out', str(out), '--prefix-check', '128']
            with (patch('sys.argv', args),
                  patch('tools.local_service.check_benchmark_host') as guard,
                  patch.object(stq_compare.subprocess, 'Popen') as launch,
                  patch.object(stq_compare, 'run', side_effect=make),
                  contextlib.redirect_stdout(io.StringIO())):
                # Check order, not just whether both calls occur.
                launch.side_effect = lambda *a, **kw: guard.assert_called_once_with() or launch.return_value
                with self.assertRaisesRegex(SystemExit, 'verification diverged; insufficient verification windows'):
                    stq_compare.main()
            records = json.loads(out.read_text(encoding='utf8'))['records']
            self.assertEqual(len(records), 16)
            self.assertEqual([r['first_divergence'] for r in records].count(1), 2)

    def test_main_accepts_matching_tokens_and_measured_widths(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'report.json'
            args = ['stq_compare', 'engine', 'weights', '--out', str(out), '--prefix-check', '128']
            with (patch('sys.argv', args),
                  patch('tools.local_service.check_benchmark_host'),
                  patch.object(stq_compare.subprocess, 'Popen'),
                  patch.object(stq_compare, 'run', side_effect=lambda p, **req: reply(req.get('verify_rows', 0))),
                  contextlib.redirect_stdout(io.StringIO())):
                stq_compare.main()
            records = json.loads(out.read_text(encoding='utf8'))['records']
            self.assertTrue(all(r['schedule_check'] == 'match' for r in records))

    def test_standalone_launch_preserves_arguments_and_checks_before_spawn(self):
        args = ['stq_launch', 'bin with spaces/ae_stq.exe', 'weights with spaces.basalt', '128', '16384', '--serve', '8080']
        with (patch('sys.argv', args),
              patch('tools.local_service.check_benchmark_host', side_effect=RuntimeError('paused')) as guard,
              patch.object(stq_launch.subprocess, 'call', return_value=7) as launch):
            with self.assertRaisesRegex(RuntimeError, 'paused'):
                stq_launch.main()
            launch.assert_not_called()
            guard.side_effect = None
            guard.reset_mock()
            def spawn(command):
                guard.assert_called_once_with()
                self.assertEqual(command, args[1:])
                return 7
            launch.side_effect = spawn
            self.assertEqual(stq_launch.main(), 7)
