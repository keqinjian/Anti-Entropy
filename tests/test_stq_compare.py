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
    return dict(ids=list(ids), tokens=len(ids), stop=True, text="test", windows=windows if width else 0,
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

    def test_prefix_matching_ids_cannot_hide_invalid_termination(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'report.json'
            args = ['stq_compare', 'engine', 'weights', '--out', str(out), '--prefix-check', '128']
            def make(proc, **req):
                row = reply(req.get('verify_rows', 0))
                if req.get('verify_rows') == 4:
                    row['stop'] = False  # Two output IDs, far short of the cap.
                return row
            with (patch('sys.argv', args), patch('tools.local_service.check_benchmark_host'),
                  patch.object(stq_compare.subprocess, 'Popen'),
                  patch.object(stq_compare, 'run', side_effect=make), contextlib.redirect_stdout(io.StringIO())):
                with self.assertRaisesRegex(SystemExit, 'invalid termination evidence'):
                    stq_compare.main()
            rows = json.loads(out.read_text(encoding='utf8'))['records']
            self.assertTrue(all(r['first_divergence'] is None and r['schedule_check'] == 'match' for r in rows))
            self.assertEqual([r['finish'] for r in rows].count('unknown'), 2)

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


class OutputDiagnosticTests(unittest.TestCase):
    def test_finish_requires_native_evidence(self):
        limit = 4
        for n, ids, stop, expected in (
                (0, [], True, 'stop'), (3, [1]*3, True, 'stop'),
                (4, [1]*4, False, 'length'), (4, [1]*4, True, 'unknown'),
                (2, [1]*2, False, 'unknown'), (4, [1]*3, False, 'unknown'),
                (4, [1]*4, 0, 'unknown'), (4, [1]*4, None, 'unknown'),
                (True, [1], True, 'unknown'), (4.0, [1]*4, False, 'unknown'),
                (-1, [], True, 'unknown'), (5, [1]*5, False, 'unknown')):
            with self.subTest(n=n, stop=stop, ids=ids):
                self.assertEqual(stq_compare.finish_status(dict(tokens=n, ids=ids, stop=stop), limit), expected)
        self.assertEqual(stq_compare.finish_status({}, limit), 'unknown')

    def test_main_separates_finish_format_and_content_from_legacy_grade(self):
        import hashlib
        from tools.spec_compare import EXPECTED, assess
        exact = json.dumps(EXPECTED['builds'])
        duplicate = exact.replace('"id": 1,', '"id": 0, "id": 1,', 1)
        self.assertEqual(assess('builds', duplicate), 'exact')
        fence = lambda text: '```json\r\n' + text + '\r\n```'
        cases = [
            ('builds', '{"unfinished":', False, 1024, 'length', 'invalid_json', None, False),
            ('builds', '{"unfinished":', True, 3, 'stop', 'invalid_json', None, False),
            ('builds', exact, True, 200, 'stop', 'bare_json', 'exact', False),
            ('builds', exact, False, 1024, 'length', 'bare_json', 'exact', False),
            ('builds', fence(exact), True, 200, 'stop', 'fenced_json', 'exact', True),
            ('builds', fence('[]'), True, 10, 'stop', 'fenced_json', 'wrong_values', True),
            ('builds', duplicate, True, 200, 'stop', 'invalid_json', None, False),
            ('builds', fence(duplicate), True, 200, 'stop', 'invalid_json', None, True),
            ('builds', '{"nested":{"a":0,"a":1}}', True, 20, 'stop', 'invalid_json', None, False),
            ('builds', '[NaN, Infinity, -Infinity]', True, 9, 'stop', 'invalid_json', None, False),
            ('builds', fence('[1e999]'), True, 7, 'stop', 'invalid_json', None, True),
            ('builds', fence('{"broken":'), True, 10, 'stop', 'invalid_json', None, True),
            ('builds', '```json\n```', True, 6, 'stop', 'invalid_json', None, True),
            ('builds', fence('["``` inline"]'), True, 10, 'stop', 'fenced_json', 'wrong_values', True),
            ('builds', fence(fence(exact)), True, 220, 'stop', 'invalid_json', None, False),
            ('builds', 'Introduction\n' + fence(exact), True, 220, 'stop', 'invalid_json', None, False),
            ('builds', fence(exact) + '\nExplanation', True, 220, 'stop', 'invalid_json', None, False),
            ('builds', fence(exact) + '\n' + fence(exact), True, 420, 'stop', 'invalid_json', None, False),
            ('squares', 'assert (', False, 1024, 'length', 'invalid_python', None, None),
            ('squares', 'assert (', True, 2, 'stop', 'invalid_python', None, None),
            ('squares', 'assert square(1) == 2', True, 8, 'stop', 'python_syntax', 'different_ast', None),
            ('dates', 'bad csv', True, 2, 'stop', None, 'wrong_csv', None),
        ]
        def native(text, stop, n):
            return dict(text=text, ids=[1]*n, stop=stop, tokens=n, wall_ms=11, ttft_ms=1, decode=99)
        replies = [native('OK', True, 0)] + [native(text, stop, n) for _, text, stop, n, *_ in cases]
        # Exercise the real JSONL serializer/parser and replay via a fake process.
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'report.json'
            args = ['stq_compare', 'engine', 'weights', '--out', str(out)]
            with (patch('sys.argv', args),
                  patch('tools.local_service.check_benchmark_host'),
                  patch.object(stq_compare.subprocess, 'Popen') as launch,
                  patch.object(stq_compare, 'scenarios', side_effect=lambda suite: [[(name, 'public synthetic')] for name, *_ in cases] if suite == 'all' else []),
                  contextlib.redirect_stdout(io.StringIO())):
                proc = launch.return_value.__enter__.return_value
                proc.stdin = io.BytesIO()
                proc.stdout = io.BytesIO(b''.join(json.dumps(r).encode()+b'\n' for r in replies))
                stq_compare.main()
                requests = [json.loads(line) for line in proc.stdin.getvalue().splitlines()]
            records = json.loads(out.read_text(encoding='utf8'))['all']['records']
        self.assertEqual(len(records), len(cases))
        self.assertEqual(len(requests), len(cases)+1)
        self.assertTrue(all(req['max_tokens']==1024 for req in requests[1:]))
        for row, (name, text, stop, n, finish, form, content, fenced) in zip(records, cases):
            with self.subTest(name=name, finish=finish, form=form, text=text[:40]):
                self.assertEqual((row['finish'], row['format_check'], row['content_check'], row['json_fenced']),
                                 (finish, form, content, fenced))
                self.assertEqual(row['check'], assess(name,text))
                self.assertEqual(row['sha'], hashlib.sha256(text.encode()).hexdigest())
                self.assertEqual((row['stop'], row['tokens'], row['max_tokens']), (stop,n,1024))
                self.assertEqual((row['ttft_ms'], row['wall_ms'], row['decode']), (1,11,99))
                self.assertNotIn('text', row)
                self.assertNotIn('ids', row)
