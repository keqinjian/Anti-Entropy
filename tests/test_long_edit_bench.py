"""Offline checks for prompt sizing, conversation branches and the HTTP usage ledger."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import long_edit_bench as bench


class LongEdit(unittest.TestCase):
    def test_writing_measures_completed_followups_by_elapsed_time(self):
        first = f'{bench.EARLY} {bench.MIDDLE} {bench.OLD} 通过重放同一请求对照预填时间和缓存命中数量，检查速度差异。'
        for truncated in (False, True):
            sizes = []

            def turn(port, headers, model, messages, limit):
                i = len(sizes)
                sizes.append(len(messages))
                messages.append(dict(role='assistant', content=first if not i else '说明'))
                duration = (9, 1, 3, 2)[i]
                return dict(first=0.25, last=0.25 + duration, wall=duration + 0.3,
                            finish='length' if truncated and i == 2 else 'stop',
                            decode_tps=60 / duration, usage=dict(prompt_tokens=2048, completion_tokens=61))

            with (TemporaryDirectory() as tmp, patch.object(bench.spec_compare, 'turn', turn),
                  patch.object(bench, 'prepare', return_value=('test', None)), redirect_stdout(io.StringIO())):
                args = SimpleNamespace(out=Path(tmp)/'report.json', target=2048, back=512, conversation=True,
                                       url='http://127.0.0.1:8080/v1', model='test', output=128)
                self.assertEqual(bench.exercise(args, None), not truncated)
                report = json.loads(args.out.read_bytes())
            self.assertEqual(sizes, [1, 3, 5, 7])
            if truncated:
                self.assertNotIn('writing', report)
            else:
                self.assertEqual(report['writing']['decode_tps'], 30)

    def test_failed_stream_keeps_diagnostic_without_followup(self):
        failure = dict(status='failed', usage={}, error='missing usage', decode_tps=None)
        with (TemporaryDirectory() as tmp, patch.object(bench.spec_compare, 'turn', return_value=failure) as turn,
              patch.object(bench, 'prepare', return_value=('test', None)), redirect_stdout(io.StringIO())):
            args = SimpleNamespace(out=Path(tmp)/'report.json', target=2048, back=512,
                                   url='http://127.0.0.1:8080/v1', model='test', output=128)
            self.assertFalse(bench.exercise(args, None))
            turn.assert_called_once()
            row, = json.loads(args.out.read_bytes())['records']
            self.assertEqual((row['name'], row['error']), ('cold', 'missing usage'))

    def test_wire_target_and_position(self):
        def count(text):
            return 24 + len(text) // 3

        for target, back in ((2048, 512), (32768, 9216), (210000, 9216)):
            text = bench.build(count, target, back)
            self.assertEqual(count(text), target)
            self.assertLess(text.index(bench.EARLY), text.index(bench.MIDDLE))
            self.assertLess(text.index(bench.MIDDLE), text.index(bench.OLD))
            self.assertAlmostEqual(len(text[text.index(bench.OLD):]) // 3 + 7, back, delta=2)

    def test_replay_drops_stale_history_and_preserves_unknown_cache(self):
        prose = '通过重放同一请求对照预填时间和缓存命中数量，检查速度差异。'
        first = f'{bench.EARLY} {bench.MIDDLE} {bench.OLD}\n{prose}'
        self.assertFalse(bench.validate('edit', first, 'stop')['ok'])
        self.assertFalse(bench.validate('cold', first, 'length')['ok'])
        answers = iter((first, bench.OLD + prose, first.replace(bench.OLD, bench.NEW)))
        calls = []

        def turn(port, headers, model, messages, limit):
            calls.append(messages.copy())
            messages.append(dict(role='assistant', content=next(answers)))
            usage = dict(prompt_tokens=2048, completion_tokens=48)
            return dict(first=.125, last=.625, wall=.630, finish='stop', decode_tps=94, usage=usage)

        with TemporaryDirectory() as tmp, patch.object(bench.spec_compare, 'turn', turn), redirect_stdout(io.StringIO()):
            args = SimpleNamespace(case=Path(tmp)/'case.txt', out=Path(tmp)/'out.json', target=2048, back=512,
                                   url='http://127.0.0.1:8080/v1', model='test', output=128)
            args.case.write_text(bench.EARLY + bench.MIDDLE + bench.MARK + bench.OLD, encoding='utf-8')
            self.assertTrue(bench.exercise(args, None))
            rows = json.loads(args.out.read_bytes())['records']
        self.assertEqual([len(m) for m in calls], [1, 3, 1])
        self.assertEqual(calls[1][1]['content'], first)
        self.assertEqual(calls[0][0]['content'].replace(bench.OLD, bench.NEW), calls[2][0]['content'])
        self.assertEqual(rows[0]['ttft_ms'], 125)
        self.assertIsNone(rows[2]['prefill_tokens'])

    def test_no_assistant_skips_follow_and_never_scores_prompt(self):
        prose = '通过重放同一请求对照预填时间和缓存命中数量，检查速度差异。'
        original = f'{bench.EARLY} {bench.MIDDLE}{bench.MARK}{bench.OLD}\n{prose}'
        self.assertTrue(bench.validate('cold', original, 'stop')['ok'])

        def turn(port, headers, model, messages, limit):
            edited = bench.NEW in messages[0]['content']
            if edited:
                messages.append(dict(role='assistant', content=original.replace(bench.OLD, bench.NEW)))
            return dict(first=.125 if edited else None, first_visible=.25 if edited else None,
                        first_model=.1, wall=.5, finish='stop', decode_tps=None,
                        usage=dict(prompt_tokens=2048, completion_tokens=48))

        with (TemporaryDirectory() as tmp, patch.object(bench.spec_compare, 'turn', turn),
              patch.object(bench, 'prepare', return_value=(original, None)), redirect_stdout(io.StringIO())):
            args = SimpleNamespace(out=Path(tmp)/'report.json', target=2048, back=512,
                                   url='http://127.0.0.1:8080/v1', model='test', output=128)
            self.assertFalse(bench.exercise(args, None))
            cold, edit = json.loads(args.out.read_bytes())['records']
        self.assertFalse(cold['facts_ok'])
        self.assertIsNone(cold['ttft_ms'])
        self.assertEqual((edit['name'], edit['ok'], edit['ttft_ms'], edit['first_visible_ms']), ('edit', True, 125, 250))
