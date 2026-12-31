"""Offline contrasts for answer, work and timing attribution."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1]/'tools'), *sys.path]):
    import deadline_cancel
    import flash_history
    import flash_pair
    import prefill_workloads as prefill
    import quality_gate
    import refill_probe


class SerialComparison(unittest.TestCase):
    def setUp(self):
        plan = dict(stages=[0, 1], prefill_window=4096, flash_prefill_split=1,
                    matmul='strict', mtp_max=2, codec_policy='phase')
        rows = [dict(name=name, answer=name, input_tokens=4, input_sha256='prompt', output_sha256=name,
                     output_tokens=7, max_tokens=16, proposed=4, accepted=3, reason='stop', coverage_ok=True)
                for name in ('zh', 'code')]
        self.base = dict(ae={'sha256': 'binary'}, weights=['weights'], devices=[0, 1], options=[],
                         late_ms=80, context=65536, plan=plan, records=rows,
                         summary=dict(parallel=1, wall_ms=100, last_first_ms=60, failures=[]))
        self.pair = deepcopy(self.base)
        self.pair['options'].append('--flash-duet')
        self.now = self.pair['summary']
        self.now.update(parallel=2, wall_ms=65, paired=True)

    def test_only_draft_counts_changed(self):
        self.pair['records'][0]['proposed'] += 1
        flash_pair.compare(self.pair, self.base)
        self.assertEqual(self.now['serial_differences'], dict(inputs=[], answers=[], execution=['zh.proposed']))
        self.assertEqual(self.now['failures'], [])
        self.assertIn('speedup', self.now)
        flash_pair.compare(self.pair, self.base, require_execution=True)
        self.assertEqual(self.now['failures'], ['serial_execution'])
        self.assertNotIn('speedup', self.now)

    def test_wrong_body_even_with_stale_digest(self):
        self.pair['records'][1]['answer'] = 'wrong'
        flash_pair.compare(self.pair, self.base)
        self.assertEqual(self.now['failures'], ['serial_answers'])
        self.assertNotIn('speedup', self.now)

    def test_recheck_keeps_uncertainty_and_unrelated_failure(self):
        self.base.pop('weights')
        self.base.pop('late_ms')
        self.base.pop('summary')
        self.now['failures'] = ['serial_answers', 'stream_accounting']
        flash_pair.compare(self.pair, self.base)
        self.assertEqual(self.now['failures'], ['stream_accounting'])
        self.assertEqual(set(self.now['incomparable_fields']), {'weights', 'late_ms', 'serial_vs_duet', 'failures'})
        self.assertNotIn('speedup', self.now)

    def test_input_change_is_not_an_answer_error(self):
        self.pair['records'][1]['input_sha256'] = 'different'
        flash_pair.compare(self.pair, self.base)
        self.assertEqual(self.now['failures'], ['serial_inputs'])
        self.assertNotIn('speedup', self.now)


class History(unittest.TestCase):
    def test_only_original_answers_go_to_the_local_fixture(self):
        cases = [(name, 'question-' + name, 0, 1, 0, 500) for name in ('review', 'follow', 'fill')]
        history = []
        for i, case in enumerate(cases):
            body, _ = flash_history.payload(case, i, history)
            history = [*body['messages'], dict(role='assistant', content='answer-' + case[0])]
        report = dict(material=flash_history.wf.digest(cases), exe=dict(sha256='base'),
                      records=dict(fill=dict(input_sha256=flash_history.wf.digest(body))))
        with TemporaryDirectory() as root:
            path = Path(root)/'fixture.json'
            flash_history.save_history(path, report, history)
            fixed, replies = flash_history.load_history(path, cases)
            self.assertEqual(replies, ['answer-review', 'answer-follow'])
            self.assertNotIn('answer-', json.dumps(fixed))
            self.assertNotIn('question-', path.read_text())
            path.write_text(path.read_text().replace('answer-follow', 'altered'))
            with self.assertRaisesRegex(ValueError, 'fill input'):
                flash_history.load_history(path, cases)

    def test_partial_ledgers_cannot_cancel_across_requests(self):
        engine = dict(verified_batches=1, verified_rows=2, drafted=1, proposed=1, accepted=1)
        cost = dict(batches=1, verified=1, accepted=1)
        result = flash_history.verification([dict(engine, draft_cost=[cost, cost]), engine])
        self.assertIsNone(result['batched_hits'])

    def test_duplicate_fill_key(self):
        self.assertFalse(flash_history.valid('fill', '{"retain_projections":"a","retain_projections":"b",'
                                                    '"promote_experts":"c","stage_input":"d"}'))

    def test_stop_and_suppressed_follow_are_not_batched_candidates(self):
        engine = dict(verified_batches=2, verified_rows=5, drafted=5, proposed=4, accepted=3,
                      draft_cost=[dict(batches=1, verified=2, accepted=2),
                                  dict(batches=1, verified=1, accepted=0)])
        result = flash_history.verification([engine])
        self.assertEqual((result['batched_candidates'], result['batched_hits'], result['batched_steps']),
                         (3, 2, 4))
        self.assertEqual(result['accepted'], 3)
        del engine['draft_cost']
        self.assertIsNone(flash_history.verification([engine])['batched_hits'])


class SerialReports(unittest.TestCase):
    def report(self, flash=False):
        records = {}
        for name in (('review', 'follow', 'fill') if flash else prefill.TASKS):
            cached = 48 if name in ('follow', 'fill') else 0
            engine = dict(id=name, input_tokens=64, cached_tokens=cached, output_tokens=4, max_tokens=8,
                          reason='stop', prompt_ms=10, decode_ms=20, queue_ms=1, scheduler_ms=2,
                          verified_batches=2, verified_rows=4, proposed=2, drafted=2, accepted=1)
            records[name] = dict(name=name, id=name, input_sha256=name, output_sha256='same', ok=True,
                                 engine=engine, finish='stop', first_ms=12, total_ms=34, new_tokens=64-cached,
                                 sampling=dict(seed=1))
        result = dict(exe=dict(sha256='base'), weights=['model'], devices=['gpu'], plan=dict(stages=[dict(gpu=0)]))
        if flash:
            result.update(records=records, config=dict(options=['--graph']), material='source')
        else:
            result.update(requests=records, options=['--no-prefix-cache'])
        return result

    def test_both_sides_missing_task_or_candidate_cache_hit(self):
        old = self.report()
        new = deepcopy(old)
        new['requests']['warm']['engine'].update(input_tokens=65, cached_tokens=1)
        with self.assertRaisesRegex(ValueError, 'cache'):
            prefill.compare(new, old)
        del old['requests']['service']
        with self.assertRaisesRegex(ValueError, 'order'):
            prefill.compare(old, old)

    def test_equal_digest_is_not_a_grade_or_token_count(self):
        old = self.report()
        old['requests']['tool/refill'].update(ok=False, grade='wrong_answer')
        new = deepcopy(old)
        new['requests']['warm']['engine']['output_tokens'] += 1
        new['requests']['cold']['total_ms'] -= 2
        new['requests']['service']['first_ms'] += 3
        new['requests']['service']['engine']['queue_ms'] += 2
        result = prefill.compare(new, old)['pairing']
        self.assertEqual(result['changed_output'], ['warm'])
        self.assertEqual(result['failed'], ['tool/refill'])
        self.assertEqual(result['slower_first_ms'], dict(service=3))
        self.assertEqual(result['warm_saved_ms']['queue_ms'], -2)
        self.assertEqual(result['warm_saved_ms']['wall_ms'], 0)
        self.assertEqual(result['all_saved_ms']['wall_ms'], 2)

    def test_flash_shadow_work_and_legacy_evidence(self):
        old = self.report(flash=True)
        new = deepcopy(old)
        new['records']['follow']['engine']['flash_ahead'] = dict(drafted=3)
        old['records']['review']['engine']['expert_device_layers'] = 10
        new['records']['review']['engine']['expert_device_layers'] = 12
        result = flash_history.audit(new, old)['pairing']
        self.assertEqual(result['changed_work'], ['follow'])
        self.assertEqual(result['changed_execution'], ['review'])
        legacy = dict(records=old['records'], options=['--graph'], material='source', binary='base',
                      drained=True, ledger=True)
        self.assertIn('devices', flash_history.audit(new, legacy)['pairing']['missing'])
        with self.assertRaisesRegex(ValueError, 'Cannot pair'):
            flash_history.compare(new, legacy)

    def test_fixed_history_requires_full_prompt_reuse_and_a_separate_baseline(self):
        old = self.report(flash=True)
        new = deepcopy(old)
        new['fixed_history'] = dict(fill_input_sha256='fill')
        for i, row in enumerate(new['records'].values()):
            row['engine'].update(cached_tokens=64*i, input_tokens=64*(i+1))
            row['new_tokens'] = 64
            if i < 2:
                row.update(finish='length', first_ms=None)
                row['engine'].update(max_tokens=1, output_tokens=1, reason='length', decode_ms=0)
        self.assertEqual(flash_history.compare(new, new)['total_ms'], 0)
        with self.assertRaisesRegex(ValueError, 'history mode'):
            flash_history.compare(new, old)
        fill = new['records']['fill']
        fill['engine']['cached_tokens'] -= 1
        fill['new_tokens'] += 1
        with self.assertRaisesRegex(ValueError, 'reuse'):
            flash_history.compare(new, new)


class Refill(unittest.TestCase):
    def test_cancelled_refill_is_independent_of_packing(self):
        records = dict(a=dict(retry=dict(ok=True, engine=dict(cached_tokens=0))),
                       b=dict(replay=dict(ok=True, new_tokens=0)),
                       other=dict(replay=dict(ok=True, engine=dict(cached_tokens=0))))
        ledger = {k: (dict(cancelled=int(k == 'a')), True, True) for k in records}
        active = {}
        for k in ('a', 'b'):
            active[k] = dict(id=k, cached_tokens=8, prefilled_tokens=0, output_tokens=0)
            engine = dict(decoding_on_arrival=True, cached_tokens=8, packed_prefill_tokens=0)
            records[k]['review'] = dict(id=k, ok=k == 'b', new_tokens=64, engine=engine)
        a = records['a']['review']
        a.update(error='cancelled')
        a['engine'].update(reason='cancelled', output_tokens=0)
        args = records, ledger, active, 32
        checks, merged = deadline_cancel.evaluate(*args)
        self.assertTrue(all(checks.values()))
        self.assertFalse(merged)
        self.assertFalse(deadline_cancel.evaluate(*args, require_merged=True)[0]['merged'])
        for k in ('a', 'b'):
            records[k]['review']['engine']['packed_prefill_tokens'] = 64
        self.assertTrue(deadline_cancel.evaluate(*args, require_merged=True)[0]['merged'])
        a['engine']['output_tokens'] = 1
        records['a']['retry']['engine']['cached_tokens'] = 8
        checks, _ = deadline_cancel.evaluate(*args)
        self.assertFalse(checks['cancelled'])
        self.assertFalse(checks['discarded'])

    def test_wire_order_and_numeric_max(self):
        rows = [dict(run=key, branch='stable', status='fail', lane=i) for i, key in enumerate(('99', '100'))]
        rows.append(dict(run='101', branch='main', status='fail', lane=2))
        calls = [dict(id=p, function=dict(arguments=refill_probe.compact(dict(pipeline=p))))
                 for p in ('worker', 'web')]
        tools = [dict(name='list_runs', tool_call_id=p, content=refill_probe.compact(dict(pipeline=p, runs=records)))
                 for p, records in [('web', []), ('worker', rows)]]
        body = dict(messages=[{}, dict(tool_calls=calls), *tools, {}])
        ranked = refill_probe.ranked(refill_probe.results(body)['worker'])
        self.assertEqual([r['run'] for r in ranked], ['100', '99'])
        tools[0]['tool_call_id'] = 'worker'
        with self.assertRaises(ValueError):
            refill_probe.results(body)

    def test_typed_tool_arguments(self):
        expected = [['read_report', dict(run='000123', lane=1, logs=False)]]
        for run, verdict in [('000123', 'pass'), (123, 'wrong_answer')]:
            args = refill_probe.compact(dict(run=run, lane=1, logs=False))
            call = dict(id='answer', function=dict(name='read_report', arguments=args))
            actual = quality_gate.assess(dict(finish='tool_calls'), dict(content='', tool_calls=[call]),
                                         dict(tools=[]), expected)
            self.assertEqual(actual, verdict)
