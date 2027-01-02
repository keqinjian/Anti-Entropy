"""Offline, synthetic reports in the formats emitted by preview_bench."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from tools import compare_preview_quality as bench, quality_gate, kv_workflow


def task(name, **changes):
    row = dict(id=name, input_sha256=bench.signature('question'), output_sha256=bench.signature('answer'),
               finish='stop', first_ms=10, total_ms=20, verdict='pass', expected={'n': 0, 'ok': False},
               actual={'n': 0, 'ok': False}, engine=dict(reason='stop', input_tokens=100, output_tokens=10,
                    reasoning_tokens=2, cached_tokens=30))
    row.update(changes)
    return row


def quality(**rows):
    return dict(format='ae.quality.v1', scenario_sha256=bench.signature('scenario'), requests=rows)


class ComparePreviewQuality(unittest.TestCase):
    def test_invalid_usage_and_transport_cannot_count_as_completed_pairs(self):
        baseline = quality(a=task('a'))
        for changes, status in (
                (dict(engine=dict(input_tokens=200, cached_tokens=500)), 'invalid_usage'),
                (dict(engine=dict(output_tokens=4, reasoning_tokens=5)), 'invalid_usage'),
                (dict(engine=dict(output_tokens=-1)), 'invalid_usage'),
                (dict(verdict='transport'), 'error')):
            with self.subTest(changes=changes):
                result = bench.compare([baseline], [quality(a=task('b', **changes))])
                self.assertEqual(result['samples'][1]['completion'], status)
                self.assertFalse(result['pairs'][0]['both_completed'])
                self.assertEqual(result['candidate']['paired_completed_same_output'], [])
        missing = quality(a=task('b', engine=dict(input_tokens=200, cached_tokens=None)))
        self.assertTrue(bench.compare([baseline], [missing])['pairs'][0]['both_completed'])

    def test_anonymous_copy_with_changed_report_metadata_is_not_independent(self):
        left = quality(a=task('a'))
        del left['requests']['a']['id']
        right = dict(deepcopy(left), startup_s=2)
        result = bench.compare([left], [right])
        self.assertEqual(result['pairs'], [])
        self.assertEqual([s['pair_status'] for s in result['samples']], ['duplicate_across_sides'] * 2)
        self.assertEqual(bench.compare([left, right], [])['baseline']['excluded_duplicates'], 1)
        right['requests']['a']['total_ms'] += 1
        self.assertTrue(bench.compare([left], [right])['pairs'][0]['both_completed'])

    def test_completed_wrong_answers_are_not_filtered_and_outputs_are_marked(self):
        left = quality(a=task('a0'), b=task('b0'), c=task('c0'))
        right = quality(a=task('a1', actual={'n': False, 'ok': False}, verdict='wrong_answer',
                               output_sha256=bench.signature('different')),
                        b=task('b1', finish='length', verdict='truncated', actual=None,
                               engine=dict(reason='length', output_tokens=2)),
                        c=task('c1'))
        result = bench.compare([left], [right])
        pair = {p['problem']: p for p in result['pairs']}
        self.assertEqual(pair['a']['output'], 'changed')
        self.assertTrue(pair['a']['both_completed'])
        self.assertFalse(pair['b']['both_completed'])
        all_right, = result['candidate']['all_samples']
        self.assertEqual(all_right['samples'], 3)
        self.assertEqual(all_right['completion'], {'completed': 2, 'truncated': 1})
        self.assertEqual(all_right['fields']['correct'], 3)
        self.assertEqual(all_right['fields']['total'], 6)
        self.assertEqual(all_right['strict_json']['rate_all'], 2/3)
        self.assertEqual(all_right['strict_structure']['rate_all'], 1/3)
        self.assertEqual(all_right['passed']['rate_all'], 1/3)
        self.assertEqual(all_right['metrics']['output_tokens'], dict(observed=3, missing=0, sum=22))
        self.assertEqual(all_right['metrics']['input_tokens'], dict(observed=2, missing=1, sum=200))
        complete, = result['candidate']['paired_completed']
        self.assertEqual(complete['samples'], 2)
        same, = result['candidate']['paired_completed_same_output']
        self.assertEqual(same['samples'], 1)

    def test_failed_suite_ledger_is_retained_but_not_completed_pair_evidence(self):
        left = quality(a=task('a'))
        right = quality(a=task('b'))
        right['summary'] = dict(drained=True, balanced=True)
        for failed in ('drained', 'balanced'):
            with self.subTest(failed=failed):
                left['summary'] = dict(drained=True, balanced=True)
                left['summary'][failed] = False
                result = bench.compare([left], [right])
                self.assertEqual([r['ledger'] for r in result['reports']], ['failed', 'verified'])
                self.assertEqual(result['baseline']['all_samples'][0]['completion'], {'completed': 1})
                self.assertEqual(result['pairs'][0]['output'], 'same')
                self.assertFalse(result['pairs'][0]['both_completed'])
                self.assertEqual(result['baseline']['paired_completed'], [])
                self.assertEqual(result['candidate']['paired_completed_same_output'], [])
        del left['summary']
        result = bench.compare([left], [right])
        self.assertEqual(result['reports'][0]['ledger'], 'unknown')
        self.assertTrue(result['pairs'][0]['both_completed'])

    def test_duplicate_request_cannot_hide_failed_suite_ledger_by_file_order(self):
        clean = quality(a=task('a'))
        clean['summary'] = dict(drained=True, balanced=True)
        failed = deepcopy(clean)
        failed['summary']['balanced'] = False
        right = quality(a=task('b'))
        for left in ([clean, failed], [failed, clean]):
            result = bench.compare(left, [right])
            self.assertEqual(result['baseline']['excluded_duplicates'], 1)
            self.assertEqual(result['samples'][0]['ledger'], 'failed')
            self.assertFalse(result['pairs'][0]['both_completed'])
            self.assertEqual(result['baseline']['paired_completed'], [])
            self.assertEqual(result['candidate']['paired_completed_same_output'], [])

    def test_exact_scenario_and_input_identity(self):
        a = quality(a=task('a'), b=task('b'), c=task('c'))
        b = quality(a=task('d', input_sha256=bench.signature('changed history')),
                    b=task('e', input_sha256=None), d=task('f'))
        other = quality(c=task('g'))
        other['scenario_sha256'] = bench.signature('other scenario')
        result = bench.compare([a], [b, other])
        self.assertEqual(result['pairs'], [])
        self.assertEqual([r['pair_status'] for r in result['samples']].count('invalid_identity'), 1)
        self.assertEqual(len(result['candidate']['all_samples']), 2)

    def test_duplicate_file_and_repeated_attempts_do_not_form_arbitrary_pairs(self):
        left = quality(a=task('a'))
        repeat = quality(a=task('b'))
        right = quality(a=task('c'))
        result = bench.compare([left, deepcopy(left), repeat], [right])
        self.assertEqual(result['pairs'], [])
        self.assertEqual(result['baseline']['supplied'], 3)
        self.assertEqual(result['baseline']['excluded_duplicates'], 1)
        self.assertEqual(result['baseline']['all_samples'][0]['samples'], 2)
        self.assertEqual([r['pair_status'] for r in result['samples']],
                         ['ambiguous_repeat', 'duplicate_sample', 'ambiguous_repeat', 'ambiguous_repeat'])
        self.assertEqual(bench.compare([left], [deepcopy(left)])['pairs'], [])
        for r in left['requests'].values():
            del r['id']
        result = bench.compare([left], [deepcopy(left)])
        self.assertEqual([r['pair_status'] for r in result['samples']], ['duplicate_across_sides']*2)

    def test_missing_usage_empty_error_and_invalid_records_are_retained(self):
        left = quality(empty=task('a', first_ms=None, verdict='empty_or_unexpected_tool'),
                       missing=task('b', engine={}),
                       failed=task('c', error='ledger_mismatch', verdict='transport'),
                       invalid=None,
                       unknown=task('d', output_sha256=None))
        right = quality(unknown=task('e'))
        result = bench.compare([left, None], [right])
        all_left, = result['baseline']['all_samples']
        self.assertEqual(all_left['completion'],
                         dict(no_visible_output=1, completed=2, error=1, invalid_record=1))
        self.assertEqual(all_left['metrics']['output_tokens'], dict(observed=3, missing=2, sum=30))
        self.assertEqual(all_left['strict_structure']['applicable'], 5)
        self.assertEqual(all_left['strict_structure']['rate_all'], 2/5)
        self.assertEqual(result['reports'][1]['status'], 'invalid_report')
        self.assertEqual(result['pairs'][0]['output'], 'unknown')

    def test_speed_select_fence_diagnostic_and_open_reviews(self):
        select = task('s', grade='invalid_json', grade_with_fence='pass', fenced=True,
                      fields={'a': True, 'b': False})
        review = task('r')
        report = dict(scenario=bench.signature('review suite'), records=dict(review1=review, select=select))
        result = bench.compare([report], [])
        all_left, = result['baseline']['all_samples']
        self.assertEqual(all_left['strict_structure']['applicable'], 1)
        self.assertEqual(all_left['strict_structure']['rate_all'], 0)
        self.assertEqual(all_left['fields'], dict(correct=1, total=2, observed=1, missing=0,
                                                  fence_allowed=1, rate=.5))

    def test_conflicting_request_ids_keep_both_outcomes(self):
        a = quality(a=task('same'))
        b = quality(a=task('same', error='transport_error'))
        c = quality(a=task('other'))
        result = bench.compare([a, b], [c])
        self.assertEqual(result['pairs'], [])
        self.assertEqual([r['pair_status'] for r in result['samples'][:2]], ['conflicting_attempt_id']*2)
        self.assertEqual(result['baseline']['excluded_duplicates'], 0)
        self.assertEqual(result['baseline']['all_samples'][0]['completion'], dict(completed=1, error=1))

    def test_parallel_calls_use_the_grader_order_insensitive_contract(self):
        calls = [['one', {'n': 0}], ['two', {'ok': False}]]
        a = task('a', expected=calls, actual=list(reversed(calls)), finish='tool_calls',
                 engine=dict(reason='tool_calls'))
        result = bench.compare([quality(a=a)], [])
        self.assertEqual(result['samples'][0]['fields']['correct'], 2)

    def test_unknown_scenarios_remain_separate(self):
        a = quality(a=task('a'))
        b = quality(a=task('b'))
        for report in (a, b):
            del report['scenario_sha256']
        result = bench.compare([a, b], [])
        self.assertEqual([c['unproven_report'] for c in result['baseline']['all_samples']], [1, 2])
        self.assertEqual([r['pair_status'] for r in result['samples']], ['invalid_identity']*2)

    def test_cold_and_resident_speed_reports_never_pair_or_pool(self):
        cold = dict(scenario=bench.signature('scenario'), round=1, load_phase='new',
                    records=dict(review1=task('cold')))
        warm = dict(cold, round=2, load_phase='resident', records=dict(review1=task('warm')))
        result = bench.compare([cold, warm], [dict(warm, records=dict(review1=task('warm2')))])
        self.assertEqual(len(result['baseline']['all_samples']), 2)
        self.assertEqual(result['pairs'][0]['phase'], 'resident')
        self.assertEqual(result['pairs'][0]['baseline_report'], 2)

    def test_real_graders_distinguish_fenced_diagnostic_and_typed_hits(self):
        base = task('base')
        body = {'messages': []}
        quality_gate.grade(base, {'content': '{"n":false,"ok":false}'}, body, base['expected'])
        self.assertEqual(base['verdict'], 'wrong_answer')
        scored = bench.sample(base, 'quality', 'code/retries')
        self.assertEqual(scored['fields']['correct'], 1)
        self.assertTrue(scored['strict_json'])
        self.assertFalse(scored['strict_structure'])

        select = task('select')
        kv_workflow.grade(select, {'content': '```json\n{"n":0,"ok":false}\n```'}, body, select['expected'])
        scored = bench.sample(select, 'speed', 'select')
        self.assertEqual(scored['fields']['correct'], 2)
        self.assertEqual(scored['fields']['basis'], 'fence_allowed')
        self.assertFalse(scored['strict_json'])

    def test_invalid_json_and_nonfinite_metrics_are_not_silently_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample.json'
            path.write_text('{"x":1,"x":2}', encoding='utf-8')
            self.assertIsNone(bench.read(path))
        report = quality(a=task('a', total_ms=float('inf')))
        result = bench.compare([report], [])
        self.assertEqual(result['reports'][0]['status'], 'invalid_report')
        report = quality(a=task('a', total_ms=-1, engine=dict(input_tokens=True, output_tokens=0)))
        result = bench.compare([report], [])
        all_left, = result['baseline']['all_samples']
        self.assertEqual(all_left['metrics']['total_ms']['sum'], None)
        self.assertEqual(all_left['metrics']['input_tokens']['sum'], None)
        self.assertEqual(all_left['metrics']['output_tokens']['sum'], 0)
        json.dumps(result, allow_nan=False)
