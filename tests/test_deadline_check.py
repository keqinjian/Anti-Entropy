"""Offline pairing of review_batch timing controls."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from tools import deadline_check, review_batch, workflow_bench


class DeadlineSync(TestCase):
    @staticmethod
    def report(offsets, *, duration=100, delay=None, short_start=20, json_object=False):
        rows = {}
        schedule = {f'review-{i}': offset for i, offset in enumerate(offsets)}
        if delay is not None:
            schedule.update({name: short_start for name in review_batch.SHORT})
        for i, (name, offset) in enumerate(schedule.items()):
            short = name in review_batch.SHORT
            end = offset + duration + i
            rows[name] = dict(name=name, id=name,
                              input_sha256=workflow_bench.digest([name, json_object if name == 'config' else False]),
                              output_sha256=workflow_bench.digest(name),
                              ok=True, finish='stop', scheduled_ms=offset,
                              start_ms=offset, end_ms=end, total_ms=end-offset,
                              first_ms=short_start-delay if delay is not None and not short else 5,
                              p95_gap_ms=2, max_gap_ms=4,
                              engine=dict(id=name, input_tokens=10, output_tokens=8,
                                          end_at_ms=end, total_ms=end-offset,
                                          decoding_on_arrival=short))
        summary = dict(drained=True, balanced=True)
        if delay is not None:
            summary.update(delay_after_first_ms=delay, json_object=json_object)
        report = review_batch.analyze(dict(requests=rows, summary=summary,
                                          totals=dict(input_tokens=10*len(rows),
                                                      output_tokens=8*len(rows), cached_tokens=0)))
        report.update(devices=[{'gpu': 0}], gpu=0, context=8192,
                      options=['--parallel', str(len(rows)), '--no-prefix-cache'])
        assert not report['summary']['failed']
        return report

    def check_pair(self, off, on):
        # Exercise the unchanged public report reader with actual analyzer output.
        with TemporaryDirectory() as folder:
            paths = [Path(folder)/f'{i}.json' for i in range(2)]
            for path, run in zip(paths, (off, on)):
                path.write_text(json.dumps(run), encoding='utf-8')
            return deadline_check.check(paths, 'sync')

    def test_same_transcript_different_stagger_is_not_a_control(self):
        off = self.report([0, 50])
        on = self.report([0, 0])
        self.assertEqual(off['scenario_sha256'], on['scenario_sha256'])
        self.assertEqual(off['answers'], on['answers'])
        self.assertEqual(off['options'], on['options'])
        result = self.check_pair(off, on)
        self.assertFalse(result['missed'])  # faster observed wall time
        self.assertFalse(result['paired'])
        self.assertFalse(result['same_schedule'])

    def test_same_policy_different_observed_duration_still_pairs(self):
        off = self.report([0, 30], duration=100)
        on = self.report([0, 30], duration=90)
        result = self.check_pair(off, on)
        self.assertTrue(result['paired'])
        self.assertTrue(result['same_schedule'])
        self.assertFalse(result['missed'])

    def test_mixed_trigger_matches_not_absolute_short_launch(self):
        off = self.report([0]*6, delay=15, short_start=20, duration=100)
        on = self.report([0]*6, delay=15, short_start=22, duration=90)
        self.assertTrue(self.check_pair(off, on)['paired'])
        changed = self.report([0]*6, delay=17, short_start=22, duration=90)
        self.assertFalse(self.check_pair(off, changed)['same_schedule'])
        self.assertFalse(self.check_pair(off, changed)['paired'])
        changed = self.report([0]*6, delay=15, short_start=22, duration=90,
                              json_object=True)
        self.assertFalse(self.check_pair(off, changed)['same_schedule'])
        self.assertFalse(self.check_pair(off, changed)['paired'])
        changed = self.report([0]*6, delay=15, short_start=22, duration=90)
        del changed['summary']['json_object']
        self.assertTrue(self.check_pair(off, changed)['paired'])

    def test_missing_schedule_evidence_cannot_pass(self):
        off = self.report([0, 30])
        on = self.report([0, 30])
        del on['requests']['review-1']['scheduled_ms']
        self.assertFalse(self.check_pair(off, on)['paired'])

    def test_missing_mixed_policy_cannot_be_taken_as_static(self):
        mixed = self.report([0]*6, delay=15, short_start=20)
        del mixed['summary']['delay_after_first_ms']
        self.assertFalse(self.check_pair(mixed, mixed)['same_schedule'])
        mixed = self.report([0]*6, delay=15, short_start=20)
        mixed['summary']['json_object'] = 0
        self.assertFalse(self.check_pair(mixed, mixed)['same_schedule'])
