from unittest import TestCase

from tools.review_frontier import envelope, insertion_context


class ReviewFrontier(TestCase):
    def test_visible_answer_can_be_on_another_replica(self):
        rows = {
            'active': dict(engine=dict(replica=1), start_ms=1, first_ms=4, end_ms=50),
            'finished': dict(engine=dict(replica=0), start_ms=0, first_ms=1, end_ms=10),
            'reading': dict(engine=dict(replica=0), start_ms=0, first_ms=12, end_ms=20),
            'short': dict(engine=dict(replica=0, decoding_on_arrival=False), start_ms=10),
        }
        context = insertion_context(dict(requests=rows, summary={'short': {'short': {}}}))
        self.assertEqual(context['short'], dict(replica=0, visible=1, visible_here=0, decoding_here=False))

    def test_ties_and_skipped_plans(self):
        # The second setup pays off at exactly 3 waves. A slower loader that
        # cannot improve steady state should never appear.
        trials = [dict(label=k, startup_us=start, wave_us=wall) for k, start, wall in
                  (("single", 1, 7), ("pair", 7, 5), ("cold", 9, 5), ("four", 14, 3))]
        self.assertEqual(envelope(trials), [
            dict(label="single", first=1, last=3),
            dict(label="pair", first=3, last=3),
            dict(label="four", first=4, last=None),
        ])
        self.assertEqual(envelope([]), [])


class FrontierReports(TestCase):
    @staticmethod
    def report(*, missing_insertions=False, missing_first=False):
        # Build reports through the existing production analyzer, rather than
        # synthesizing its summary. A missing mixed insertion is an ordinary
        # result when none of the long requests produced visible text.
        from tools import review_batch
        rows = {}
        names = [f'review-{i}' for i in range(6)]
        if not missing_insertions:
            names.extend(review_batch.SHORT)
        for i, name in enumerate(names):
            short = name in review_batch.SHORT
            rows[name] = dict(name=name, id=name, input_sha256=name, output_sha256=name,
                              ok=True, finish='stop', start_ms=20 if short else 0,
                              end_ms=100 + i, first_ms=None if missing_insertions or missing_first else 5,
                              total_ms=100 + i - (20 if short else 0),
                              scheduled_ms=20 if short else 0, p95_gap_ms=2, max_gap_ms=4,
                              engine=dict(id=name, input_tokens=10, output_tokens=8,
                                          end_at_ms=100+i, total_ms=100+i-(20 if short else 0),
                                          decoding_on_arrival=short))
        report = review_batch.analyze(dict(requests=rows,
            totals=dict(input_tokens=10*len(rows), output_tokens=8*len(rows), cached_tokens=0),
            summary=dict(drained=True, balanced=True, delay_after_first_ms=15, json_object=False)))
        report.update(ae={'sha256': 'synthetic-binary'}, plan=dict(model_id='qwen4-35b-a3b', parallel=8),
                      context=16384, startup_s=1, devices=[{'gpu': 0}])
        return report

    def test_missing_insertions_retained_as_failed_not_comparable(self):
        from tools.review_frontier import compare
        good = self.report()
        missing = self.report(missing_insertions=True)
        self.assertFalse(good['summary']['failed'])
        self.assertIn('schedule', missing['summary']['failed'])
        self.assertNotIn('short', missing['summary'])
        for records in ([('good', good), ('missing', missing)],
                        [('missing', missing), ('good', good)]):
            data = compare(records, {'max_ttft_ms': 10})
            failed = next(s for s in data['samples'] if s['label']=='missing')
            self.assertFalse(failed['valid'])
            self.assertIn('incomplete_or_failed', failed['excluded'])
            self.assertIn('max_ttft_ms', failed['excluded'])
            self.assertEqual(data['waves'], [dict(label='good', first=1, last=None)])

    def test_missing_timing_with_limit_is_excluded(self):
        from tools.review_frontier import compare
        failed = self.report(missing_first=True)
        data = compare([('failed', failed)], {'max_ttft_ms': 10})
        self.assertEqual(data['waves'], [])
        self.assertEqual(set(data['samples'][0]['excluded']),
                         {'incomplete_or_failed', 'max_ttft_ms'})

    def test_complete_different_inputs_or_arrivals_still_refused(self):
        from tools.review_frontier import compare
        a, b = self.report(), self.report()
        b['scenario_sha256'] = 'different input'
        with self.assertRaises(ValueError):
            compare([('a', a), ('b', b)], {})
        b = self.report()
        b['summary']['delay_after_first_ms'] = 10
        with self.assertRaises(ValueError):
            compare([('a', a), ('b', b)], {})
        missing = self.report(missing_insertions=True)
        missing['context'] = 8192
        with self.assertRaises(ValueError):
            compare([('a', a), ('missing', missing)], {})

    def test_incomplete_identity_never_replaces_comparison(self):
        from tools.review_frontier import compare
        for change in (lambda r: r['summary'].update(short=None),
                       lambda r: r['summary'].update(short=['config', 'budget']),
                       lambda r: r['summary'].update(short={'config': {}}),
                       lambda r: r['summary'].update(short={'config': {}, 'alien': {}}),
                       lambda r: r['requests']['review-0'].pop('engine'),
                       lambda r: r['requests']['review-0'].update(engine=None),
                       lambda r: r['requests']['review-0']['engine'].update(input_tokens=True),
                       lambda r: r['requests']['review-0']['engine'].update(input_tokens=-1),
                       lambda r: r.pop('scenario_sha256')):
            partial = self.report()
            change(partial)
            data = compare([('partial', partial)], {})
            self.assertFalse(data['samples'][0]['valid'])
            self.assertFalse(data['samples'][0]['workload_identity_complete'])
            self.assertEqual(data['waves'], [])
            a, b = self.report(), self.report()
            b['scenario_sha256'] = 'another signature'
            with self.assertRaises(ValueError):
                compare([('a', a), ('partial', partial), ('b', b)], {})

    def test_complete_failed_records_and_json_object_policy_not_ignored(self):
        from tools.review_frontier import compare
        a, b = self.report(), self.report(missing_first=True)
        b['scenario_sha256'] = 'another signature'
        with self.assertRaises(ValueError):
            compare([('a', a), ('b', b)], {})
        b = self.report()
        b['summary']['json_object'] = True
        with self.assertRaises(ValueError):
            compare([('a', a), ('b', b)], {})
        b['summary'].pop('json_object')
        self.assertEqual(len(compare([('a', a), ('b', b)], {})['waves']), 2)

    def test_missing_optional_gap_is_not_evidence_of_meeting_limit(self):
        from tools.review_frontier import compare
        report = self.report()
        report['summary']['max_gap_ms'] = None
        data = compare([('sample', report)], {'max_gap_ms': 10})
        self.assertTrue(data['samples'][0]['valid'])
        self.assertEqual(data['samples'][0]['excluded'], ['max_gap_ms'])
        self.assertEqual(data['waves'], [])
        self.assertEqual(len(compare([('sample', report)], {})['waves']), 1)

    def test_nonfinite_or_negative_constraint_is_rejected(self):
        from tools.review_frontier import compare
        for bound in (float('nan'), float('inf'), -1, True, '1'):
            with self.assertRaisesRegex(ValueError, 'finite nonnegative limit'):
                compare([('sample', self.report())], {'max_gap_ms': bound})

    def test_empty_wave_has_no_measured_wall(self):
        from tools.review_frontier import compare
        report = self.report()
        report['requests'] = {}
        with self.assertRaisesRegex(ValueError, 'no observed requests'):
            compare([('empty', report)], {})
