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
