"""Draft recurrence, cost conservation and holdout isolation."""
import unittest

from tools import bunny_draft as draft


def turn(widths, lookup_ms=5, skipped=0):
    costs = [dict(depth=i, batches=n, elapsed_ms=n*(5+2*i), accepted=hits, skipped=skipped if i == 2 else 0)
             for i, (n, hits) in enumerate(widths, 1)]
    return dict(answer="digest", reason="stop", draft_cost=costs,
                verified_batches=sum(c["batches"] for c in costs) + 1,
                decode_ms=sum(c["elapsed_ms"] for c in costs) + lookup_ms,
                output_tokens=2 + sum(c["batches"] + c["accepted"] for c in costs))


def pilot():
    return turn([(4, 2), (6, 8)]), turn([(8, 5), (3, 4)], skipped=3)


def run(i, name, sample):
    return dict(profile=name, case=i, turns=[sample], input=str(i), output="signature",
                stats=dict(sampled_tokens=sample["output_tokens"], finish=["stop"]))


class DraftTest(unittest.TestCase):
    def test_one_more_round_costs_more_than_the_width_saves(self):
        a, b = pilot()
        cost = draft.audit([a], [b])
        self.assertAlmostEqual(cost["round_ms"], 8.2)
        self.assertAlmostEqual(cost["mix_ms"], -7.2)
        self.assertAlmostEqual(cost["residual_ms"], 0)
        self.assertEqual(cost["verified_batches"], 11)
        projected = draft.forecast([a, a], [a], [b])
        self.assertEqual(projected["steps"], 42)
        self.assertAlmostEqual(projected["expected_batches"], 22)
        self.assertAlmostEqual(projected["expected_ms"], 176)
        self.assertGreater(projected["lost_hits_per_cut"], projected["break_even_hits_per_cut"])
        self.assertLess(projected["gain"], 0)
        self.assertEqual(projected["signal"], "uncertain")

    def test_three_depths_and_unchanged_policy(self):
        a = turn([(2, 1), (4, 4), (4, 7)])
        b = turn([(4, 2), (5, 6), (2, 3)], skipped=2)
        self.assertAlmostEqual(draft.forecast([a], [a], [b])["expected_ms"], b["decode_ms"])
        self.assertEqual(draft.forecast([b], [a], [a]), None)
        self.assertEqual(draft.forecast([a], [a], [a])["signal"], "inactive")

    def test_only_matched_pilot_can_inform_forecast(self):
        a, b = pilot()
        profiles = dict(A=dict(adaptive_mtp=True), B=dict(adaptive_mtp=True, mtp_cost=True))
        trial = dict(plans=profiles, runs=[run(0, "A", a), run(0, "B", b), run(1, "A", a)])
        early = draft.investigate(trial)
        self.assertIsNone(early["observed"])
        trial["runs"].append(run(1, "B", dict(b, decode_ms=222)))
        late = draft.investigate(trial)
        self.assertEqual(late["forecast"], early["forecast"])
        self.assertEqual(late["observed"]["candidate_ms"], 222)
        profiles["B"]["lookup_max"] = 15
        self.assertIsNone(draft.investigate(trial))
        self.assertIsNone(draft.audit([a], [dict(b, answer="changed")]))
