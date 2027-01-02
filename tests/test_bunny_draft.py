"""Draft recurrence, cost conservation and holdout isolation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import bunny_draft as draft


def turn(widths, lookup_ms=5, skipped=0):
    costs = [dict(depth=i, batches=n, elapsed_ms=n*(5+2*i), verified=i*n, accepted=hits, skipped=skipped if i == 2 else 0)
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

    def test_width_coverage_and_cost_conservation(self):
        # Baseline: ten issued batches at two observed depths (mean 8.2 ms).
        # An explicit zero-batch baseline bucket does not establish coverage.
        # Candidate veto-only buckets do not add issued batches either.
        baseline = turn([(4, 2), (6, 8)])
        cases = (
            ("overlap", [(7, 4), (3, 6)], [], 0, 0., -6., 6.),
            ("partial", [(4, 3), (3, 2), (3, 5)], [3], 3, 0., -2.4, 14.4),
            ("new", [(0, 0), (0, 0), (8, 12)], [3], 8, -16.4, 0., 28.4),
        )
        for name, widths, depths, count, rounds, mix, residual in cases:
            with self.subTest(name=name):
                candidate = turn(widths, lookup_ms=11)
                candidate["draft_cost"].append(dict(depth=4, batches=0, verified=0,
                                                     accepted=0, skipped=3, elapsed_ms=0))
                before = dict(baseline, draft_cost=baseline["draft_cost"] + [
                    dict(depth=3, batches=0, verified=0, accepted=0, skipped=0, elapsed_ms=0)])
                report = draft.audit([before], [candidate])
                self.assertEqual(report["uncovered_draft_depths"], depths)
                self.assertEqual(report["uncovered_draft_batches"], count)
                self.assertAlmostEqual(report["uncovered_draft_batch_share"], count/sum(n for n, _ in widths))
                self.assertAlmostEqual(report["round_ms"], rounds)
                self.assertAlmostEqual(report["mix_ms"], mix)
                self.assertAlmostEqual(report["residual_ms"], residual)
                self.assertAlmostEqual(sum(report[k] for k in ("round_ms", "mix_ms", "residual_ms")),
                                       candidate["decode_ms"] - before["decode_ms"])

    def test_zero_batches_are_not_width_measurements(self):
        a, b = pilot()
        # Equal answer/length is not sufficient if either run has no recorded
        # draft timing (for example a non-speculative fallback).
        empty = dict(a, verified_batches=0, draft_cost=[])
        self.assertIsNone(draft.audit([empty], [b]))
        self.assertIsNone(draft.audit([a], [empty]))
        self.assertIsNone(draft.audit([empty], [empty]))
        self.assertIsNone(draft.forecast([a], [empty], [b]))

    def test_fully_trimmed_guesses_and_cross_turn_coverage(self):
        # Issued width is still billed when none of its guesses were sent
        # to verification; do not treat candidate rows as batch counts.
        a = turn([(4, 0)])
        b = turn([(0, 0), (4, 0)])
        a["verified_batches"] = b["verified_batches"] = 0
        for t in (a, b):
            t["output_tokens"] = 5  # Four single-token fallbacks after prefill.
            for bucket in t["draft_cost"]:
                bucket["verified"] = 0
        report = draft.audit([a], [b])
        self.assertEqual(report["uncovered_draft_depths"], [2])
        self.assertEqual(report["uncovered_draft_batches"], 4)
        self.assertEqual(report["uncovered_draft_batch_share"], 1.)
        # Support is derived across the whole paired sample, not each turn.
        report = draft.audit([a, b], [b, a])
        self.assertEqual(report["uncovered_draft_depths"], [])
        self.assertEqual(report["uncovered_draft_batch_share"], 0.)

    def test_offline_archive_cli_reports_pilot_and_holdout_coverage(self):
        a, b = pilot()
        holdout = turn([(0, 0), (0, 0), (8, 12)])
        archive = dict(auto=[run(0, "A", a), run(1, "A", a)],
                       cost=[run(0, "B", b), run(1, "B", holdout)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text(json.dumps(archive), encoding="utf-8")
            script = Path(draft.__file__)
            result = json.loads(subprocess.check_output([sys.executable, str(script), str(path)]))["result"]
        self.assertEqual(result["pilot"]["uncovered_draft_batches"], 0)
        self.assertEqual(result["observed"]["uncovered_draft_batch_share"], 1.)
        self.assertEqual(result["observed"]["uncovered_draft_depths"], [3])
        self.assertEqual(result["forecast"], draft.forecast([a], [a], [b]))
