"""Synthetic aggregate counterexamples; no service, model or timing claims."""
import io
import json
from contextlib import redirect_stdout
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import draft_sweep


def bucket(depth, batches, verified, accepted, elapsed_ms, skipped=0):
    return dict(depth=depth, batches=batches, verified=verified, accepted=accepted,
                elapsed_ms=elapsed_ms, skipped=skipped)


def case(**changes):
    return dict(dict(case="text", prompt_sha256="input", output_sha256="output",
                     temperature=0, input_tokens=100, output_tokens=6, max_tokens=8, reason="stop",
                     decode_ms=25), **changes)


class DraftSweepTest(unittest.TestCase):
    def test_bonsai_wider_auto_rounds_are_not_pairs(self):
        # The Bonsai planner can widen adaptive MTP to 4/7. One verified
        # four-guess round made three accepted guesses; one was rejected.
        row = dict(drafted=4, proposed=4, accepted=3, verified_batches=1,
                   verified_rows=5, draft_cost=[bucket(4, 1, 4, 3, 8)])
        old_one = 2*row["verified_batches"]-row["proposed"]
        self.assertEqual(old_one, -2)  # impossible number of rounds
        work = draft_sweep.draft_rounds(row)
        self.assertEqual(work["widths"], [dict(depth=4, batches=1, issued=4,
                                               verified=4, accepted=3, unverified=0,
                                               rejected=1, skipped=0, elapsed_ms=8)])
        self.assertEqual(work["totals"]["outside_recorded_issued"], 0)

    def test_qwen_trimmed_guesses_are_not_rejections(self):
        row = dict(drafted=1, proposed=0, accepted=0, verified_batches=0,
                   verified_rows=0, draft_cost=[bucket(1, 1, 0, 0, 5)])
        work = draft_sweep.draft_rounds(row)
        self.assertEqual(work["totals"]["batches"], 1)
        self.assertEqual(work["totals"]["unverified"], 1)
        self.assertEqual(work["totals"]["rejected"], 0)
        self.assertEqual(work["totals"]["elapsed_ms"], 5)

    def test_flash_terminal_draft_lacks_bucket_observation(self):
        row = dict(drafted=2, proposed=2, accepted=1, verified_batches=1,
                   verified_rows=2, draft_cost=[bucket(1, 1, 1, 1, 5)])
        work = draft_sweep.draft_rounds(row)
        self.assertEqual(work["totals"]["outside_recorded_issued"], 1)
        self.assertEqual(work["totals"]["issued"], 1)
        self.assertEqual(work["totals"]["unverified"], 0)
        self.assertEqual(work["totals"]["rejected"], 0)
        self.assertEqual([b["depth"] for b in work["widths"]], [1])

    def test_lookup_and_buckets_preserve_separate_scopes(self):
        row = dict(drafted=3, proposed=7, accepted=4, lookup_proposed=5,
                   lookup_accepted=3, verified_batches=3, verified_rows=10,
                   draft_cost=[bucket(2, 1, 1, 0, 8, skipped=1), bucket(1, 1, 1, 1, 5)])
        work = draft_sweep.draft_rounds(row)
        self.assertEqual([b["depth"] for b in work["widths"]], [1, 2])
        self.assertEqual(work["totals"], dict(
            batches=2, issued=3, verified=2, accepted=1, unverified=1,
            rejected=1, skipped=1, elapsed_ms=13, outside_recorded_issued=0))
        json.dumps(work, allow_nan=False)

    def test_dflash_copy_path_does_not_count_as_native_width(self):
        # Qwen4's prepared block follows the copied/lookup path even though
        # the guesses came from another model. A native four-guess round
        # and a DFlash seven-guess round must not look like two 5/6 rounds.
        row = dict(drafted=4, proposed=11, accepted=8, lookup_proposed=7,
                   lookup_accepted=5, lookup_batches=1, verified_batches=2,
                   verified_rows=13, draft_cost=[bucket(4, 1, 4, 3, 8)])
        work = draft_sweep.draft_rounds(row)
        self.assertEqual(work["totals"]["issued"], 4)
        self.assertEqual(work["totals"]["outside_recorded_issued"], 0)
        self.assertEqual(work["totals"]["batches"], 1)
        self.assertEqual(work["totals"]["accepted"], 3)
        self.assertEqual(work["totals"]["rejected"], 1)

    def test_stq_parallel_drafts_without_native_buckets(self):
        # STQ counts issued parallel candidates but has its own verification
        # width machinery, not a DraftCost ledger.
        row = dict(drafted=7, proposed=7, accepted=3,
                   verified_batches=1, verified_rows=8)
        self.assertIsNone(draft_sweep.draft_rounds(row))

    def test_cost_gate_can_veto_an_unobserved_width(self):
        work = draft_sweep.draft_rounds(dict(drafted=1, draft_cost=[
            bucket(1, 1, 1, 1, 2), bucket(2, 0, 0, 0, 0, skipped=1)]))
        self.assertEqual(work["widths"][1]["skipped"], 1)
        self.assertEqual(work["widths"][1]["issued"], 0)
        self.assertEqual(work["totals"]["outside_recorded_issued"], 0)

    def test_missing_histogram_is_unknown_not_zero(self):
        self.assertIsNone(draft_sweep.draft_rounds(dict(drafted=4, verified_batches=1, proposed=4)))
        self.assertIsNone(draft_sweep.draft_rounds(dict(drafted=4, draft_cost=[])))
        self.assertIsNone(draft_sweep.draft_rounds(dict(drafted=4, draft_cost=None)))
        work = draft_sweep.draft_rounds(dict(draft_cost=[bucket(1, 1, 1, 0, 1)]))
        self.assertNotIn("outside_recorded_issued", work["totals"])

    def test_impossible_buckets_are_refused(self):
        good = bucket(2, 1, 1, 1, 1)
        cases = [
            [dict(good, depth=0)], [dict(good, batches=True)],
            [dict(good, accepted=2)], [dict(good, verified=3)],
            [dict(good, skipped=-1)], [dict(good, elapsed_ms=float("nan"))],
            [dict(good, elapsed_ms=-1)], [dict(good, batches=0, verified=0, accepted=0)],
            [good, good],
        ]
        for buckets in cases:
            with self.subTest(buckets=buckets), self.assertRaises(ValueError):
                draft_sweep.draft_rounds(dict(draft_cost=buckets))
        with self.assertRaisesRegex(ValueError, "exceed"):
            draft_sweep.draft_rounds(dict(drafted=1, draft_cost=[good]))

    def test_same_output_and_different_output_costs(self):
        current = [case(decode_ms=20)]
        equal = draft_sweep.summarize(current, [case(decode_ms=30)])
        self.assertEqual(equal["speedup"], 1.5)
        self.assertEqual(equal["different_outputs"], [])
        self.assertTrue(equal["output_budget_verified"])
        self.assertEqual(equal["decode_tokens"], 5)
        changed = draft_sweep.summarize(current, [case(decode_ms=30, output_sha256="different")])
        self.assertEqual(changed["timing_ratio"], 1.5)
        self.assertEqual(changed["different_outputs"], ["text"])
        self.assertNotIn("speedup", changed)
        with self.assertRaisesRegex(ValueError, "reference"):
            draft_sweep.summarize(current, [case(output_tokens=7)])
        with self.assertRaisesRegex(ValueError, "budgets"):
            draft_sweep.summarize(current, [case(max_tokens=9)])
        legacy = case(decode_ms=30)
        del legacy["max_tokens"]
        unverified = draft_sweep.summarize(current, [legacy])
        self.assertFalse(unverified["output_budget_verified"])
        self.assertNotIn("speedup", unverified)
        self.assertEqual(unverified["timing_ratio"], 1.5)

    def test_zero_decode_and_missing_interval(self):
        self.assertEqual(draft_sweep.summarize([case(output_tokens=1, decode_ms=None)]),
                         dict(decode_tokens=0, decode_ms=0, decode_tps=None))
        self.assertEqual(draft_sweep.summarize([case(decode_ms=None)]),
                         dict(decode_tokens=5, decode_ms=None, decode_tps=None))
        one = case(case="one", output_tokens=1, decode_ms=None)
        pair = [one, case()]
        self.assertEqual(draft_sweep.summarize(pair)["decode_ms"], 25)
        self.assertNotIn("speedup", draft_sweep.summarize(pair, [one, case(decode_ms=None)]))
        for bad in (0, -1, float("nan"), float("inf"), True, "5"):
            with self.subTest(bad=bad):
                bad_pair = [case(case="other", decode_ms=bad), case()]
                summary = draft_sweep.summarize(bad_pair)
                self.assertIsNone(summary["decode_ms"])
                self.assertIsNone(summary["decode_tps"])
                reference = [case(case="other"), case()]
                self.assertNotIn("speedup", draft_sweep.summarize(reference, bad_pair))
                self.assertNotIn("speedup", draft_sweep.summarize(bad_pair, reference))
        for count in (True, 1.5, -1, "5"):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "output_tokens"):
                draft_sweep.summarize([case(output_tokens=count)])

    def test_run_uses_adapter_row_not_width_heuristic(self):
        class API:
            plan = {"adaptive_mtp": True}
            startup = 0

            def call(self, path, body=None):
                if path == "chat/completions":
                    return dict(id="request", choices=[dict(message=dict(content="fixture"))])
                if path == "requests":
                    return dict(recent=[case(id="request", cached_tokens=0, decode_tps=200,
                                             drafted=4, proposed=4, accepted=3, verified_batches=1,
                                             verified_rows=5, replayed=0, repaired=4,
                                             draft_cost=[bucket(4, 1, 4, 3, 8)])])
                raise AssertionError(path)

        args = SimpleNamespace(prompt_file=[], output=6, options=[], reference=None)
        with patch.object(draft_sweep, "workloads", return_value=[("text", 0, "fixture")]), \
                redirect_stdout(io.StringIO()):
            report = draft_sweep.run(args, API())
        row = report["cases"][0]
        self.assertNotIn("one_draft_steps", row)
        self.assertNotIn("two_draft_steps", row)
        self.assertEqual(row["draft_rounds"]["widths"][0]["depth"], 4)
        self.assertEqual(row["replayed"], 0)
        self.assertEqual(row["repaired"], 4)


if __name__ == "__main__":
    unittest.main()
