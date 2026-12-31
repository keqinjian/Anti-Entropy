"""Offline Qwen4 helper proposals. No model, server or device probes."""
import unittest

from tools import helper_tune as tune


def plan(last=20):
    return dict(model_id=tune.QWEN, sgemm=True, mtp_max=2, context_per_lane=131072, prefill_window=4096,
                stages=[dict(gpu=2, begin=0, end=40)], prefill_helper=dict(
                    gpu=0, layers=7, following=[dict(gpu=3, begin=7, end=last)]))


READ = dict(input_tokens=103670, cached_tokens=0, prompt_ms=14401, helper_stages_ms=[10639, 13188],
            suffix_stage_ms=10775, handoff_ms=257, handoff_bytes=2222743552, reason="tool_calls")


class HelperTuneTest(unittest.TestCase):
    def test_actual_waves_and_primary_tail(self):
        self.assertEqual(tune.pipeline_ms([9, 18], 4608, 1024, 512), 19)
        p = plan()
        p["prefill_helper"].update(work_prefix=list(range(41)), cut_limits=[6, 20])
        with self.assertRaises(ValueError):
            tune.analyze(dict(plan=p, recent=[READ]))
        p["prefill_helper"]["cut_limits"] = [7, 20]
        relay = dict(READ, prefill_step=2048, relay_tokens=102400,
                     relay_ms=13900, prompt_ms=15800)
        result = tune.analyze(dict(plan=p, recent=[dict(READ, decoding_on_arrival=True), relay]))
        self.assertEqual(result["relay_tokens"], 102400)
        self.assertTrue(result["candidates"])
        for c in result["candidates"]:
            self.assertLessEqual(c["cuts"][0], 7)
            self.assertAlmostEqual(c["estimated_prompt_ms"] + c["estimated_saving_ms"], 15800)

    def test_qsa_handoff_and_saved_preview(self):
        session = dict(plan=plan(), requests=dict(inspect=dict(engine=READ)))
        result = tune.analyze(session, dict(plan(18), peak_pinned_bytes=512 << 20))
        best, alternate = result["candidates"]
        self.assertEqual(result["gpu_order"], [2, 0, 3])
        self.assertEqual(best["args"], ["--prefill-helper", "--prefill-cut", "7", "--prefill-cut", "18"])
        self.assertEqual(best["handoff_bytes"], 1782644736)
        self.assertLess(best["estimated_prompt_ms"], alternate["estimated_prompt_ms"])
        self.assertIn("matched_plan", best)
        self.assertNotIn("matched_plan", alternate)
        with self.assertRaises(ValueError):
            tune.analyze(session, dict(plan(18), prefill_window=2048))

    def test_ignore_cache_hits_and_incomplete_transfers(self):
        recent = [dict(READ, cached_tokens=4096), dict(READ, reason="cancelled"),
                  dict(READ, handoff_bytes=0), dict(READ, helper_stages_ms=[12345])]
        with self.assertRaises(ValueError):
            tune.analyze(dict(plan=plan(), recent=recent))
        balanced = dict(READ, helper_stages_ms=[10645, 10976], suffix_stage_ms=11892, prompt_ms=13154,
                        handoff_ms=226, handoff_bytes=1782644736)
        result = tune.analyze(dict(plan=plan(18), recent=[*recent, balanced]))
        self.assertFalse(result["candidates"])

    def test_partial_window_and_legacy_pair(self):
        self.assertAlmostEqual(tune.pipeline_ms([9, 18], 4608, 1024), 20)
        pair = dict(plan(), prefill_helper=dict(gpu=0, layers=7))
        row = dict(READ, helper_stages_ms=[], prefix_stage_ms=7012)
        self.assertEqual(tune.latest(pair, [row])["helper_stages_ms"], [7012])
        self.assertIsNone(tune.latest(plan(), [row]))


if __name__ == "__main__":
    unittest.main()
