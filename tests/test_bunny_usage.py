"""Deployment-local feedback should change sampling priority only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import bunny_usage as usage
from tools.bunny_model import rank
from tools.studio_bunny import Capture, Workspace


def observation(n, tokens):
    return dict(dict.fromkeys(usage.COUNTERS, 0), requests=n, fresh_tokens=tokens*n,
                decode_steps=32*n, prompt_ms=tokens*n/10, model_first_ms=(tokens/10+5)*n, decode_ms=200*n)


class UsageTest(unittest.TestCase):
    def test_verification_windows(self):
        from tools.studio_runtime import operator_env
        old = dict(cold_long=observation(1, 1024))
        self.assertNotIn("verify_two", usage.summary(old))
        a = dict(cold_long=dict(observation(2, 1024), verify_two=2, verify_three=10))
        b = dict(cold_long=dict(observation(3, 1024), verify_two=6, verify_three=18))
        stats = usage.summary(usage.combine(a, usage.delta(b, a)))
        upgraded = usage.summary(usage.combine(old, b))
        self.assertEqual((upgraded["verify_two"], upgraded["verify_three"]), (2, 6))
        self.assertNotIn("AE_BUNNY_DEMAND", operator_env("table", stats))
        env = operator_env("table", dict(stats, enabled=True))
        self.assertEqual(env["AE_BUNNY_DEMAND"], "1024 2 6")

    def test_removing_cpu_prefill_restores_whole_experts_on_the_link(self):
        stage = dict(gpu=0, begin=0, end=40, slots=100, cold_bytes=10**9)
        base = dict(expert_probe="q6", expert_full_bytes=4*10**9, expert_cache_bytes=3*10**9,
                    resident_expert_layers=20, stages=[stage], cpu_gate_slots=4)
        report = dict(plans=dict(base=base, gpu=dict(base, cpu_gate_slots=0)), baseline=dict(profile="base"),
                      goal="complete", calibration=[dict(copy_gbps=5)])
        old = dict(cold_long=observation(1, 1000))
        new = dict(cold_long=dict(observation(2, 1000), expert_cpu_prefill=8, expert_cpu_wire_bytes=5*10**6,
                                  expert_prefill_bytes=10**8, expert_h2d_bytes=10**8))
        fresh = usage.delta(new, old)
        # 8 x 10 MB of weights replace 5 MB of activation traffic at 5 GB/s.
        self.assertAlmostEqual(usage.predict(report, fresh)["predictions"]["gpu"]["saved_ms"], -15)
        combined = usage.combine(old, fresh)
        self.assertAlmostEqual(usage.predict(report, combined)["predictions"]["gpu"]["saved_ms"], -7.5)

    def test_identical_increments_with_different_cached_context(self):
        stage = dict(gpu=0, begin=0, end=40, slots=100, cold_bytes=10**9)
        base = dict(context_per_lane=10000, expert_probe="q6", expert_cache_bytes=10**9,
                    expert_full_bytes=2*10**9, stages=[stage])
        loan = dict(base, stages=[dict(stage, kv_loan_slots=50)])
        report = dict(plans=dict(base=base, loan=loan), baseline=dict(profile="base"),
                      goal="decode", calibration=[dict(copy_gbps=5)])
        def saved(prefix, n):
            turns = dict(observation(n, 100), cached_tokens=prefix*n, expert_h2d_bytes=n*10**9)
            return usage.predict(report, {"follow_short": turns})["predictions"]["loan"]["saved_ms"]
        self.assertAlmostEqual(saved(100, 1), saved(100, 8))
        self.assertGreater(saved(100, 8), saved(9000, 8))

    def test_host_demand_survives_snapshot_and_decay(self):
        old = dict(cold_short=dict(observation(1, 256), expert_demand_bytes=[8, 2, 1, 0, 3]))
        new = dict(cold_short=dict(observation(2, 256), expert_demand_bytes=[9, 2, 1, 5, 3]))
        delta = usage.delta(new, old)
        self.assertEqual(delta["cold_short"][usage.DEMAND], [1, 0, 0, 5, 0])
        self.assertEqual(usage.combine(old, delta)["cold_short"][usage.DEMAND], [9, 2, 1, 5, 3])

    def test_loads_survive_reloads_and_decay_without_counting_legacy_requests(self):
        old = dict(cold_long=observation(400, 8000))
        self.assertNotIn("loads", usage.summary(old))
        first = dict(cold_long=dict(observation(1, 8000), loads=1, load_ms=1300,
                                    initial_first_ms=805, initial_decode_ms=200))
        history = usage.combine(old, usage.delta(first, {}))
        self.assertNotIn("steady_request_ms", usage.summary(history))
        reload = dict(first, follow_short=dict(observation(3, 100), loads=1, load_ms=1100,
                                               initial_first_ms=15, initial_decode_ms=200))
        history = usage.combine(history, usage.delta(reload, first))
        self.assertEqual(usage.delta(reload, reload), {})
        stats = usage.summary(history)
        self.assertEqual((stats["loads"], stats["mean_load_ms"], stats["requests_per_load"]), (2, 1200, 2))
        self.assertEqual((stats["first_request_fraction"], stats["first_request_ms"], stats["steady_request_ms"]),
                         (.5, 610, 215))
        self.assertEqual((stats["first_request_ttft_ms"], stats["steady_ttft_ms"], stats["mean_request_ms"]),
                         (410, 15, 412.5))

    def test_flush_deduplicates_and_respects_deployment(self):
        snapshots = {"cold_long": observation(4, 8000)}
        class Service:
            def call(self, path):
                return dict(observations=dict(snapshots), recent=["sample secret"])

        with TemporaryDirectory() as tmp:
            w = Workspace.__new__(Workspace)
            w.folder = Path(tmp)
            w.usage_path = w.folder / "observations.json"
            service = Service()
            capture = Capture(w, "base")
            self.assertFalse(w.usage_path.exists())
            self.assertEqual(capture.flush(service)["requests"], 4)
            self.assertIsNone(capture.flush(service))
            snapshots.update(cold_long=observation(5, 8000), follow_short=observation(5, 100))
            stats = capture.flush(service)
            self.assertEqual((stats["requests"], stats["mean_fresh"], stats["follow_fraction"]), (10, 4050, .5))
            self.assertNotIn("secret", w.usage_path.read_text())
            self.assertEqual(w.demand("other")["requests"], 0)
            w.learning(False)
            Capture(w, "other").flush(service)
            self.assertEqual(w.demand("other"), dict(enabled=False, requests=0))
            w.learning(True)
            self.assertEqual(w.demand("base"), dict(enabled=True, requests=0))

    def test_separate_first_token_and_incremental_work(self):
        plans = dict(base=dict(prefill_window=1024), wide=dict(prefill_window=4096))
        row = dict(case=0, profile="base", stats=dict(total_ms=250, ttft_ms=50, sampled_tokens=33),
                   turns=[dict(new_tokens=100, prompt_ms=50, decode_ms=200)])
        report = dict(baseline=dict(profile="base"), goal="ttft", plans=plans, runs=[row])
        history = {"follow_short": observation(80, 100)}
        self.assertEqual(usage.predict(report, history), {})
        history["cold_long"] = observation(80, 8000)
        local = usage.predict(report, history)
        self.assertEqual(local["weight"], .5)
        self.assertGreater(local["predictions"]["wide"]["gain"], 0)
        cold = usage.predict(report, dict(cold_long=history["cold_long"]))
        self.assertEqual(local["predictions"]["wide"]["saved_ms"], cold["predictions"]["wide"]["saved_ms"]/2)
        self.assertEqual(usage.predict(dict(report, goal="prefill"), history)["predictions"]["wide"]["gain"], 0)
        first, second = rank(report)["wide"], rank(dict(report, workload=local))["wide"]
        self.assertGreater(second.pop("priority"), first.pop("priority"))
        self.assertEqual(first, second)
