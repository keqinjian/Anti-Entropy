"""Studio's measured device rates reach Bunny before it prices a placement."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import bunny, studio_bunny as studio, studio_runtime as native


RATES = [dict(sm=89, copy_gbps=5, device_gbps=900, fp32_tflops=55),
         dict(sm=70, copy_gbps=20, device_gbps=800, fp32_tflops=14)]


class Session:
    """A one-GB upload can run on either link. The engine reports identical answers."""
    def __init__(self, args):
        self.a = args
        self.started = bunny.clock()
        self.end = self.started + args.seconds
        limits = dict(vram_mib=args.vram_mib, helper_vram_mib=args.helper_vram_mib, cores=args.cores)
        self.scope = dict(format="bunny-service-v2", limits=limits, device=dict(sm=89), helper=dict(sm=70))

    def invoke(self, command):
        raise AssertionError("unexpected hardware probe")

    def plan(self, profile):
        owner = 0 if profile == "v2" else 1
        stages = [dict(gpu=i, begin=20*i, end=20*(i+1), cold_bytes=10**9 if owner == i else 0)
                  for i in range(2)]
        return dict(bunny_profile=profile, bunny_capabilities=dict(stream_owner=[1, 2]),
                    model_id=native.QWEN, matmul="strict", parallel=1, prefill_window=512,
                    expert_probe="q6", max_expert_h2d_per_step=10**9, stages=stages)

    def measure(self, profile, path):
        stats = dict(sampled_tokens=50, finish=["stop", "stop"], ttft_ms=300, follow_ms=20,
                     fresh_prefill_tps=1200, prefill_tps=1100, decode_tps=80, total_ms=1000)
        turn = dict(input_tokens=500, reason="stop", prompt_ms=300, expert_prefill_bytes=10**9)
        return dict(profile=profile, plan=self.plan(profile), input=path.name, output="same",
                    stats=stats, seconds=2, startup_s=1, turns=[turn])


class MeasuredTrials(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        ae, weights = root / "ae", root / "model.gguf"
        for path in (ae, weights, bunny.search.probe_path(ae)):
            path.write_bytes(b"fixture")
        cards = [dict(gpu=i, pci=f"0{i}:00.0", sm=r["sm"], vram_bytes=8 << 30)
                 for i, r in enumerate(RATES)]
        cfg = dict(native.defaults({}, cards, str(weights)), pinned_mib=16,
                   gpus=[dict(gpu=0, vram_mib=4096), dict(gpu=1, vram_mib=96)])
        self.workspace = studio.Workspace(root, ae, cfg, cards)
        self.observer = studio.Observer(lambda *args, **kwargs: None)
        for stub in (patch.object(bunny, "Session", Session),
                     patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1,0")):
            stub.start()
            self.addCleanup(stub.stop)

    def trial(self, calibration=None, **data):
        return self.workspace.execute("trial", data, self.observer, v2=True, calibration=calibration)

    def test_reuse_before_ranking_and_keep_history(self):
        for quick in (True, False):
            trial = self.trial(RATES, quick=quick)
            self.assertEqual((trial["calibration_source"], trial["probe_ms"]), ("cache", 0))
            estimate = trial["experiments"][0]["estimates"]["v2:stream_owner=2"]
            self.assertAlmostEqual(estimate["placement"]["saved_ms"], 150)
            self.assertNotEqual(trial["decision"]["status"], "eligible")
            plan = self.workspace.execute("trial_plan", dict(quick=quick), self.observer,
                                          [trial], v2=True, calibration=RATES)
            self.assertEqual(plan["history"]["trial"], trial["trial"])
            self.assertFalse(plan["probe"])
        fixed = self.trial(RATES, search="fixed")
        self.assertNotIn("calibration", fixed)
        self.assertNotIn("experiments", fixed)

    def test_optional_probe_budget_and_device_order(self):
        with patch.object(Session, "invoke", autospec=True,
                          return_value=SimpleNamespace(stdout=bunny.encode(RATES))) as invoke:
            trial = self.trial(RATES[::-1], quick=True)
            self.assertEqual(trial["calibration_source"], "probe")
            self.assertEqual(trial["calibration"], RATES)
            session, command = invoke.call_args.args
            self.assertLess(session.end - session.started, 11)
            self.assertEqual(command[1:], ["88", "16", "q6", "4"])
            short = self.trial(quick=True, seconds=10)
            self.assertEqual(short["calibration_reason"], "time_budget")
            invoke.assert_called_once()
            full = self.trial(seconds=60)
            self.assertEqual(full["calibration_source"], "probe")
            session = invoke.call_args.args[0]
            self.assertAlmostEqual(session.end - session.started, 60, places=9)

    def test_q6_host_rates_do_not_price_iq3(self):
        rows = [dict(row, expert_gbps=[8, 7, 6, 5]) for row in RATES]
        args = SimpleNamespace(search="active", proposal=None, horizon=None, calibration=rows, probe=True)
        report = dict(scope=dict(device=dict(sm=89), helper=dict(sm=70)),
                      baseline=dict(profile="v2"), plans={"v2": dict(expert_probe="iq3")})
        bunny.search.prepare(report, args)
        self.assertEqual(report["calibration"], RATES)
        self.assertIn("expert_gbps", rows[0])

    def test_quick_falls_back_except_on_cancellation(self):
        with patch.object(Session, "invoke", side_effect=RuntimeError("fixture")):
            trial = self.trial(quick=True)
            self.assertEqual(trial["calibration_source"], "fallback")
            self.assertEqual(len(trial["runs"]), 2)
            self.assertEqual(self.trial()["aborted"], "fixture")
        with patch.object(Session, "invoke", side_effect=bunny.BudgetEnd("timeout")):
            self.assertEqual(self.trial(quick=True)["calibration_reason"], "timeout")
        with patch.object(Session, "invoke", side_effect=bunny.BudgetEnd("cancelled")):
            self.assertEqual(self.trial(quick=True)["aborted"], "cancelled")
