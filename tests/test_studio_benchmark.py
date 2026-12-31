"""Private Studio benchmark lifecycle, with the engine and weight reads replaced."""
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import benchmark_suite as suite, observation, studio_benchmark as benchmark
from tools import studio_bunny, studio_runtime as native


class StudioBenchmarkTest(unittest.TestCase):
    def setUp(self):
        cfg = native.defaults(dict(physical_cores=4, available_bytes=32 << 30), [], "private/weights")
        cfg.update(port=8123, gpus=[dict(gpu=3, vram_mib=22528), dict(gpu=1, vram_mib=14336)])
        self.plan = dict(model_id=native.QWEN, matmul="strict", kv_format="f32", codec_policy="baseline",
                         parallel=1, context_per_lane=8192, mtp_max=2, lookup_max=7, adaptive_mtp=True,
                         resident_expert_layers=40, prefill_window=1024,
                         stages=[dict(gpu=1, begin=0, end=13), dict(gpu=3, begin=13, end=40)])
        self.app = SimpleNamespace(ae="ae", config=cfg, devices=[], plan=self.plan, emit=Mock(),
                                   service=Mock(), observer=studio_bunny.Observer(Mock()))
        mocks = ExitStack()
        self.addCleanup(mocks.close)
        self.verify = mocks.enter_context(patch.object(suite, "verify_weights"))
        self.engine = mocks.enter_context(patch.object(native, "Service"))
        self.service = self.engine.return_value
        self.service.start.return_value = self.plan.copy()
        self.service.child.poll.return_value = None

    def submit(self, **changes):
        return benchmark.run(self.app, dict(self.app.config, **changes), lambda a, b: a != b)

    def test_admission_rejects_custom_or_stale_preview(self):
        cfg = self.app.config
        self.assertTrue(benchmark.eligible(cfg, self.plan))
        fixed = native.normalize(dict(cfg, inference=dict(model_id=native.QWEN, stage_cuts=[15])))
        self.assertTrue(benchmark.eligible(fixed, self.plan))
        for changes in (dict(goal="decode"), dict(context=4096), dict(max_tokens=127), dict(parallel=2),
                        dict(kv_format="adaptive"), dict(codec_policy="mapped"),
                        dict(inference=dict(model_id=native.QWEN, mtp="0", lookup=0))):
            self.assertFalse(benchmark.eligible(cfg | changes, self.plan))
        for changes in (dict(model_id=native.FLASH), dict(matmul="boost"), dict(bunny_profile="v2"),
                        dict(parallel=2), dict(context_per_lane=4096), dict(variant="iq3_xxs")):
            self.assertFalse(benchmark.eligible(cfg, self.plan | changes))
        with self.assertRaises(native.Error):
            self.submit(port=8888)
        self.verify.assert_not_called()
        self.engine.assert_not_called()

    def prepare_replies(self):
        tasks = suite.tasks()
        self.service.chat.side_effect = [
            dict(request_id="warm", finish_reason="stop"),
            dict(request_id="first", text=tasks[0][1], finish_reason="stop"),
            dict(request_id="second", text="private incorrect answer", finish_reason="length")]
        row = dict(id="first", input_tokens=1069, cached_tokens=0, output_tokens=8, reason="stop",
                   reasoning_effort="off", max_tokens=128, model_first_ms=20.12349,
                   first_visible_ms=25, prompt_ms=20, decode_ms=60.12567, total_ms=81)
        other = dict(row, id="second", reason="length", input_tokens=1953, cached_tokens=9, output_tokens=128)
        self.service.snapshot.return_value = dict(recent=[dict(row, id="warm"), other, row])

    def test_isolated_service_reports_only_fixed_tasks_by_request_id(self):
        self.prepare_replies()
        result = self.submit()
        self.verify.assert_called_once_with("private/weights", self.app.observer.check)
        self.verify.return_value.assert_called_once_with()
        cfg, args = self.engine.call_args.args
        self.assertEqual(cfg, dict(self.app.config, port=0))
        self.assertEqual(args[args.index("--port")+1], "0")
        self.assertEqual(self.app.config["port"], 8123)
        self.assertEqual(self.app.plan, self.plan)
        calls = self.service.chat.call_args_list
        self.assertEqual([c.args[:2] for c in calls], [(suite.WARMUP, 8)] + [(p, 128) for p, _ in suite.tasks()])
        self.assertTrue(all(c.kwargs == dict(temperature=0, reasoning_effort="off") for c in calls))
        self.assertEqual(result["layers"], [27, 13])
        self.assertEqual(result["grants_mib"], [22528, 14336])
        a, b = result["cases"]
        self.assertTrue(a["passed"])
        self.assertFalse(b["passed"])
        self.assertEqual((a["ttft_ms"], a["decode_ms"], b["cached_tokens"]), (20.123, 60.126, 9))
        self.assertNotIn("private", str((result, self.app.emit.call_args_list)))
        observation.check_benchmark(result, [dict(vram_mib=24576), dict(vram_mib=16384)])
        self.service.close.assert_called_once()
        self.app.service.close.assert_not_called()

    def test_unverified_weights_never_start_a_service(self):
        self.verify.side_effect = ValueError("wrong digest")
        with self.assertRaises(ValueError):
            self.submit()
        self.engine.assert_not_called()

    def test_changed_weights_discard_results(self):
        self.prepare_replies()
        self.verify.return_value.side_effect = ValueError("weights changed")
        with self.assertRaises(ValueError):
            self.submit()
        self.service.close.assert_called_once()

    def test_changed_layout_never_runs_prompts(self):
        self.service.start.return_value["prefill_window"] = 512
        with self.assertRaises(native.Error) as error:
            self.submit()
        self.assertEqual(error.exception.code, "layout_mismatch")
        self.service.chat.assert_not_called()
        self.service.close.assert_called_once()

    def test_unrelated_or_ambiguous_ledger_does_not_supply_times(self):
        self.prepare_replies()
        recent = self.service.snapshot.return_value["recent"]
        recent.append(recent[-1])
        with self.assertRaises(native.Error) as error:
            self.submit()
        self.assertEqual(error.exception.code, "benchmark_stats")
        self.service.close.assert_called_once()

    def test_cancel_during_start_only_terminates_temporary_child(self):
        self.service.start.side_effect = self.app.observer.cancel
        with self.assertRaises(native.Error) as error:
            self.submit()
        self.assertEqual(error.exception.code, "cancelled")
        self.service.child.terminate.assert_called_once()
        self.service.close.assert_called_once()
        self.app.service.close.assert_not_called()
