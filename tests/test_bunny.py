"""Offline checks for the real trial controller. Never starts a model."""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools import bunny


class BunnyTest(unittest.TestCase):
    def test_trial_ordinals_remain_relative_to_parent(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,1,-1,2"}, clear=True):
            env = bunny.benchmark_environment(bunny.visible_ids([1, 0]), 4)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1,3")
            self.assertEqual(env["CUDA_DEVICE_ORDER"], "FASTEST_FIRST")
            with self.assertRaises(ValueError):
                bunny.visible_ids([2])
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            self.assertEqual(bunny.cuda_order(), "PCI_BUS_ID")
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            with self.assertRaises(ValueError):
                bunny.visible_ids([0])

    def test_cli_only_experiments_do_not_leak_to_bunny(self):
        flags = ("AE_TURING_MMA", "AE_TURING_Q5_DP4A", "AE_QWEN_PROMPT_WINDOW", "AE_TEST_EXPECT_TURING",
                 "AE_DFLASH_PIPELINE", "AE_MIXED_TURN", "AE_NEW_EXPERIMENT")
        with patch.dict(os.environ, {**{key: "1" for key in flags}, "AE_BUNNY_OPS": "keep"}):
            env = bunny.benchmark_environment([2, 0], 4)
            self.assertTrue(all(key not in env for key in flags))
            self.assertTrue(all(os.environ[key] == "1" for key in flags))
            self.assertEqual(env["AE_BUNNY_OPS"], "keep")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2,0")
            self.assertEqual(env["OMP_NUM_THREADS"], "4")

    def test_snapshot_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pending.json"
            bunny.write(path, {"case": 0})
            # Windows holds the rename until release. POSIX can replace immediately.
            with path.open("rb") as reader, patch.object(bunny.time, "sleep", lambda _: reader.close()):
                bunny.write(path, {"case": 1})
            self.assertEqual(json.loads(path.read_bytes()), {"case": 1})

    def test_model_and_budget_specific_choices(self):
        args = SimpleNamespace(candidate=None, goal="balanced", max_runs=8)
        anchor = {"ple_h2d_per_step": 2176, "expert_cache_slots": 0}
        session = SimpleNamespace(a=args, scope={"version": "ae +cuda +cublas"}, plan=lambda _: anchor)

        def names():
            return list(bunny.candidates(session, "default")[0])

        self.assertEqual(names(), ["default", "sgemm", "sgemm-mtp1", "sgemm-mtp2"])
        args.goal, args.max_runs = "decode", 6
        self.assertEqual(names(), ["default", "sgemm-mtp1"])
        session.scope["version"] = "ae +cuda"
        args.max_runs = 8
        self.assertEqual(names(), ["default", "mtp1", "mtp2", "large"])
        anchor["ple_h2d_per_step"] = 0
        self.assertEqual(names(), ["default", "large", "medium", "small"])

    def test_single_file_and_mapping_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "one.gguf"
            model.write_bytes(b"stub")
            self.assertEqual(bunny.weights_id(model), bunny.weights_id(model.parent))
        s = object.__new__(bunny.Session)
        s.a = SimpleNamespace(vram_mib=8, pinned_mib=1, ram_mib=32, context=512)
        plan = dict(stages=[{"gpu": 0}], vram_bytes=4 << 20, pinned_bytes=1 << 20,
                    host_weights=11 << 20, ple_mapping_bytes=20 << 20,
                    context_per_lane=512, parallel=1, prefix_cache=False)

        def read():
            return s.records(SimpleNamespace(stderr=json.dumps(plan).encode()))[0]

        self.assertEqual(read(), plan)
        plan["ple_mapping_bytes"] += 1
        with self.assertRaisesRegex(RuntimeError, "budget"):
            read()

    def test_holdouts(self):
        def sample(i, candidate):
            stats = dict(sampled_tokens=128, finish="length", prefill_tps=1100 if candidate else 1000,
                         ttft_ms=900 if candidate else 1000, decode_tps=100)
            return dict(case=i, profile="large" if candidate else "default", input=str(i), output="same", stats=stats)

        rows = [sample(i, p) for i in range(3) for p in (False, True)]
        report = dict(baseline=bunny.START, runs=rows, goal="balanced")
        self.assertEqual(bunny.review(report)["status"], "eligible")
        rows[-1]["stats"]["decode_tps"] = 94
        self.assertEqual(bunny.review(report)["status"], "regressed")
        rows[-1]["output"] = "changed"
        self.assertEqual(bunny.review(report)["status"], "output_changed")
        rows.pop()
        self.assertEqual(bunny.review(report)["status"], "inconclusive")

    def test_activation_rechecks_plan_and_revision(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(bunny, "Session") as ctor:
            a = SimpleNamespace(action="trial", state=Path(folder), goal="decode", case=None, context=2048,
                                max_tokens=128, seconds=60, candidate=["large"], max_runs=6, expect=0)
            session = ctor.return_value
            session.a, session.started, session.scope = a, bunny.clock(), {"test": True}
            session.end = session.started + a.seconds
            session.plan.return_value = {"graph": True}
            session.measure.side_effect = lambda p, path: dict(
                profile=p, plan=session.plan(p), input=path.name, output="same", seconds=.1,
                stats=dict(sampled_tokens=128, finish="length", prefill_tps=1000, ttft_ms=1000,
                           decode_tps=100 if p == "default" else 108))
            with redirect_stderr(io.StringIO()):
                a.max_runs = 2
                short = bunny.execute(a)
                self.assertEqual((short["runs"], short["decision"]["status"]),
                                 (2, "inconclusive"))
                a.max_runs = 6
                result = bunny.execute(a)
            self.assertEqual(result["runs"], 6)
            a.action, a.trial = "activate", result["trial"]
            session.plan.return_value = {"graph": False}
            with self.assertRaisesRegex(ValueError, "plan changed"):
                bunny.execute(a)
            session.plan.return_value = {"graph": True}
            self.assertEqual(bunny.execute(a)["profile"], "large")
            with self.assertRaisesRegex(ValueError, "STALE_REVISION"):
                bunny.execute(a)
            a.action, a.expect, a.trial = "rollback", 1, None
            self.assertEqual(bunny.execute(a)["profile"], "default")
