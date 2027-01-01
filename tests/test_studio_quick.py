"""First-run Studio trials with the real Bunny scheduler and a CPU-only fixture."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import bunny, studio_bunny as tuning, studio_runtime as native, studio_server


class Session:
    def __init__(self, args):
        self.a = args
        self.started = bunny.clock()
        self.end = self.started + args.seconds
        self.scope = dict(format="bunny-service-v2", limits={k: getattr(args, k) for k in native.LIMITS})

    def plan(self, profile):
        return dict(bunny_profile=profile, bunny_capabilities=dict(lookup=[0, 15]),
                    model_id=native.QWEN, matmul="strict", parallel=1, prefill_window=512,
                    stages=[dict(gpu=0, end=40)], lookup_max=0 if profile == "v2" else 15)

    def measure(self, profile, path):
        turns = bunny.service.read_case(path.read_text(encoding="utf-8"))
        stats = dict(sampled_tokens=30, finish=["stop", "stop"], ttft_ms=50, follow_ms=20,
                     fresh_prefill_tps=1200, prefill_tps=1100, decode_tps=80,
                     total_ms=1000 if profile == "v2" else 900)
        return dict(profile=profile, plan=self.plan(profile), input=bunny.digest(turns), output="same",
                    stats=stats, seconds=2, startup_s=1, turns=[dict(input_tokens=500, reason="stop")])


class QuickTrialTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        ae, weights = root / "ae", root / "model.gguf"
        for path in (ae, weights):
            path.write_bytes(b"fixture")
        self.cards = [dict(gpu=0, pci="02:00.0", sm=89, vram_bytes=8 << 30)]
        cfg = dict(native.defaults({}, self.cards, str(weights)), context=4096)
        self.workspace = tuning.Workspace(root, ae, cfg, self.cards)
        self.observer = tuning.Observer(lambda *args, **kwargs: None)
        mock = patch.object(bunny, "Session", Session)
        mock.start()
        self.addCleanup(mock.stop)

    def test_explicit_first_run_uses_the_verified_recommendation(self):
        w = self.workspace
        host = dict(physical_cores=8, available_bytes=32 << 30)
        args = SimpleNamespace(recommend="balanced", quick_tune=True, recommend_gpu=0,
                               vram_mib=6144, ram_mib=16384, pinned_mib=64, cores=2)
        with (patch.object(native, "inventory", return_value=("fixture +server", self.cards, host)),
              patch.object(studio_server.doctor, "weights_check", return_value=dict(status="ok", model_id=native.QWEN)),
              patch.object(native, "probe_selected", return_value=(self.cards, "bunny-service-v2")),
              patch.object(native, "preview", return_value=dict(model_id=native.QWEN))):
            app = studio_server.Studio(w.ae, w.folder.parent, w.config["weights"])
            app.prefill_recommendation(args)
            app.worker.join(3)
        self.assertEqual(app.task["status"], "done", app.task)
        self.assertTrue(app.task["quick"])
        self.assertEqual(app.task["result"]["config"], app.config)
        self.assertEqual(app.config["gpus"][0]["vram_mib"], 6144)
        self.assertEqual(app.config["cores"], 2)
        self.assertIsNone(app.bunny["trial"])

    def test_quick_crossover_and_explicit_approval(self):
        w = self.workspace
        with patch.object(bunny.search, "probe_path", return_value=w.ae):
            plan = w.execute("trial_plan", dict(quick=True), self.observer, v2=True)
        self.assertTrue(plan["quick"])
        self.assertEqual((plan["seconds"], plan["max_runs"], plan["search"]), (180, 6, "active"))
        self.assertFalse(plan["probe"] or plan["recheck"])
        trial = w.execute("trial", dict(quick=True), self.observer, v2=True)
        self.assertEqual(trial["decision"]["status"], "eligible")
        report = bunny.evidence(w.folder, trial["trial"])
        self.assertEqual(report["scope"]["limits"], {k: w.config[k] for k in native.LIMITS})
        self.assertEqual([r["case"] for r in trial["runs"]], [0, 0, 1, 1, 2, 2])
        self.assertIsNone(w.read()["trial"])
        self.assertEqual(w.read()["trials"][0]["trial"], trial["trial"])
        w.execute("activate", dict(expect=0, trial=trial["trial"]), self.observer, v2=True)
        self.assertEqual(w.read()["trial"], trial["trial"])
        w.execute("rollback", dict(expect=1), self.observer, v2=True)
        self.assertIsNone(w.read()["trial"])

    def test_smaller_grant_and_cancellation_never_promote(self):
        w = self.workspace
        trial = w.execute("trial", dict(quick=True, seconds=45, max_runs=3), self.observer, v2=True)
        self.assertEqual((trial["seconds"], len(trial["runs"])), (45, 2))
        with self.assertRaisesRegex(ValueError, "insufficient evidence"):
            w.execute("activate", dict(expect=0, trial=trial["trial"]), self.observer, v2=True)
        self.observer.emit = lambda message, **event: self.observer.cancel() if "stats" in event else None
        cancelled = w.execute("trial", dict(quick=True), self.observer, v2=True)
        self.assertEqual(cancelled["aborted"], "cancelled")
        self.assertEqual(len(cancelled["runs"]), 1)
        self.assertFalse(w.pointer.exists())

    def test_quick_limits_preserve_the_deployment(self):
        w = self.workspace
        for options in (dict(seconds=181), dict(max_runs=7), dict(quick="yes")):
            with self.assertRaises(native.Error):
                w.execute("trial", {"quick": True, **options}, self.observer, v2=True)
        w.config["goal"] = "decode"
        with self.assertRaisesRegex(native.Error, "均衡"):
            w.execute("trial", dict(quick=True), self.observer, v2=True)
