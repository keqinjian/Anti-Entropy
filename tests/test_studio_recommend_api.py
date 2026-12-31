"""Exercise the Studio task boundary with an offline native planner."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools import studio_runtime as native, studio_server


class RecommendApiTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        ae, model = root / "ae", root / "model.gguf"
        ae.touch()
        model.touch()
        # The synthetic model has no tensors. Exercise that boundary separately.
        metadata = patch.object(studio_server.doctor, "weights_check", return_value={"status": "ok"})
        self.check = metadata.start()
        self.addCleanup(metadata.stop)
        self.card = dict(gpu=1, pci="01:00.0", name="fixture", sm=89, vram_bytes=16 << 30)
        host = dict(physical_cores=8, available_bytes=32 << 30)
        with patch.object(native, "inventory", return_value=("fixture +server", [self.card], host)):
            self.app = studio_server.Studio(ae, root, str(model))

    def submit(self, action, **payload):
        self.app.submit(dict(action=action, **payload))
        self.app.worker.join(2)
        self.assertFalse(self.app.worker.is_alive())
        return self.app.task

    def test_incompatible_weight_stops_before_gpu_probe(self):
        self.check.return_value = dict(status="blocked", message="wrong PLE layout")
        with patch.object(native, "probe_selected") as probe:
            task = self.submit("recommend", config=self.app.config)
        self.assertEqual((task["code"], task["message"]), ("invalid_weights", "wrong PLE layout"))
        self.check.assert_called_once_with(Path(self.app.config["weights"]), require_qwen4=True)
        probe.assert_not_called()

    def test_public_projection_excludes_private_identity_and_draft(self):
        cfg = dict(self.app.config, weights="", cores=4)
        profile = dict(source="local", gpus=[1], cores=4, measured_unix=12345,
                       rows=[dict(gpu=0, sm=89, device_gbps=440, fp32_tflops=21.557, pci="private")])
        with patch.object(self.app.calibration, "measure", return_value=profile):
            self.assertEqual(self.submit("calibrate", config=cfg)["status"], "done")
        state = self.app.snapshot()
        entry = state["observations"]["hardware"]
        self.assertEqual(entry["report"]["gpus"], [dict(name="NVIDIA GPU", sm=89, vram_mib=16384,
                         fp32_tflops=21.56, device_gbps=440, copy_gbps=None, mapped_gbps=None)])
        for private in ("private", "01:00.0", "12345", "fixture", "weights", "csrf", "port"):
            self.assertNotIn(private, entry["raw"])
        self.assertFalse(state["community"]["enabled"])

    def test_measurement_is_weight_independent_and_does_not_replace_deployment(self):
        app = self.app
        empty = dict(app.config, weights="", cores=4)
        result = dict(source="local", gpus=[1], rows=[dict(gpu=1, sm=89)])
        approved = app.config
        with patch.object(app.calibration, "measure", return_value=result) as measure:
            self.assertEqual(self.submit("calibrate", config=empty)["result"], result)
            self.assertEqual(app.snapshot()["hardware"], result)
            self.assertIs(app.config, approved)
            self.check.assert_not_called()
            app.service = Mock()
            app.service.child.poll.return_value = None
            app.service.call.return_value = dict(status="busy")
            self.assertEqual(self.submit("calibrate", config=empty)["code"], "model_loaded")
            measure.assert_called_once()

    def test_candidates_are_native_previews_and_cannot_replace_a_deployment(self):
        live = dict(self.card, free_bytes=10 << 30)
        plan = dict(model_id=native.QWEN, matmul="strict", parallel=1, kv_format="f32",
                    mtp_max=0, lookup_max=0, adaptive_mtp=False, prefill_window=512,
                    stages=[dict(gpu=1, bytes=7 << 30)], vram_bytes=7 << 30, internal="omit")
        short = native.Error("engine_error", "VRAM short by 256 bytes (need 1024, available 768)")
        response = Mock(stderr=json.dumps(plan))
        cfg = dict(self.app.config, port=7890)
        with patch.object(native, "probe_selected", return_value=([self.card], "--kv-format f32")) as probe, \
                patch.object(native, "run", side_effect=[response, response, short, response]) as run, \
                patch.object(native, "Service") as service:
            self.assertEqual(self.submit("plan", config=self.app.config)["status"], "done")
            before = self.app.snapshot()
            self.assertTrue(before["capabilities"]["recommend"])
            probe.reset_mock()
            probe.return_value = [live], "--kv-format f32"
            run.reset_mock()
            result = self.submit("recommend", config=cfg)
            self.assertEqual(result["status"], "done", result)
            probe.assert_called_once()
            self.assertEqual(run.call_count, 3)
            for call in run.call_args_list:
                args = call.args[0]
                self.assertEqual(args[-1], "--plan")
                self.assertEqual(args[args.index("--port") + 1], "7890")
            self.assertEqual(result["result"]["config"], cfg)
            rows = result["result"]["recommendations"]
            self.assertEqual([r["kind"] for r in rows], ["balanced", "fast", "economy"])
            self.assertEqual([r["ok"] for r in rows], [True, False, True])
            self.assertEqual(rows[0]["config"]["gpus"], [dict(gpu=1, vram_mib=9 * 1024)])
            self.assertEqual(rows[0]["plan"]["stages"], plan["stages"])
            self.assertNotIn("internal", rows[0]["plan"])
            self.assertIsNone(rows[1]["config"])
            self.assertEqual(rows[1]["error"]["code"], "budget_shortfall")
            after = self.app.snapshot()
            for key in before.keys() - {"task"}:
                self.assertEqual(after[key], before[key], key)
            self.assertEqual(self.submit("start", config=rows[0]["config"])["code"], "preview_required")
            service.assert_not_called()

    def test_unavailable_and_replaced_cards_do_not_reach_planner(self):
        cfg = self.app.config
        with patch.object(native, "run") as run, patch.object(native, "probe_selected") as probe:
            probe.return_value = [dict(self.card, free_bytes=1 << 30)], ""
            result = self.submit("recommend", config=cfg)
            rows = result["result"]["recommendations"]
            self.assertEqual([r["error"]["code"] for r in rows], ["unavailable"] * 3)
            probe.return_value = [dict(self.card, name="replacement")], ""
            self.assertEqual(self.submit("recommend", config=cfg)["code"], "device_changed")
            run.assert_not_called()

    def test_generic_baseline_cannot_recommend_an_unrelated_model(self):
        with patch.object(native, "probe_selected", return_value=([self.card], "")), \
                patch.object(native, "preview", return_value=dict(model_id=native.BONSAI27)):
            task = self.submit("recommend", config=self.app.config)
            rows = task["result"]["recommendations"]
            self.assertEqual(rows[0]["error"]["code"], "unsupported_model")
            self.assertFalse(any(r["ok"] for r in rows))
            self.assertIsNone(self.app.plan)

    def test_stop_and_unload_can_be_bound_to_the_displayed_instance(self):
        svc = self.app.service = Mock(incarnation="new", capture=None)
        svc.child.poll.return_value = None
        svc.snapshot.side_effect = ConnectionRefusedError()
        self.assertEqual(self.app.snapshot()["service"]["incarnation"], "new")
        for action in ("stop", "unload"):
            self.assertEqual(self.submit(action, incarnation="old")["code"], "stale_service")
        svc.control.assert_not_called()
        svc.close.assert_not_called()
        self.assertEqual(self.submit("unload", incarnation="new")["status"], "done")
        svc.control.assert_called_once_with("unload")
        self.assertEqual(self.submit("stop")["status"], "done")
        svc.close.assert_called_once()

    def cli(self, *options):
        argv = ["studio_server.py", "--ae", str(self.app.ae), "--state", str(self.app.root),
                "--weights", self.app.config["weights"], *options]
        cards = [dict(self.card, gpu=0), dict(self.card, pci="02:00.0", vram_bytes=24 << 30)]
        with patch("sys.argv", argv), patch.object(studio_server, "Server") as server, \
                patch.object(native, "inventory", return_value=("fixture +server", cards, self.app.host)), \
                patch.object(native, "Service") as service, redirect_stdout(io.StringIO()):
            studio_server.main()
            service.assert_not_called()
            return server.return_value.app.snapshot()

    def test_cli_fills_selected_card_and_exposes_verified_controls_without_approving_start(self):
        live = dict(self.card, gpu=0, free_bytes=15 << 30)
        base = dict(model_id=native.QWEN, parallel=1, stages=[dict(gpu=0, bytes=12 << 30)], vram_bytes=12 << 30,
                    codec_policy="baseline", sgemm=True, flash_fused_fp32=False, expert_cache_slots=256,
                    elastic_slots=0, mapped_expert_bytes=0, ssd_backing_bytes=0, cpu_gate_slots=0, cpu_gate_workers=0,
                    adaptive_mtp=False, mtp_max=2, lookup_max=0)
        fast = dict(base, codec_policy="mapped", mapped_expert_bytes=15 << 30, graph=True,
                    cpu_gate_slots=4, cpu_gate_workers=7)
        with patch.object(native, "probe_selected", return_value=([live], "--kv-format f32")) as probe, \
                patch.object(native, "preview", side_effect=[base, fast]) as preview:
            state = self.cli("--recommend", "fast", "--recommend-gpu", "0", "--vram-mib", "15360",
                             "--cores", "8", "--ram-mib", "20480", "--pinned-mib", "18432")
        probe.assert_called_once()
        self.assertEqual(preview.call_count, 2)  # Mapped layout plus its control only.
        self.assertEqual(state["config"]["gpus"], [dict(gpu=0, vram_mib=14 * 1024)])
        self.assertEqual(state["config"]["inference"]["cpu_experts"], 4)
        self.assertEqual(state["capabilities"]["model_id"], native.QWEN)
        self.assertTrue(state["capabilities"]["cpu_gate_option"])
        self.assertIn("mapped", state["capabilities"]["codec_policies"])
        self.assertIn("速度优先", state["diagnostics"][0]["message"])
        self.assertIsNone(state["plan"])
        self.assertIsNone(state["task"])
        self.assertFalse(list(self.app.root.glob("*/active.json")))

    def test_cli_defaults_remain_manual_after_rejected_preview(self):
        with patch.object(native, "probe_selected", return_value=([dict(self.card, gpu=0)], "")), \
                patch.object(native, "preview", side_effect=native.Error("engine_error", "fixture")) as preview:
            state = self.cli("--recommend", "economy", "--recommend-gpu", "0", "--cores", "2")
            preview.assert_called_once()
            self.assertEqual(state["config"]["gpus"], [dict(gpu=0, vram_mib=14 * 1024)])
            self.assertEqual(state["config"]["cores"], 2)
            self.assertFalse(state["config"]["inference"])
            self.assertIn("fixture", state["diagnostics"][0]["message"])
            self.cli()
            preview.assert_called_once()

    def test_cli_requires_explicit_weights_and_recommendation(self):
        with patch.object(studio_server, "serve") as serve, redirect_stderr(io.StringIO()):
            for options in (["--recommend", "fast"], ["--cores", "4"],
                            ["--weights", "x", "--recommend", "fast", "--recommend-gpu", "-1"]):
                with patch("sys.argv", ["studio_server.py", *options]), self.assertRaises(SystemExit):
                    studio_server.main()
            serve.assert_not_called()
