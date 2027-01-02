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
        metadata = patch.object(studio_server.doctor, "weights_check", return_value={"status": "ok", "model_id": native.QWEN})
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

    def test_update_uses_checked_release_and_independent_console(self):
        release = dict(current=studio_server.studio_update.ENGINE, latest="9.0.1", available=True,
                       installed=False, size_bytes=123, message="可更新")
        with patch.object(studio_server, "WINDOWS_UPDATE", True), \
                patch.object(studio_server.studio_update, "check", return_value=dict(release, folder="private")) as check, \
                patch.object(studio_server.subprocess, "CREATE_NEW_CONSOLE", 16, create=True), \
                patch.object(studio_server.subprocess, "Popen") as spawn:
            state = self.app.snapshot()
            self.assertTrue(state["capabilities"]["update"])
            self.assertIsNone(state["update"])
            self.assertEqual(self.submit("install_update", version="9.0.1")["code"], "update_required")
            check.assert_not_called()
            self.assertEqual(self.submit("check_update")["result"], release)
            self.assertEqual(self.app.snapshot()["update"], release)
            self.assertEqual(self.submit("install_update", version="8.0.0")["code"], "update_required")
            self.assertEqual(self.submit("install_update", version="9.0.1", url="other")["code"], "update_options")
            spawn.assert_not_called()
            spawn.return_value.poll.return_value = None
            self.assertTrue(self.submit("install_update", version="9.0.1")["result"]["launched"])
            self.assertEqual(spawn.call_args.args[0][-3:], ["--install", "9.0.1", "--pause"])
            self.assertEqual(spawn.call_args.kwargs["creationflags"], 16)
            self.assertTrue(self.app.snapshot()["capabilities"]["update_running"])
            self.assertEqual(self.submit("check_update")["code"], "update_running")
            spawn.return_value.poll.return_value = 0
            self.assertIsNone(self.app.snapshot()["update"])
            self.assertEqual(self.submit("install_update", version="9.0.1")["code"], "update_required")
            spawn.assert_called_once()

    def test_cancelling_calibration_reaches_its_observer(self):
        def interrupt(host, devices, config, observer):
            self.app.submit(dict(action="cancel", id=self.app.task["id"]))
            observer.check()

        with patch.object(self.app.calibration, "measure", side_effect=interrupt):
            result = self.submit("calibrate", config=self.app.config)
        self.assertEqual(result["code"], "cancelled")

    def test_incompatible_weight_stops_before_gpu_probe(self):
        self.check.return_value = dict(status="blocked", message="wrong PLE layout")
        with patch.object(native, "probe_selected") as probe:
            task = self.submit("recommend", config=self.app.config)
        self.assertEqual((task["code"], task["message"]), ("invalid_weights", "wrong PLE layout"))
        self.check.assert_called_once_with(Path(self.app.config["weights"]), require_recommendable=True)
        probe.assert_not_called()

    def test_public_projection_excludes_private_identity_and_draft(self):
        cfg = dict(self.app.config, weights="", cores=4)
        # This synthetic app has no real packaged engine; inject a matching
        # local measurement identity to exercise the public privacy boundary.
        source = studio_server.studio_report_origin.Origin(studio_server.studio_update.ENGINE, "fixture-binaries")
        self.app.observatory.origin = source
        profile = dict(source="local", gpus=[1], cores=4, measured_unix=12345,
                       report_binaries=source.binaries,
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
            self.assertEqual(rows[0]["config"]["gpus"], [dict(gpu=1, vram_mib=10 * 1024 - 256)])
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
            probe.return_value = [dict(self.card, free_bytes=256 << 20)], ""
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

    def test_flash_recommendation_requires_recognized_metadata_and_native_plan(self):
        request = self.app.config
        self.check.return_value = dict(status="ok")
        with patch.object(native, "probe_selected") as probe:
            self.assertEqual(self.submit("recommend", config=request)["code"], "unsupported_model")
            probe.assert_not_called()
        self.check.return_value = dict(status="ok", model_id=native.FLASH, variant="flash_q8g_iq3_s")
        with (patch.object(native, "probe_selected", return_value=([self.card], "--kv-format f32")),
              patch.object(native, "preview", return_value=dict(model_id=native.QWEN)),
              patch.object(self.app, "placements") as placement,
              patch.object(native, "Service") as service):
            task = self.submit("recommend", config=request)
        self.assertEqual(task["status"], "done", task)
        self.assertFalse(any(row["ok"] for row in task["result"]["recommendations"]))
        self.assertTrue(all(row["error"]["code"] == "unsupported_model"
                            for row in task["result"]["recommendations"]))
        self.assertIsNone(self.app.plan)
        placement.assert_not_called()
        service.assert_not_called()

    def test_flash_native_preview_does_not_enter_qwen_fast_or_measurement_paths(self):
        self.check.return_value = dict(status="ok", model_id=native.FLASH, variant="flash_q8g_iq3_s")
        cfg = dict(self.app.config, context=8192)
        def plan(cmd, **kwargs):
            def value(flag, default=0):
                return int(cmd[cmd.index(flag) + 1]) if flag in cmd else default
            # A streamed, conservative allocator fixture. Native plans, not
            # pre-estimated speeds, approve individual candidates.
            budget = value("--vram-mib") << 20
            context = value("--context")
            return dict(model_id=native.FLASH, matmul="strict", parallel=1,
                        context_per_lane=context, kv_pool_tokens=0, kv_format="f32",
                        prefill_window=512, vram_bytes=budget,
                        stages=[dict(gpu=1, begin=0, end=48, bytes=budget, slots=80)],
                        host_weights=1 << 30, state_and_work_bytes=64 << 20,
                        pinned_bytes=0, peak_pinned_bytes=0, peak_host_bytes=1088 << 20,
                        codec_policy="baseline", graph=False, sgemm=True,
                        mtp_max=0, lookup_max=0, flash_checkpoint_bytes=0,
                        flash_draft_bytes=0, max_expert_h2d_per_step=1000,
                        resident_expert_layers=0, expert_full_bytes=40 << 30,
                        expert_cache_bytes=budget // 2)
        with (patch.object(native, "probe_selected", return_value=([self.card], "--kv-format f32")),
              patch.object(native, "preview", side_effect=plan),
              patch.object(self.app, "placements") as placement,
              patch.object(self.app, "measurements") as measure,
              patch.object(studio_server.studio_recommend, "recommend") as qwen_recommend,
              patch.object(native, "Service") as service):
            task = self.submit("recommend", config=cfg)
            self.assertEqual(task["status"], "done", task)
            rows = task["result"]["recommendations"]
            self.assertEqual([r["kind"] for r in rows], ["balanced", "fast", "economy"])
            self.assertTrue(rows[0]["ok"], rows)
            self.assertTrue(all(r["model_id"] == native.FLASH for r in rows))
            for row in rows:
                if row["ok"]:
                    self.assertEqual(row["plan"]["model_id"], native.FLASH)
                    self.assertLessEqual(row["config"]["gpus"][0]["vram_mib"], cfg["gpus"][0]["vram_mib"])
                    self.assertEqual(row["config"]["context"], cfg["context"])
            self.assertIsNone(self.app.plan)
            self.assertEqual(self.submit("start", config=rows[0]["config"])["code"], "preview_required")
        placement.assert_not_called()
        measure.assert_not_called()
        qwen_recommend.assert_not_called()
        service.assert_not_called()

    def test_flash_cli_fast_can_use_larger_pin_budget_when_balanced_does_not_fit(self):
        self.check.return_value = dict(status="ok", model_id=native.FLASH, variant="flash_q8g_iq3_s")
        def plan(cmd, **kwargs):
            def value(flag):
                return int(cmd[cmd.index(flag) + 1])
            if value("--pinned-mib") < 128:
                raise native.Error("engine_error", "ae: Flash resource budgets cannot fit this configuration")
            gpu = value("--gpu")
            budget = value("--vram-mib") << 20
            return dict(model_id=native.FLASH, matmul="strict", parallel=1,
                        context_per_lane=value("--context"), kv_pool_tokens=0, kv_format="f32",
                        prefill_window=512, vram_bytes=budget,
                        stages=[dict(gpu=gpu, begin=0, end=48, bytes=budget, slots=80)],
                        host_weights=1 << 30, state_and_work_bytes=128 << 20,
                        pinned_bytes=128 << 20, peak_pinned_bytes=128 << 20, peak_host_bytes=1152 << 20,
                        codec_policy="baseline", graph=False, sgemm=True,
                        mtp_max=0, lookup_max=0, flash_checkpoint_bytes=0,
                        flash_draft_bytes=0, expert_full_bytes=40 << 30, expert_cache_bytes=budget // 2)

        with (patch.object(native, "probe_selected", side_effect=lambda ae, cfg, devices, _: (devices, "--kv-format f32")),
              patch.object(native, "preview", side_effect=plan) as preview):
            state = self.cli("--recommend", "fast", "--recommend-gpu", "1", "--pinned-mib", "256")
        self.assertGreaterEqual(preview.call_count, 2)
        self.assertEqual(state["capabilities"]["model_id"], native.FLASH)
        self.assertEqual(state["config"]["pinned_mib"], 256)
        self.assertIn("已填入 Flash Next", state["diagnostics"][0]["message"])
        self.assertIsNone(state["plan"])
        self.assertIsNone(state["task"])

    def test_replacement_does_not_stop_busy_service(self):
        svc = self.app.service = Mock(incarnation="current", capture=None)
        svc.child.poll.return_value = None
        svc.unload_if_idle.side_effect = native.Error("model_busy", "new request")
        task = self.submit("stop", incarnation="current", idle_only=True)
        self.assertEqual(task["code"], "model_busy")
        svc.unload_if_idle.assert_called_once_with()
        svc.control.assert_not_called()
        svc.close.assert_not_called()

    def test_replacement_reclaims_only_its_own_plan(self):
        cards = [dict(self.card, free_bytes=2 << 30), dict(self.card, gpu=2, free_bytes=1 << 30)]
        plan = dict(stages=[dict(gpu=1, bytes=12 << 30)], prefill_helper=dict(gpu=2, bytes=4 << 30))
        result = studio_server.studio_recommend.after_unload(cards, plan)
        self.assertEqual([r["free_bytes"] >> 30 for r in result], [14, 5])
        self.assertEqual(cards[0]["free_bytes"], 2 << 30)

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
        self.assertEqual(state["config"]["gpus"], [dict(gpu=0, vram_mib=15 * 1024 - 256)])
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
            self.assertEqual(state["config"]["gpus"], [dict(gpu=0, vram_mib=16 * 1024 - 256)])
            self.assertEqual(state["config"]["cores"], 2)
            self.assertFalse(state["config"]["inference"])
            self.assertIn("fixture", state["diagnostics"][0]["message"])
            self.cli()
            preview.assert_called_once()

    def test_native_boost_preview_applies_only_to_speed_on_supported_builds(self):
        self.app.caps["engine"] = "fixture +server +cublas"

        def plan(cmd):
            math = cmd[cmd.index("--matmul") + 1]
            codec = cmd[cmd.index("--codec-policy") + 1] if "--codec-policy" in cmd else "baseline"
            return dict(model_id=native.QWEN, matmul=math, kv_format="f32", parallel=1, sgemm=True,
                        stages=[dict(gpu=1, end=40, bytes=10 << 30)], vram_bytes=10 << 30,
                        prefill_window=1024, expert_cache_bytes=7 << 30, expert_full_bytes=25 << 30,
                        expert_cache_slots=3000, codec_policy=codec, elastic_slots=3000 if codec == "elastic" else 0,
                        flash_fused_fp32=False, ssd_backing_bytes=0, mtp_max=0, lookup_max=0, adaptive_mtp=False)

        for sm, marker in ((89, "qwen-stream-boost"), (70, "qwen-stream-boost"),
                           (75, "qwen-stream-boost"), (90, "qwen-stream-boost"), (100, "qwen-stream-boost"),
                           (103, "qwen-stream-boost"), (120, "qwen-stream-boost"),
                           (121, "qwen-stream-boost"), (89, "")):
            with self.subTest(sm=sm, marker=marker):
                self.card["sm"] = sm
                help_text = f"--kv-format f32 guarded staged {marker}"
                with patch.object(native, "probe_selected", return_value=([self.card], help_text)), \
                        patch.object(native, "preview", side_effect=plan):
                    task = self.submit("recommend", config=self.app.config)
                rows = task["result"]["recommendations"]
                self.assertTrue(all(row["ok"] for row in rows), rows)
                expected = native.qwen_boost_mode(rows[1]["config"], [self.card]) if marker else "strict"
                if marker:
                    self.assertIn(expected, native.MIXED)
                self.assertEqual([r["plan"]["matmul"] for r in rows], ["strict", expected, "strict"])
                self.assertEqual(rows[1]["plan"]["codec_policy"], "elastic")
                self.assertEqual(native.matmul(self.app.config), "strict")

    def test_volta_pair_prices_phase_in_both_orders_and_rechecks_the_draft(self):
        self.app.caps["engine"] = "fixture +server +cublas"
        self.app.devices = [self.card, dict(self.card, gpu=4, pci="03:00.0", sm=70, vram_bytes=32 << 30)]
        probed = self.app.devices, "--kv-format f32 guarded staged qwen-stream-boost"
        stages = [dict(gpu=1, begin=0, end=12, bytes=11 << 30), dict(gpu=4, begin=12, end=40, bytes=21 << 30)]

        def plan(cmd):
            phase = "--codec-policy" in cmd
            return dict(model_id=native.QWEN, matmul=cmd[cmd.index("--matmul") + 1], kv_format="f32",
                        parallel=1, sgemm=True, flash_fused_fp32=False, stages=stages, vram_bytes=32 << 30,
                        prefill_window=1024, codec_policy="phase" if phase else "baseline", codec_decision="resident",
                        expert_full_bytes=25 << 30, expert_cache_bytes=25 << 30, resident_expert_layers=40,
                        max_expert_h2d_per_step=0, mtp_max=depth if phase else 2, lookup_max=7)

        for order, depth in (((1, 4), 2), ((4, 1), 2), ((1, 4), 0)):
            grants = [dict(gpu=g, vram_mib=(14 if g == 1 else 28) * 1024) for g in order]
            cfg = dict(self.app.config, gpus=grants)
            offers = studio_server.studio_recommend.recommend(self.app.host, self.app.devices, cfg)
            with patch.object(native, "preview", side_effect=plan):
                control = self.app.preview_offer(offers[0], probed)
                _, fast = self.app.evaluate_offer(offers[1], probed, cfg, [], control)
            self.assertEqual(fast.plan["codec_policy"], "phase" if depth else "baseline")
            self.assertEqual((fast.plan["matmul"], fast.plan["mtp_max"]), ("guarded", 2))
            self.assertEqual(fast.config["gpus"], grants)
            self.assertNotIn("stage_cuts", fast.config["inference"])

    def test_quick_tune_defaults_to_speed_but_respects_explicit_strict(self):
        with patch.object(studio_server.Studio, "prefill_recommendation") as prefill:
            self.cli("--quick-tune")
            self.assertEqual(prefill.call_args.args[0].recommend, "fast")
            self.cli("--quick-tune", "--recommend", "balanced")
            self.assertEqual(prefill.call_args.args[0].recommend, "balanced")

    def test_iq3_single_gpu_keeps_mtp_and_skips_q6_only_trials(self):
        self.check.return_value = dict(status="ok", model_id=native.QWEN, variant="iq3_xxs")
        self.app.caps["engine"] = "fixture +server +cublas"
        self.card["sm"] = 75
        probed = [self.card], "--kv-format f32 guarded staged bunny-service-v2 qwen-stream-boost --prefill-helper"

        def plan(cmd, *, ops=None):
            self.assertNotIn("--codec-policy", cmd)
            self.assertNotIn("--cpu-experts", cmd)
            self.assertNotIn("--bunny-state", cmd)
            wide = "--window" in cmd
            math = cmd[cmd.index("--matmul") + 1]
            return dict(model_id=native.QWEN, variant="iq3_xxs", matmul=math, boost_matmul="staged",
                        stages=[dict(gpu=1, begin=0, end=40, bytes=14 << 30)], vram_bytes=14 << 30,
                        parallel=1, sgemm=True, codec_policy="baseline", prefill_window=4096 if wide else 1024,
                        expert_full_bytes=12 << 30, expert_cache_bytes=12 << 30, resident_expert_layers=40,
                        max_expert_h2d_per_step=0, mtp_max=0 if wide or "--mtp" in cmd else 2,
                        lookup_max=0, adaptive_mtp=False)

        with patch.object(native, "probe_selected", return_value=probed), patch.object(native, "preview", side_effect=plan):
            rows = self.submit("recommend", config=self.app.config)["result"]["recommendations"]
            self.assertTrue(all(r["ok"] for r in rows), rows)
            self.assertEqual([r["plan"]["matmul"] for r in rows], ["strict", "staged", "strict"])
            self.assertEqual(rows[1]["plan"]["variant"], "iq3_xxs")
            self.assertEqual(rows[1]["plan"]["mtp_max"], 2)
            self.assertNotIn("wide_cache", rows[1]["config"]["inference"])
            for row in rows[:2]:
                self.assertEqual(self.submit("plan", config=row["config"])["status"], "done")
                self.assertFalse(self.app.caps["bunny"] or self.app.caps["quick"] or self.app.caps["prefill_helper"])
                self.assertEqual(self.app.caps["codec_policies"], ["baseline"])
                self.assertEqual(self.submit("trial_plan", config=row["config"])["code"], "unsupported_model")
            # IQ3 can switch verified HC kernels without promoting a Q6 whole-model policy.
            with (patch.object(self.app.optimizer, "available", True),
                  patch.object(self.app.optimizer, "tune", return_value={"status": "ready"}),
                  patch.object(self.app.optimizer, "table", return_value="selected.ops"),
                  patch.object(native, "Service") as service):
                self.assertEqual(self.submit("kernels", config=rows[1]["config"], mode="quick")["status"], "done")
                self.assertEqual(native.preview.call_args.kwargs["ops"], "selected.ops")
                svc = service.return_value
                svc.start.return_value = self.app.plan.copy()
                svc.model = dict(id=native.QWEN, model_id=native.QWEN, matmul="staged")
                self.assertEqual(self.submit("start", config=rows[1]["config"])["status"], "done")
                self.assertEqual(service.call_args.kwargs["ops"], "selected.ops")
                self.assertFalse(self.app.caps["bunny"])

            with patch.object(native, "probe_selected", side_effect=lambda ae, cfg, devices, _: (devices, probed[1])):
                state = self.cli("--quick-tune", "--recommend-gpu", "1")
            self.assertIsNone(state["task"])
            self.assertIn("IQ3_XXS 暂不参加自动调优", state["diagnostics"][0]["message"])

    def test_cli_requires_explicit_weights_and_recommendation(self):
        with patch.object(studio_server, "serve") as serve, redirect_stderr(io.StringIO()):
            for options in (["--recommend", "fast"], ["--cores", "4"],
                            ["--weights", "x", "--recommend", "fast", "--recommend-gpu", "-1"]):
                with patch("sys.argv", ["studio_server.py", *options]), self.assertRaises(SystemExit):
                    studio_server.main()
            serve.assert_not_called()
