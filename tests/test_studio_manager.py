"""Studio configuration and Bunny lifecycle using in-memory engine responses."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import bunny, studio_bunny, studio_evidence, studio_runtime as native, studio_server


HOST = dict(physical_cores=4, available_bytes=16 << 30)
GPU = dict(gpu=0, pci="02:00.0", name="fixture", sm=89, vram_bytes=8 << 30)
HELP = "bunny-service-v2\n--kv-format f32|adaptive"
FP32 = dict(model_id=native.QWEN, matmul="strict", parallel=1, context_per_lane=8192, prefill_window=512,
            kv_pool_tokens=0, kv_format="f32", kv_layers=10, kv_fp16_layers=0, kv_i8_layers=0,
            kv_bytes=1 << 30, kv_f32_bytes=1 << 30, projection_cache_bytes=0, vram_bytes=6 << 30,
            stages=[dict(gpu=0, begin=0, end=40, bytes=6 << 30)])
MIXED = dict(FP32, kv_format="mixed", kv_fp16_layers=5, kv_bytes=768 << 20)


class Session:
    """Exercise real v2 selection, eligibility and rollback without a device or listener."""

    def __init__(self, args):
        self.a = args
        self.scope = dict(format="bunny-service-v2", requested_kv_format=args.kv_format)
        self.started = bunny.clock()
        self.end = self.started + args.seconds

    def plan(self, name):
        compact = name == "v2:kv=adaptive"
        return dict(MIXED if compact else FP32, bunny_profile=name, bunny=self.scope,
                    bunny_capabilities=dict(kv=["f32", "adaptive"]), bunny_recipe={"kv": "adaptive"} if compact else {})

    def measure(self, name, path):
        speed = 1 if name == "v2" else 1.1
        stats = dict(sampled_tokens=4, finish=["stop", "stop"], total_ms=1000/speed,
                     decode_tps=100*speed, prefill_tps=1200*speed, ttft_ms=50/speed,
                     fresh_prefill_tps=1300*speed, follow_ms=20/speed)
        return dict(profile=name, input=path.name, output="same", plan=self.plan(name),
                    stats=stats, seconds=.1, turns=[dict(input_tokens=300, reason="stop")])


class StudioManagerTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.ae = self.root / "ae"
        self.weights = self.root / "model.gguf"
        for path in (self.ae, self.weights):
            path.write_bytes(b"fixture")
        self.config = dict(native.defaults(HOST, [GPU], str(self.weights)), kv_format="adaptive")
        with patch.object(native, "inventory", return_value=("fixture +server", [GPU], HOST)):
            self.app = studio_server.Studio(self.ae, self.root)
        self.probe = self.mock(native, "probe_selected", return_value=([GPU], HELP))
        self.preview = self.mock(native, "preview", return_value=MIXED)
        self.service = self.mock(native, "Service")
        self.mock(bunny, "Session", Session)

    def mock(self, module, name, *args, **kwargs):
        p = patch.object(module, name, *args, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def act(self, action, *, error=None, **options):
        self.app.submit(dict(action=action, **options))
        self.app.worker.join(3)
        task = self.app.task
        self.assertEqual(task.get("code") if error else task["status"], error or "done", task)
        return task["result"]

    def test_visible_devices_hint_follows_launch_environment(self):
        with patch.object(native, "inventory", return_value=("fixture +server", [GPU], HOST)), \
                patch.dict(studio_server.os.environ, CUDA_VISIBLE_DEVICES="0"):
            self.app.refresh()
            self.assertIn("gpu_filter", [d["code"] for d in self.app.snapshot()["diagnostics"]])
            del studio_server.os.environ["CUDA_VISIBLE_DEVICES"]
            self.app.refresh()
            self.assertNotIn("gpu_filter", [d["code"] for d in self.app.snapshot()["diagnostics"]])

    def test_ordinary_refresh_preserves_physical_grants_not_ordinals(self):
        large = dict(GPU, vram_bytes=24 << 30, uuid="A")
        small = dict(GPU, gpu=1, pci="01:00.0", uuid="B")
        moved = [dict(small, gpu=0), dict(large, gpu=1)]
        with patch.object(native, "inventory", side_effect=[
                ("fixture +server", cards, HOST) for cards in ([large, small], moved, [moved[0]])]):
            app = studio_server.Studio(self.ae, self.root)
            before = app.snapshot()["devices"][0]
            self.assertNotIn("uuid", before)
            old = app.config
            app.refresh()
            self.assertEqual(app.config["gpus"], [dict(gpu=1, vram_mib=24320)])
            self.assertEqual(app.snapshot()["devices"][1]["identity"], before["identity"])
            with self.assertRaises(native.Error) as err:
                native.configuration(old, HOST, moved, require_weights=False)
            self.assertEqual(err.exception.code, "invalid_budget")
            app.refresh()
            self.assertEqual(app.config["gpus"], [])
            self.assertIn("gpu_changed", [n["code"] for n in app.notes])

    def test_refresh_known_uuid_change_invalidates_only_unconfirmed_handles(self):
        first = dict(GPU, uuid="A")
        second = dict(GPU, gpu=1, pci="01:00.0", uuid="B")
        for observed in (GPU, dict(GPU, uuid="C")):
            with self.subTest(observed=observed), patch.object(
                    native, "inventory", side_effect=[("fixture +server", [first, second], HOST),
                                                     ("fixture +server", [observed, second], HOST)]):
                app = studio_server.Studio(self.ae, self.root)
                before = app.snapshot()["devices"]
                app.plan = MIXED
                app.refresh()
                after = app.snapshot()["devices"]
                self.assertEqual(app.config["gpus"], [])
                self.assertIsNone(app.plan)
                self.assertIn("gpu_changed", [n["code"] for n in app.notes])
                self.assertNotEqual(after[0]["identity"], before[0]["identity"])
                self.assertEqual(after[1]["identity"], before[1]["identity"])

    def test_refresh_legacy_probe_can_gain_uuid_but_cannot_lose_it_again(self):
        known = dict(GPU, uuid="A")
        with patch.object(native, "inventory", side_effect=[
                ("fixture +server", cards, HOST) for cards in ([GPU], [known], [GPU])]):
            app = studio_server.Studio(self.ae, self.root)
            before = app.snapshot()["devices"][0]["identity"]
            grants = app.config["gpus"]
            app.refresh()
            self.assertEqual(app.config["gpus"], grants)
            self.assertEqual(app.snapshot()["devices"][0]["identity"], before)
            app.refresh()
            self.assertEqual(app.config["gpus"], [])
            self.assertNotEqual(app.snapshot()["devices"][0]["identity"], before)

    def test_refresh_does_not_reuse_handles_on_ambiguous_physical_matches(self):
        first = dict(GPU, uuid="A")
        second = dict(GPU, gpu=1)
        # Either previous row can bind to the one observed card. Conversely,
        # one legacy row can match multiple newly observed cards.
        for previous, observed in (([first, second], [first]),
                                   ([GPU], [first, dict(first, gpu=1, uuid="B")])):
            with self.subTest(previous=previous, observed=observed), patch.object(
                    native, "inventory", side_effect=[("fixture +server", previous, HOST),
                                                     ("fixture +server", observed, HOST)]):
                app = studio_server.Studio(self.ae, self.root)
                before = {d["identity"] for d in app.snapshot()["devices"]}
                app.config["gpus"] = [dict(gpu=previous[-1]["gpu"], vram_mib=6550)]
                app.refresh()
                self.assertEqual(app.config["gpus"], [])
                self.assertIn("gpu_changed", [n["code"] for n in app.notes])
                after = [d["identity"] for d in app.snapshot()["devices"]]
                self.assertFalse(before.intersection(after))
                self.assertEqual(len(set(after)), len(after))

    def test_failed_probe_keeps_grants_for_retry_but_invalidates_preview(self):
        self.app.config["gpus"][0]["vram_mib"] = 4321
        self.app.plan = MIXED
        with patch.object(native, "inventory", side_effect=[
                TimeoutError("timeout"),
                ("fixture +cuda +server", [], dict(HOST, cuda="initialization error")),
                ("fixture +cuda +server", [GPU], HOST)]):
            for _ in range(2):
                self.act("refresh", error="inventory_stale")
                self.assertIsNone(self.app.plan)
                self.assertTrue(self.app.snapshot()["capabilities"]["inventory_error"])
                self.act("plan", error="inventory_stale", config=self.config)
            self.act("refresh")
        self.assertNotIn("inventory_error", self.app.caps)
        self.assertEqual(self.app.config["gpus"], [dict(gpu=0, vram_mib=4321)])

    def test_first_successful_probe_selects_a_card_but_replacement_needs_consent(self):
        cards = [dict(GPU, uuid="A"), dict(GPU, uuid="B")]
        with patch.object(native, "inventory", side_effect=[
                ("fixture +server", ds, HOST) for ds in ([], [cards[0]], [cards[1]], [cards[1]])]):
            app = studio_server.Studio(self.ae, self.root, str(self.weights))
            app.refresh()
            self.assertEqual(app.config["gpus"], self.config["gpus"])
            app.store.save("local", app.config, native.QWEN, app.devices)
            app.refresh()
            app.refresh()
            self.assertFalse(app.config["gpus"])
            self.assertFalse(app.store.load("local", app.devices)[0]["gpus"])
            self.assertNotIn("uuid", str(app.store.catalog()))

    def test_native_capability_veto_survives_legacy_sm_fallback(self):
        self.assertEqual(native.qwen_boost_mode(self.config, [GPU]), "guarded")
        card = dict(GPU, capabilities=dict(qwen_boost=None, flash_boost=None, prefill_helpers=[]))
        self.assertIsNone(native.qwen_boost_mode(self.config, [card]))

    def test_losing_prefill_helper_leaves_editable_options(self):
        opts = dict(model_id=native.QWEN, prefill_helper=True, split=16, window=1024,
                    matmul="staged", mtp="auto")
        config = dict(self.config, inference=opts)
        recovered = native.unbind_devices(config, [])
        self.assertEqual(native.normalize(recovered), recovered)
        self.assertNotIn("prefill_helper", recovered["inference"])
        self.assertEqual(recovered["inference"]["mtp"], "auto")
        self.assertEqual(config["inference"]["split"], 16)

    def test_widen_desktop_visibility_preserves_physical_grants(self):
        cards = [dict(GPU, pci="01:00.0"), dict(GPU, gpu=1)]
        with patch.dict(studio_server.os.environ, CUDA_VISIBLE_DEVICES="1"), \
                patch.object(native, "inventory", return_value=("fixture +server", cards, HOST)):
            self.act("refresh", show_all=True, error="visibility_busy")
            self.app.desktop = True
            self.app.service = object()
            try:
                self.act("refresh", show_all=True, error="visibility_busy")
            finally:
                self.app.service = None
            self.assertEqual(studio_server.os.environ["CUDA_VISIBLE_DEVICES"], "1")
            self.act("refresh", show_all=True)
            self.assertEqual(self.app.config["gpus"][0]["gpu"], 1)
            self.assertNotIn("CUDA_VISIBLE_DEVICES", studio_server.os.environ)

    def test_widen_visibility_keeps_mask_if_identity_changed(self):
        self.app.desktop = True
        with patch.dict(studio_server.os.environ, CUDA_VISIBLE_DEVICES="1"), \
                patch.object(native, "inventory", return_value=("fixture +server", [dict(GPU, pci="ff:00.0")], HOST)):
            self.act("refresh", show_all=True, error="gpu_changed")
            self.assertEqual(studio_server.os.environ["CUDA_VISIBLE_DEVICES"], "1")
            self.assertEqual(self.app.devices, [GPU])

    def test_scope_and_legacy_admission(self):
        def scope(config):
            return studio_bunny.Workspace(self.root, self.ae, config, [GPU])
        old = self.config.copy()
        old.pop("kv_format")
        self.assertEqual(scope(old).scope, scope(dict(old, kv_format="f32")).scope)
        self.assertNotEqual(scope(old).scope, scope(self.config).scope)
        with self.assertRaisesRegex(native.Error, "Bunny v2"):
            scope(self.config).arguments("plan", {})
        self.probe.return_value = ([GPU], "bunny-service-v2")
        self.act("plan", config=self.config, error="unsupported_kv")
        self.preview.assert_not_called()
        self.preview.return_value = FP32
        self.act("plan", config=old)
        self.assertNotIn("--kv-format", self.preview.call_args.args[0])
        self.act("plan", config=dict(old, weights=""), error="invalid_weights")
        self.act("start", config=old, error="preview_required")
        self.service.assert_not_called()

    def test_iq3_kv_is_manual_and_survives_local_restore(self):
        self.preview.return_value = dict(FP32, variant="iq3_xxs")
        self.act("plan", config=dict(self.config, kv_format="f32"))
        self.assertEqual(self.app.caps["kv_formats"], ["f32", "adaptive"])
        self.assertEqual(self.app.config["kv_format"], "f32")
        self.assertFalse(self.app.caps["bunny"])

        self.preview.return_value = dict(FP32, variant="iq3_xxs", kv_format="prefix8", kv_prefix_tokens=2048,
                                         kv_i8_layers=10, kv_bytes=448 << 20)
        self.act("plan", config=self.config)
        cmd = self.preview.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--kv-format") + 1], "adaptive")
        self.app.preset("save_config", dict(name="IQ3", config=self.app.config))
        restored, _ = self.app.store.load("IQ3", [GPU])
        self.assertEqual(restored["kv_format"], "adaptive")
        self.probe.return_value = ([GPU], "--kv-format f32")
        self.act("plan", config=restored, error="unsupported_kv")

    def test_v2_trial_activation_and_recovery(self):
        self.act("plan", config=self.config)
        self.assertFalse(self.app.caps["bunny_named"])
        self.assertEqual(self.app.caps["kv_formats"], ["f32", "adaptive"])
        self.act("trial_plan", config=self.config, candidate="wide", error="invalid_candidate")
        options = dict(config=self.config, search="fixed")
        plan = self.act("trial_plan", **options)
        self.assertEqual(plan["requested_kv_format"], "adaptive")
        self.assertFalse(plan["fp32_control_unavailable"])
        self.assertEqual([p["kv_format"] for p in plan["plans"].values()], ["f32", "mixed"])
        trial = self.act("trial", **options)
        self.assertEqual(trial["decision"]["status"], "eligible")
        self.assertEqual(trial["runs"][1]["kv_bytes"], MIXED["kv_bytes"])
        self.assertIsNone(self.app.bunny["trial"])
        scope = self.app.bunny["scope"]
        self.act("activate", expect=0, scope=scope, trial=trial["trial"])
        self.assertIsNone(self.app.plan)
        self.preview.return_value = dict(MIXED, bunny_profile="v2:kv=adaptive", bunny_recipe=dict(kv="adaptive"),
                                         bunny=dict(format="bunny-service-v2", requested_kv_format="adaptive"))
        self.act("plan", config=self.config)
        self.preview.side_effect = native.Error("engine_error", "fixture")
        self.act("plan", config=self.config, error="engine_error")
        cmd = self.preview.call_args.args[0]
        self.assertIn("--bunny-state", cmd)
        self.assertEqual(cmd[cmd.index("--kv-format")+1], "adaptive")
        self.act("rollback", expect=1, scope=scope)
        self.preview.side_effect = None
        self.preview.return_value = MIXED
        self.act("plan", config=self.config)
        cmd = self.preview.call_args.args[0]
        self.assertNotIn("--bunny-state", cmd)
        self.assertEqual(cmd[cmd.index("--kv-format")+1], "adaptive")

    def test_start_reload_and_device_change(self):
        self.act("plan", config=self.config)
        child = self.service.return_value
        child.model = dict(id=native.QWEN)
        child.config, child.restart_required = self.app.config, False
        child.start.return_value = FP32
        self.act("start", config=self.config, error="layout_mismatch")
        self.act("plan", config=self.config)
        child.plan = child.start.return_value = MIXED
        self.act("start", config=self.config)
        self.assertEqual(self.service.call_args.args[1], self.preview.call_args.args[0])
        self.act("load")
        child.plan = dict(MIXED, kv_fp16_layers=6)
        self.act("load", error="layout_mismatch")
        self.assertIsNone(self.app.service)
        self.probe.return_value = ([dict(GPU, pci="03:00.0")], HELP)
        self.act("plan", config=self.config, error="device_changed")
        with patch.object(native, "inventory", return_value=("fixture +server", [dict(GPU, pci="03:00.0")], HOST)):
            self.app.refresh()
        self.assertEqual(self.app.config["kv_format"], "f32")

    def test_start_rechecks_binding_before_acquiring_gpu(self):
        self.app.devices = [dict(GPU, uuid="expected")]
        self.probe.return_value = (self.app.devices, HELP)
        self.act("plan", config=self.config)
        with patch.object(native, "run") as query:
            query.return_value.stdout = json.dumps(dict(devices=[dict(GPU, uuid="replacement")]))
            self.act("start", config=self.config, error="device_changed")
            query.assert_called_once_with([self.ae, "devices"])
        self.service.assert_not_called()
        self.assertIsNone(self.app.plan)
        self.assertIsNone(self.app.command)

    def test_flash_mixed_pair_keeps_kv_in_both_layouts(self):
        self.app.devices = [GPU, dict(GPU, gpu=1, pci="03:00.0", sm=70)]
        self.probe.return_value = (self.app.devices, HELP + "\n--flash-draft DIR SM89 + SM70 phase")
        opts = dict(model_id=native.FLASH, graph=True, checkpoint_mib=512, draft_dir=str(self.root),
                    turn_cache=True, rt_chain=True)
        cfg = dict(self.config, gpus=[dict(gpu=i, vram_mib=6500) for i in (0, 1)], codec_policy="phase", inference=opts)
        base = dict(MIXED, model_id=native.FLASH, graph=True, flash_checkpoint_bytes=512 << 20,
                    flash_draft_bytes=1 << 30, flash_turn_cache=True, flash_fused_fp32=False, sgemm=True,
                    codec_policy="baseline", mtp_max=1, resident_expert_layers=48,
                    stages=[dict(gpu=i, bytes=3 << 30, end=24*(i+1)) for i in (0, 1)])
        self.preview.side_effect = [base, dict(base, mtp_max=2, flash_rt_max_proposals=2,
                                               codec_policy="phase", codec_decision="resident")]
        self.act("plan", config=cfg)
        self.assertTrue(self.app.caps["flash_rt_fixed_pair"])
        for call, depth in zip(self.preview.call_args_list, ("1", "2"), strict=True):
            args = call.args[0]
            self.assertEqual(args[args.index("--mtp")+1], depth)
            self.assertEqual(args[args.index("--kv-format")+1], "adaptive")

    def test_replay_separates_precision_and_omits_bindings(self):
        records = {}
        for i, name in enumerate(studio_evidence.PREFILL):
            engine = dict(id=i, reason="stop", input_tokens=10, cached_tokens=0, output_tokens=1, prompt_ms=1)
            records[name] = dict(name=name, ok=True, id=i, finish="stop", engine=engine, first_ms=1, total_ms=2,
                                 input_sha256="a"*64, output_sha256="b"*64, new_tokens=10)
        paths = []
        for plan in (FP32, MIXED):
            path = self.root / (plan["kv_format"] + ".json")
            data = dict(plan=plan, requests=records, summary=dict(wall_ms=2*len(records)), options=["--test"],
                        weights="private", exe=dict(sha256="private"), devices=[GPU])
            path.write_text(json.dumps(data), encoding="utf8")
            paths.append(path)
        rows = studio_evidence.bundle(paths, studio_evidence.PREFILL, ["R1", "R2"])["rows"]
        self.assertEqual([r["profile"] for r in rows], [0, 1])
        self.assertEqual(rows[1]["plan"]["kv_fp16_layers"], 5)
        self.assertNotIn("private", json.dumps(rows))
