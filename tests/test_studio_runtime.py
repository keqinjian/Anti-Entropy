"""Exercise the deployment contract without running CUDA or a model."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import studio_runtime as native
from tools.studio_plan import changed_layout


HOST = dict(physical_cores=8)
CARDS = [dict(gpu=i, sm=sm, vram_bytes=16 << 30) for i, sm in enumerate((70, 89, 75, 61))]


def setup(gpus, codec="baseline", **opts):
    cfg = native.defaults(HOST, CARDS, str(Path(__file__).parent))
    cfg.update(gpus=[dict(gpu=i, vram_mib=8192) for i in gpus], codec_policy=codec)
    if opts:
        cfg["inference"] = dict(model_id=native.QWEN, **opts)
    return native.configuration(cfg, HOST, CARDS)


class StudioRuntimeTest(unittest.TestCase):
    def test_strict_can_use_a_subset_but_not_borrow_another_cards_grant(self):
        config = setup([0, 1])
        plan = dict(model_id=native.QWEN, stages=[dict(gpu=1, bytes=8 << 30)])
        native.check_inference(config, plan)
        for invalid in ([dict(gpu=2, bytes=1)], [dict(gpu=1, bytes=9 << 30)], plan["stages"] * 2):
            with self.assertRaises(native.Error):
                native.check_inference(config, dict(plan, stages=invalid))

    def test_reload_checks_each_replica_even_when_total_resources_match(self):
        group = dict(parallel=2, mtp_cost=True, prefix_cache=True)
        plan = dict(parallel=4, replicas=[group, group])
        self.assertFalse(changed_layout(plan, dict(plan, load_ms=500)))
        for key in ("mtp_cost", "prefix_cache"):
            actual = dict(plan, replicas=[group, dict(group, **{key: False})])
            self.assertTrue(changed_layout(plan, actual))

    def test_unmask_uses_same_order_as_the_subsequent_launch(self):
        for order in (None, "FASTEST_FIRST", "PCI_BUS_ID"):
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1,0"}, clear=True):
                if order:
                    os.environ["CUDA_DEVICE_ORDER"] = order
                probe = native.environment(all_gpus=True)
                self.assertEqual(os.environ.pop("CUDA_VISIBLE_DEVICES"), "1,0")
                self.assertEqual(probe, native.environment())

    def test_engine_features_do_not_depend_on_help_or_substrings(self):
        features = native.engine_features(["device-probe", "qwen-stream-boost"])
        self.assertNotIn("boost", features)
        with patch.object(native, "run", return_value=unittest.mock.Mock(
                stdout=json.dumps({"devices": [CARDS[1]]}))) as run:
            _, reported = native.probe_selected("ae", setup([1]), CARDS, features)
            run.assert_called_once_with(["ae", "devices", "--gpu", "1"])
            self.assertEqual(reported, features)
        legacy = native.engine_features("devices [--gpu N] qwen-stream-boost --kv-format f32\n--codec adaptive")
        self.assertIn("device-probe", legacy)
        self.assertNotIn("boost", legacy)
        self.assertNotIn("kv-adaptive", legacy)

    def test_queue_snapshot_needs_only_one_poll(self):
        service = unittest.mock.Mock(model={"id": "example"})
        service.child.poll.return_value = None
        service.call.return_value = dict(health={"status": "ok", "active": 1}, requests=[{"id": "a"}], recent=[])
        snapshot = native.Service.snapshot(service)
        service.call.assert_called_once_with("/v1/requests")
        self.assertEqual(snapshot["service"]["active"], len(snapshot["requests"]))
        self.assertNotIn("health", snapshot)

    def test_kernel_probe_distinguishes_missing_image_from_driver_failure(self):
        def explain(status):
            return native.explain(native.Error("engine_error", f"CUDA kernel probe failed on GPU 2 (SM 75): {status}"))
        self.assertIn("ARCHITECTURES=75", str(explain("cudaErrorNoKernelImageForDevice")))
        self.assertEqual(explain("cudaErrorUnsupportedPtxVersion").code, "kernel_ptx")
        self.assertNotEqual(explain("cudaErrorUnknown").code, "kernel_image")

    def test_partial_gpu_probe_cannot_reuse_a_missing_device(self):
        cfg = setup([1, 2])
        with patch.object(native, "run") as run:
            for ids in ([1], [1, 1], [1, 3]):
                run.return_value.stdout = json.dumps(dict(devices=[CARDS[i] for i in ids]))
                with self.assertRaisesRegex(native.Error, "显卡探测"):
                    native.probe_selected("ae", cfg, CARDS, {"device-probe"})
            run.return_value.stdout = json.dumps(dict(devices=[CARDS[2], CARDS[1]]))
            cards, _ = native.probe_selected("ae", cfg, CARDS, {"device-probe"})
            self.assertEqual([c["gpu"] for c in cards], [0, 1, 2, 3])
            self.assertIsNone(cards[0]["free_bytes"])

    def test_cli_only_experiments_do_not_leak_to_studio(self):
        flags = ("AE_TURING_MMA", "AE_TURING_Q5_DP4A", "AE_QWEN_PROMPT_WINDOW", "AE_TEST_EXPECT_TURING")
        with patch.dict(os.environ, {key: "1" for key in flags}):
            env = native.environment()
            self.assertTrue(all(key not in env for key in flags))
            self.assertTrue(all(os.environ[key] == "1" for key in flags))

    def test_default_picks_a_supported_card_over_a_larger_legacy_card(self):
        devices = [dict(CARDS[3], vram_bytes=24 << 30), dict(CARDS[2], vram_bytes=11 << 30)]
        self.assertEqual(native.defaults(HOST, devices)["gpus"], [dict(gpu=2, vram_mib=11 * 1024 - 256)])
        devices[1].update(vram_bytes=16 << 30, free_bytes=15 << 30)
        self.assertEqual(native.defaults(HOST, devices)["gpus"], [dict(gpu=2, vram_mib=15 * 1024 - 256)])

    def test_candidate_respects_card_selection_and_keeps_strict_by_default(self):
        for cards, mode in [([0], "guarded"), ([1], "guarded"), ([0, 1], "guarded"),
                            ([2], "staged"), ([2, 0], "guarded"), ([0, 1, 2], None), ([1, 3], None)]:
            cfg = setup(cards)
            self.assertEqual(native.qwen_boost_mode(cfg, CARDS), mode)
            self.assertEqual(native.matmul(cfg), "strict")
        for cards in ([2], [0, 1, 2], [3]):
            with self.assertRaises(native.Error):
                setup(cards, matmul="guarded")

    def test_volta_phase_can_keep_a_wide_window(self):
        cfg = setup([0], "phase", matmul="guarded", wide_cache=True)
        cmd = native.serve_args("ae", cfg, model_id=native.QWEN)
        self.assertEqual(cmd[cmd.index("--window")+1], "4096")
        self.assertEqual(cmd.count("--projection-cache-mib"), 1)
        self.assertEqual(native.bunny_handoff(cfg)["inference"], cfg["inference"])
        self.assertNotIn("wide_cache", native.qwen_tuning_base(cfg, dict(projection_cache_bytes=0))["inference"])
        self.assertNotIn("wide_cache", native.qwen_tuning_base(cfg, keep_cache=False)["inference"])
        self.assertEqual(native.qwen_initial_layout(cfg), dict(codec="phase", cache="auto", window=4096))

    def test_strict_relay_and_staged_boost_have_distinct_requirements(self):
        cfg = setup([1, 0], "phase", prefill_helper=True, window=4096)
        self.assertEqual(native.matmul(cfg), "strict")
        with self.assertRaises(native.Error):
            setup([1, 2], prefill_helper=True)
        peer = dict(CARDS[0], capabilities=dict(qwen_boost=None, prefill_helpers=[], flash_boost="peer"))
        cards = [peer, CARDS[1]]
        native.configuration(cfg, HOST, cards)
        with self.assertRaises(native.Error):
            native.configuration(dict(cfg, inference=dict(cfg["inference"], matmul="staged")), HOST, cards)

    def test_strict_same_sm_obeys_primary_helper_capability(self):
        cfg = setup([1, 0], "phase", prefill_helper=True, window=4096)
        primary = dict(CARDS[1], capabilities=dict(qwen_boost="guarded", prefill_helpers=[], flash_boost="primary"))
        cards = [primary, dict(CARDS[0], sm=89)]
        with self.assertRaises(native.Error) as caught:
            native.configuration(cfg, HOST, cards)
        self.assertEqual(caught.exception.code, "helper_devices")
        primary["capabilities"]["prefill_helpers"] = [89]
        native.configuration(cfg, HOST, cards)

    def test_single_lane_trial_keeps_native_layout_and_manual_options_local(self):
        cfg = setup([1], "mapped", matmul="guarded", cpu_experts=3, mtp="1", lookup=0)
        self.assertEqual(native.qwen_initial_layout(cfg),
                         dict(codec="mapped", cache="auto", cpu_experts=3, mtp="1", lookup=0))
        self.assertTrue(native.bunny_layout(cfg))
        self.assertEqual(native.bunny_owner_options(cfg), [])
        self.assertIsNone(native.qwen_initial_layout(dict(cfg, goal="ttft")))
        self.assertIsNone(native.qwen_initial_layout(setup([1], "elastic", lookup=10, mtp="0")))
        for codec in ("phase", "mapped", "adaptive"):
            pair = setup([1, 0], codec, matmul="guarded")
            self.assertEqual(native.qwen_initial_layout(pair), dict(codec=codec, cache="auto"))
            self.assertTrue(native.bunny_layout(pair))
            self.assertEqual(native.bunny_owner_options(pair), [])

    def test_streamed_trial_keeps_precision_and_leaves_original_untouched(self):
        config = setup([1, 0], "mapped", stage_cuts=[17], cpu_experts=2, mtp="2", lookup=0, matmul="guarded")
        manual = native.serve_args("ae", config, model_id=native.QWEN)
        self.assertEqual(manual.count("--projection-cache-mib"), 1)
        self.assertEqual(manual[manual.index("--projection-cache-mib")+1], "auto")
        self.assertIsNone(native.bunny_owner_options(config))
        base = dict(config, **native.bunny_handoff(config))
        self.assertEqual(base, native.qwen_tuning_base(config))
        self.assertEqual(base["inference"], dict(model_id=native.QWEN, mtp="engine", lookup=None, matmul="guarded"))
        self.assertIsNotNone(native.bunny_owner_options(base))
        self.assertTrue(native.bunny_layout(base))
        trial = native.serve_args("ae", base, profile="trial")
        self.assertEqual(trial[trial.index("--matmul")+1], "boost")
        for flag in ("--stage-cut", "--cpu-experts", "--mtp"):
            self.assertNotIn(flag, trial)
            self.assertIn(flag, manual)
        self.assertEqual(manual, native.serve_args("ae", config))

    def test_approved_recipe_checks_cpu_budget_even_under_boost(self):
        cfg = setup([1], matmul="guarded")
        plan = dict(model_id=native.QWEN, matmul="guarded", sgemm=True, graph=True, parallel=1,
                    codec_policy="mapped", cpu_gate_slots=2, cpu_gate_workers=cfg["cores"]-1, mtp_max=2,
                    mapped_expert_bytes=1, stages=[dict(gpu=1, bytes=7 << 30)], vram_bytes=7 << 30,
                    bunny=dict(format="bunny-service-v2"), bunny_recipe=dict(cpu_experts=2, mtp="2"))
        native.check_inference(cfg, plan)
        for change in (dict(cpu_gate_slots=3), dict(bunny={}), dict(mtp_max=1)):
            with self.assertRaises(native.Error):
                native.check_inference(cfg, dict(plan, **change))

    def test_local_table_is_opt_in_and_scoped_to_the_launch(self):
        with patch.dict(os.environ, AE_BUNNY_OPS="stale"), patch.object(native, "check_cuda_command"), \
                patch.object(native.threading, "Thread"), patch.object(native.subprocess, "Popen") as child:
            for ops in (None, Path("ops.json")):
                native.Service({}, ["ae"], ops=ops)
                self.assertEqual(child.call_args.kwargs["env"].get("AE_BUNNY_OPS"), str(ops) if ops else None)
            self.assertEqual(os.environ["AE_BUNNY_OPS"], "stale")

    def test_local_build_check_has_its_own_table_and_no_api_key(self):
        cmd = native.deep_command(dict(command=["ae.exe", "run", "O’Neil's model.gguf"],
            environment=dict(AE_BUNNY_OPS="a.ops", CUDA_VISIBLE_DEVICES="2,0", AE_API_KEY="secret"),
            runtime_dirs=["A B", "C"]))
        self.assertIn("O’’Neil''s model.gguf", cmd)
        self.assertIn("'2,0', 'a.ops', ('A B;C;' + $env:PATH)", cmd)
        self.assertIn("finally", cmd)
        self.assertNotIn("secret", cmd)
        self.assertNotIn("--plan", cmd)
