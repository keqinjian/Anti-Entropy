"""Validate Studio's Qwen4 candidates without probing a GPU or reading weights."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest

from tools import studio_runtime as native
from tools.studio_recommend import BANK_BYTES, EXPERT_BYTES, preview_fast, preview_iq3, qwen4_readiness, recommend


HOST = dict(physical_cores=8, available_bytes=48 << 30)
GPU = dict(gpu=3, sm=89, vram_bytes=48 << 30, free_bytes=47 << 30)
WEIGHTS = str(Path(__file__).resolve().parent)


class StudioRecommendTest(unittest.TestCase):
    def proposals(self, source, host=HOST, devices=(GPU,)):
        before = deepcopy(source)
        rows = recommend(host, devices, source)
        self.assertEqual(source, before)
        self.assertEqual([r["kind"] for r in rows], ["balanced", "fast", "economy"])
        caps = {g["gpu"]: g["vram_mib"] for g in source["gpus"]}
        for row in rows:
            cfg = row["config"]
            self.assertTrue(row["title"] and row["reason"])
            self.assertEqual(native.configuration(cfg, host, devices), cfg)
            self.assertEqual((native.matmul(cfg), cfg["kv_format"], cfg["parallel"], cfg["kv_pool_tokens"]),
                             ("strict", "f32", 1, 0))
            self.assertEqual(cfg["port"], source["port"])
            self.assertEqual(cfg["reserve_mib"], source["reserve_mib"])
            for key in ("context", "max_tokens", "ram_mib", "pinned_mib", "cores"):
                self.assertLessEqual(cfg[key], source[key])
            for g in cfg["gpus"]:
                self.assertLessEqual(g["vram_mib"], caps[g["gpu"]])
        self.assertIn("Boost", rows[1]["reason"])
        return [r["config"] for r in rows]

    def test_wide_is_strict_and_does_not_inherit_manual_settings(self):
        cfg = native.defaults(HOST, [GPU], WEIGHTS)
        cfg.update(port=12345, kv_format="adaptive", inference=dict(model_id=native.QWEN, matmul="guarded"))
        balanced, fast, economy = self.proposals(cfg)
        self.assertEqual(balanced["inference"], {})
        self.assertTrue(fast["inference"]["wide_cache"])
        self.assertEqual(economy["context"], 4096)
        self.assertEqual(economy["gpus"], [dict(gpu=3, vram_mib=12288)])
        fast["gpus"][0]["gpu"] = 7
        self.assertEqual(cfg["gpus"], balanced["gpus"])

    def test_limited_memory_keeps_pageable_path_and_output_room(self):
        gpu = dict(GPU, vram_bytes=8 << 30, free_bytes=7 << 30)
        cfg = native.defaults(HOST, [gpu], WEIGHTS)
        cfg.update(max_tokens=5000, pinned_mib=64, parallel=2, kv_pool_tokens=8192, codec_policy="elastic")
        host = dict(physical_cores=2, available_bytes=11 << 30)
        for c in self.proposals(cfg, host, [gpu]):
            self.assertEqual(c["codec_policy"], "baseline")
            self.assertEqual(c["ram_mib"], 11264)
            self.assertEqual(c["cores"], 2)
            self.assertEqual(c["max_tokens"], 5000)
            self.assertEqual(c["gpus"], [dict(gpu=3, vram_mib=7 * 1024 - 256)])

    def test_mapped_and_compact_use_real_caps_including_pin(self):
        cfg = native.defaults(HOST, [GPU], WEIGHTS)
        for vram, ram, pin in [(7164, 26, 25), (8192, 26, 24), (10240, 24, 22),
                               (12288, 22, 20), (14336, 20, 18), (22528, 12, 10)]:
            with self.subTest(vram=vram):
                cfg.update(cores=8, ram_mib=ram * 1024, pinned_mib=pin * 1024, context=16384)
                cfg["gpus"][0]["vram_mib"] = vram
                fast = self.proposals(cfg)[1]
                self.assertEqual(fast["codec_policy"], "mapped")
                mtp = "0" if vram <= 8192 else "2"
                self.assertEqual(fast["inference"], dict(model_id=native.QWEN, cpu_experts=4, mtp=mtp, lookup=0))
                self.assertEqual(fast["gpus"], cfg["gpus"])
                cfg["pinned_mib"] -= 1
                self.assertEqual(self.proposals(cfg)[1]["codec_policy"], "elastic")

    def test_actual_placement_replaces_card_size_cutoffs(self):
        cfg = native.defaults(HOST, [GPU], WEIGHTS)
        full = dict(stages=[dict(end=40)], max_expert_h2d_per_step=0, resident_expert_layers=40,
                    expert_full_bytes=BANK_BYTES, expert_cache_bytes=BANK_BYTES, mtp_max=2)
        cold = dict(full, resident_expert_layers=0, expert_cache_bytes=BANK_BYTES - (5 << 30))
        for gib in (24, 25, 30, 43, 44):
            cfg["gpus"][0]["vram_mib"] = gib * 1024
            fast = recommend(HOST, [GPU], cfg, baseline=cold)[1]["config"]
            self.assertEqual(fast["codec_policy"], "elastic")
            if gib >= 30:
                fast = recommend(HOST, [GPU], cfg, baseline=full)[1]["config"]
                self.assertTrue(fast["inference"]["wide_cache"])
        cfg.update(pinned_mib=7200, cores=2)
        fast = recommend(HOST, [GPU], cfg, baseline=cold)[1]["config"]
        self.assertEqual(fast["codec_policy"], "mapped")
        self.assertLessEqual(fast["pinned_mib"], 7200)
        self.assertNotIn("cpu_experts", fast["inference"])

    def test_wide_window_that_displaces_experts_is_retried_with_same_arithmetic(self):
        cfg = native.defaults(HOST, [GPU], WEIGHTS)
        full = dict(stages=[dict(end=40)], max_expert_h2d_per_step=0, resident_expert_layers=40,
                    expert_full_bytes=BANK_BYTES, expert_cache_bytes=BANK_BYTES, mtp_max=2,
                    prefill_window=1024)
        balanced = SimpleNamespace(plan=full, config=cfg)
        attempts = []

        def preview(config):
            wide = config["inference"].get("wide_cache", False)
            attempts.append((wide, native.matmul(config)))
            plan = dict(full, matmul=native.matmul(config))
            if wide:
                plan.update(prefill_window=4096, expert_cache_bytes=BANK_BYTES - EXPERT_BYTES)
            return SimpleNamespace(config=config, plan=plan)

        offer = recommend(HOST, [GPU], cfg, baseline=full)[1]
        row, picked = preview_fast(offer, balanced, [GPU], [], "guarded", preview)
        self.assertEqual(attempts, [(True, "guarded"), (False, "guarded")])
        self.assertEqual(picked.plan["prefill_window"], 1024)
        self.assertEqual(row["config"], picked.config)
        self.assertIn("常驻专家", row["reason"])

    def test_volta_keeps_phase_and_only_shrinks_window_to_retain_mtp(self):
        card = dict(GPU, sm=70, vram_bytes=32 << 30, free_bytes=31 << 30)
        cfg = native.defaults(HOST, [card], WEIGHTS)
        full = dict(stages=[dict(end=40)], max_expert_h2d_per_step=0, resident_expert_layers=40,
                    expert_full_bytes=BANK_BYTES, expert_cache_bytes=BANK_BYTES, mtp_max=2,
                    projection_cache_bytes=0, prefill_window=1024)

        def preview(config):
            cfg = native.configuration(config, HOST, [card])
            window = 4096 if cfg["inference"].get("wide_cache") else 1024
            mtp = admitted if window == 4096 else 2
            return SimpleNamespace(config=cfg, plan=dict(full, mtp_max=mtp, prefill_window=window, matmul=native.matmul(cfg)))

        offer = recommend(HOST, [card], cfg, baseline=full)[1]
        balanced = SimpleNamespace(config=cfg, plan=full)
        for admitted, window in ((2, 4096), (0, 1024)):
            _, result = preview_fast(offer, balanced, [card], [], "staged", preview)
            self.assertEqual((result.config["codec_policy"], result.plan["prefill_window"]), ("phase", window))

    def test_mapped_volta_keeps_adaptive_verification_when_the_draft_fits(self):
        from tools.studio_recommend import _draft_choice
        sample = dict(device_gbps=810, fp32_tflops=12, mapped_gbps=6.6)
        def preview(cfg):
            auto = cfg["inference"]["mtp"] == "auto"
            plan = dict(expert_full_bytes=BANK_BYTES, prefill_window=1024,
                        expert_cache_bytes=(12 << 30) - (cost if auto else 0),
                        adaptive_mtp=auto, mtp_max=2 if auto else 0)
            return SimpleNamespace(plan=plan, config=cfg)
        for cost, expected in ((900 << 20, "auto"), (3 << 30, "0")):
            initial = preview(dict(codec_policy="mapped", inference=dict(mtp="0")))
            result, _ = _draft_choice(initial, sample, preview, adaptive=True)
            self.assertEqual(result.config["inference"]["mtp"], expected)

    def test_default_pin_stays_small_and_guidance_accounts_for_free_ram(self):
        card = dict(GPU, vram_bytes=12 << 30, free_bytes=11 << 30)
        cfg = native.defaults(HOST, [card], WEIGHTS)
        fast = self.proposals(cfg, devices=[card])[1]
        self.assertEqual((fast["codec_policy"], fast["pinned_mib"]), ("elastic", 128))
        reason = recommend(HOST, [card], cfg)[1]["reason"]
        self.assertIn("24 GiB RAM", reason)
        self.assertIn("22 GiB 锁页", reason)
        low = dict(HOST, available_bytes=18 << 30)
        note = recommend(low, [card], cfg)[1]["reason"]
        self.assertIn("主存余量", note)
        self.assertNotIn("锁页", note)
        self.assertNotIn("pin_offer", recommend(low, [card], cfg)[1])
        base = dict(expert_full_bytes=BANK_BYTES, expert_cache_bytes=6 << 30)
        row = recommend(HOST, [card], cfg, baseline=base)[1]
        self.assertEqual(row["config"]["pinned_mib"], 128)
        self.assertEqual(row["pin_offer"], dict(ram_mib=32768, pinned_mib=26624))
        mapped = recommend(HOST, [card], dict(cfg, **row["pin_offer"]), baseline=base)[1]
        self.assertNotIn("pin_offer", mapped)
        self.assertEqual(mapped["config"]["codec_policy"], "mapped")
        self.assertEqual(mapped["config"]["pinned_mib"], 26624)

    def test_sparse_input_uses_only_pre_authorized_and_effective_pin(self):
        card = dict(GPU, vram_bytes=12 << 30, free_bytes=11 << 30)
        cfg = native.defaults(HOST, [card], WEIGHTS)
        base = dict(expert_full_bytes=BANK_BYTES, expert_cache_bytes=6 << 30, prefill_window=1024)
        balanced = SimpleNamespace(plan=base, config=cfg)
        offer = recommend(HOST, [card], cfg, baseline=base)[1]

        def preview(config):
            mapped = available and config["pinned_mib"] >= 576
            plan = dict(base, matmul=native.matmul(config), mapped_embedding_bytes=(515 << 20) if mapped else 0,
                        peak_pinned_bytes=(557 if mapped else 42) << 20)
            return SimpleNamespace(config=config, plan=plan)

        for mode, pin, available, expected in ((None, 576, True, 128), ("guarded", 575, True, 128),
                                              ("guarded", 576, False, 128), ("guarded", 768, True, 576)):
            row, result = preview_fast(offer, balanced, [card], [], mode, preview, sparse_pin=pin)
            self.assertEqual(result.config["pinned_mib"], expected)
            self.assertEqual("输入词表" in row["reason"], expected == 576)

    def test_small_turing_display_card_can_stream_if_the_native_sweep_fits(self):
        card = dict(GPU, sm=75, vram_bytes=8 << 30, free_bytes=7 << 30)
        cfg = native.defaults(HOST, [card], WEIGHTS)
        base = dict(expert_full_bytes=BANK_BYTES, expert_cache_bytes=720 * EXPERT_BYTES,
                    expert_cache_slots=720, prefill_window=512)
        fast = recommend(HOST, [card], cfg, baseline=base)[1]["config"]
        self.assertEqual(fast["gpus"][0]["vram_mib"], 7 * 1024 - 256)
        self.assertEqual((fast["codec_policy"], fast["inference"]["mtp"]), ("elastic", "0"))

    def test_inventory_can_disable_boost_even_on_modern_sm(self):
        strict = dict(GPU, sm=89, capabilities={"qwen_boost": None})
        self.assertIn("Strict", qwen4_readiness(HOST, [strict], "iq3_xxs")["message"])
        self.assertEqual(native.defaults(HOST, [strict], WEIGHTS)["gpus"][0]["gpu"], strict["gpu"])

    def test_iq3_uses_the_largest_authorized_single_card_without_q6_priors(self):
        small = dict(GPU, gpu=1, vram_bytes=16 << 30, free_bytes=15 << 30)
        self.assertIn("IQ3_XXS", qwen4_readiness(HOST, [small], "iq3_xxs")["message"])
        self.assertEqual(qwen4_readiness(HOST, [dict(small, vram_bytes=12 << 30)], "iq3_xxs")["status"], "warning")
        cfg = native.defaults(HOST, [GPU, small], WEIGHTS)
        cfg.update(gpus=[dict(gpu=3, vram_mib=9000), dict(gpu=1, vram_mib=15000)], pinned_mib=26000)
        for row in recommend(HOST, [GPU, small], cfg, variant="iq3_xxs"):
            self.assertEqual(row["config"]["gpus"], [dict(gpu=1, vram_mib=15000)])
            self.assertEqual(row["config"]["codec_policy"], "baseline")
            self.assertNotIn("cpu_experts", row["config"]["inference"])
            self.assertNotIn("pin_offer", row)
            self.assertIn("GPU 1", row["reason"])

    def test_iq3_speed_recovers_mtp_and_respects_the_pin_grant(self):
        cfg = native.defaults(HOST, [GPU], WEIGHTS)
        cfg.update(gpus=[dict(gpu=3, vram_mib=15 << 10)], pinned_mib=128)
        base = SimpleNamespace(config=cfg, plan=dict(mtp_max=0))
        attempts = []

        def preview(config):
            attempts.append(config)
            direct = config["codec_policy"] == "mapped"
            plan = dict(graph=True, matmul="guarded", expert_full_bytes=14 << 30,
                        expert_cache_bytes=12 << 30, host_weights=2 << 30, mtp_max=2,
                        mapped_expert_bytes=(2 << 30) if direct else 0)
            return SimpleNamespace(config=config, plan=plan, host=HOST)

        for grant, direct in ((128, False), (1024, False), (3072, True)):
            attempts.clear()
            offer, chosen = preview_iq3(dict(config=cfg), base, "guarded", preview, pin_limit=grant)
            self.assertIs(offer["config"], chosen.config)
            self.assertTrue(all(c["pinned_mib"] <= grant for c in attempts))
            self.assertEqual(len(attempts), 1 + direct)
            self.assertEqual(chosen.config["codec_policy"] == "mapped", direct)
            self.assertEqual(chosen.config["inference"]["mtp"], "auto")
            self.assertEqual(chosen.config["inference"]["lookup"], 0 if direct else 7)
            self.assertEqual(offer.get("pin_offer"), None if direct else dict(ram_mib=cfg["ram_mib"], pinned_mib=2560))

    def test_iq3_keeps_requested_history_and_prices_draft_before_fallback(self):
        cfg = native.defaults(HOST, [GPU], WEIGHTS)
        cfg.update(context=16384, kv_format="adaptive", pinned_mib=2048)
        rows = recommend(HOST, [GPU], cfg, variant="iq3_xxs")
        self.assertTrue(all(r["config"]["kv_format"] == "adaptive" for r in rows))
        base = SimpleNamespace(config=rows[0]["config"], host=HOST, plan=dict(
            stages=[dict(end=40)], resident_expert_layers=40, max_expert_h2d_per_step=0,
            expert_cache_bytes=14 << 30, expert_full_bytes=14 << 30, mtp_max=0))

        def preview(config):
            direct = config["codec_policy"] == "mapped"
            plan = dict(matmul="guarded", graph=direct, host_weights=1320 << 20, mtp_max=2,
                        expert_cache_bytes=13 << 30, mapped_expert_bytes=(1320 << 20) if direct else 0)
            return SimpleNamespace(plan=plan, config=config, host=HOST)

        offer, fallback = preview_iq3(rows[1], base, "guarded", preview, pin_limit=128)
        self.assertIs(fallback, base)
        self.assertEqual(offer["pin_offer"]["pinned_mib"], 1832)
        _, fast = preview_iq3(rows[1], base, "guarded", preview, pin_limit=2048)
        self.assertEqual(fast.config["codec_policy"], "mapped")
        self.assertEqual(fast.plan["mtp_max"], 2)

    def test_iq3_prices_workspace_but_not_expiring_kv(self):
        cfg = native.defaults(HOST, [GPU], WEIGHTS)
        def preview(config):
            plan = dict(variant="iq3_xxs", graph=True, matmul="guarded", expert_full_bytes=14 << 30,
                        expert_cache_bytes=6 << 30, host_weights=8 << 30, mtp_max=2)
            if config["codec_policy"] == "mapped":
                plan.update(expert_cache_bytes=(6 << 30) - (32 << 20), mapped_expert_bytes=8 << 30,
                            decode_extra_slots=75, expert_work_bytes=workspace, stages=[dict(kv_loan_slots=360)])
            return SimpleNamespace(config=config, plan=plan, host=HOST)

        for workspace, policy in ((16 << 20, "baseline"), (96 << 20, "mapped")):
            offer, chosen = preview_iq3(dict(config=cfg), None, "guarded", preview, pin_limit=9216)
            self.assertEqual(chosen.config["codec_policy"], policy)
            self.assertEqual("96 MiB" in offer["reason"], policy == "mapped")

    def test_iq3_pin_offer_needs_engine_support_ram_and_desktop_room(self):
        cfg = native.defaults(HOST, [GPU], WEIGHTS)
        plan = dict(matmul="guarded", host_weights=6944 << 20, mtp_max=2)
        for grant, ram, free, expected in ((128, 8192, 20, True), (0, 8192, 20, False),
                                           (128, 7680, 20, False), (128, 8192, 13, False)):
            def preview(config):
                self.assertEqual(config["pinned_mib"], 128)
                self.assertEqual(config["codec_policy"], "baseline")
                return SimpleNamespace(config=config, plan=plan, host=dict(available_bytes=free << 30))
            offer, _ = preview_iq3(dict(config=dict(cfg, ram_mib=ram)), None, "guarded", preview, pin_limit=grant)
            self.assertEqual(offer.get("pin_offer"), dict(ram_mib=ram, pinned_mib=7456) if expected else None)

    def test_selected_order_and_free_memory_are_independent_limits(self):
        devices = [GPU, dict(GPU, gpu=4, free_bytes=None), dict(GPU, gpu=2, free_bytes=13 << 30)]
        cfg = native.defaults(HOST, devices, WEIGHTS)
        cfg["gpus"] = [dict(gpu=2, vram_mib=15000), dict(gpu=4, vram_mib=8000)]
        balanced, fast, economy = self.proposals(cfg, devices=devices)
        self.assertEqual(balanced["gpus"], [dict(gpu=2, vram_mib=13 * 1024 - 256), dict(gpu=4, vram_mib=8000)])
        self.assertEqual(fast["gpus"], balanced["gpus"])
        self.assertEqual(economy["gpus"], [dict(gpu=2, vram_mib=12 * 1024)])

    def test_unavailable_resources_produce_actionable_reasons(self):
        cfg = native.defaults(HOST, [GPU], WEIGHTS)
        for config, host, cards, hint in (
                (dict(cfg, gpus=[]), HOST, [GPU], "选择"),
                (cfg, HOST, [], "不可见"),
                (cfg, HOST, [dict(GPU, free_bytes=0)], "预留"),
                (cfg, dict(HOST, available_bytes=256 << 20), [GPU], "RAM"),
                (dict(cfg, pinned_mib=0), HOST, [GPU], "锁页"),
                (cfg, dict(HOST, physical_cores=0), [GPU], "物理核")):
            with self.subTest(reason=hint):
                rows = recommend(host, cards, config)
                self.assertEqual(len(rows), 3)
                for row in rows:
                    self.assertIsNone(row["config"])
                    self.assertIn(hint, row["reason"])
