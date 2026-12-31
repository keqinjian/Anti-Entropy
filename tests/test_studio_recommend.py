"""Validate Studio's Qwen4 candidates without probing a GPU or reading weights."""
from copy import deepcopy
from pathlib import Path
import unittest

from tools import studio_runtime as native
from tools.studio_recommend import recommend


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
            self.assertEqual(c["gpus"], [dict(gpu=3, vram_mib=6144)])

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

    def test_selected_order_and_free_memory_are_independent_limits(self):
        devices = [GPU, dict(GPU, gpu=4, free_bytes=None), dict(GPU, gpu=2, free_bytes=13 << 30)]
        cfg = native.defaults(HOST, devices, WEIGHTS)
        cfg["gpus"] = [dict(gpu=2, vram_mib=15000), dict(gpu=4, vram_mib=8000)]
        balanced, fast, economy = self.proposals(cfg, devices=devices)
        self.assertEqual(balanced["gpus"], [dict(gpu=2, vram_mib=12288), dict(gpu=4, vram_mib=8000)])
        self.assertEqual(fast["gpus"], balanced["gpus"])
        self.assertEqual(economy["gpus"], balanced["gpus"][:1])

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
