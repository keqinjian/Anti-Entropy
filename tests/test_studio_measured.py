"""Qwen4 first-run choices from offline ae_calibrate samples."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest

from tools import studio_runtime as native
from tools.studio_recommend import BANK_BYTES, EXPERT_BYTES, preview_fast, recommend


HOST = dict(physical_cores=8, available_bytes=48 << 30)
CARD = dict(gpu=3, sm=89, vram_bytes=16 << 30)
# Two links measured in the M5ar Q6 experiment. Same host pool, different GPUs.
SLOW = dict(sm=89, copy_gbps=6.68, mapped_gbps=6.04, device_gbps=460, fp32_tflops=25.5,
            expert_gbps=[23.8, 13.3, 7.89, 4.84])
FAST = dict(SLOW, copy_gbps=26.04, mapped_gbps=26.26, device_gbps=659, fp32_tflops=36.4)


class MeasuredTest(unittest.TestCase):
    def setUp(self):
        self.config = native.defaults(HOST, [CARD], str(Path(__file__).resolve().parent))
        self.config.update(cores=8, pinned_mib=24 * 1024)
        self.config["gpus"][0]["vram_mib"] = 10 * 1024

    def fast(self, sample):
        before = deepcopy(self.config)
        row = recommend(HOST, [CARD], self.config, calibration=[sample])[1]
        self.assertEqual(self.config, before)
        cfg = row["config"]
        self.assertEqual(native.configuration(cfg, HOST, [CARD]), cfg)
        self.assertEqual((native.matmul(cfg), cfg["kv_format"]), ("strict", "f32"))
        self.assertEqual(cfg["gpus"], self.config["gpus"])
        for key in native.LIMITS:
            self.assertLessEqual(cfg[key], self.config[key])
        self.assertIn("估算", row["reason"])
        return cfg

    def test_same_budget_different_links(self):
        slow, fast = self.fast(SLOW), self.fast(FAST)
        self.assertEqual((slow["codec_policy"], fast["codec_policy"]), ("mapped", "mapped"))
        self.assertEqual((slow["inference"]["mtp"], fast["inference"]["mtp"]), ("0", "2"))
        self.assertGreater(slow["inference"]["cpu_experts"], fast["inference"]["cpu_experts"])
        self.assertEqual(self.fast(dict(FAST, fp32_tflops=1))["inference"]["mtp"], "0")
        self.config["gpus"][0]["vram_mib"] = 8192
        self.assertEqual(self.fast(FAST)["inference"]["mtp"], "0")

    def test_slow_mapping_and_small_pin_choose_upload(self):
        self.assertEqual(self.fast(dict(FAST, mapped_gbps=5))["codec_policy"], "elastic")
        self.assertNotIn("cpu_experts", self.fast(dict(FAST, expert_gbps=None))["inference"])
        self.config["pinned_mib"] = 64
        slow, fast = self.fast(SLOW), self.fast(FAST)
        self.assertEqual((slow["codec_policy"], fast["codec_policy"]), ("elastic", "elastic"))
        self.assertEqual((slow["inference"]["mtp"], fast["inference"]["mtp"]), ("0", "2"))

    def test_draft_uses_usable_planned_slots_excluding_kv_loans(self):
        self.config["pinned_mib"] = 128
        off = dict(expert_full_bytes=BANK_BYTES, expert_cache_bytes=3000 * EXPERT_BYTES,
                   prefill_window=1024, mtp_max=0, stages=[dict(end=40)])
        offer = recommend(HOST, [CARD], self.config, calibration=[FAST], baseline=off)[1]
        self.assertEqual(offer["config"]["codec_policy"], "elastic")
        for extra, expected in ((0, 0), (150, 2)):
            def preview(cfg):
                depth = int(cfg["inference"]["mtp"])
                plan = dict(off, matmul="guarded", mtp_max=depth)
                if depth:
                    plan.update(expert_cache_bytes=2400 * EXPERT_BYTES, decode_extra_slots=extra,
                                stages=[dict(end=40, kv_loan_slots=640)])
                return SimpleNamespace(config=cfg, plan=plan)

            balanced = SimpleNamespace(plan=off, config=self.config)
            row, result = preview_fast(offer, balanced, [CARD], [FAST], "guarded", preview)
            self.assertEqual(result.plan["mtp_max"], expected)
            self.assertIn("解码缓存", row["reason"])
            self.assertEqual(native.matmul(result.config), "guarded")

    def test_bad_sample_cannot_change_unmeasured_recipe(self):
        original = recommend(HOST, [CARD], self.config)
        for samples in ([], [SLOW, FAST], [dict(SLOW, sm=70)], [dict(SLOW, gpu=2)],
                        [dict(SLOW, copy_gbps=0)], [dict(SLOW, mapped_gbps=float("nan"))]):
            self.assertEqual(recommend(HOST, [CARD], self.config, calibration=samples), original)

    def test_advice_keeps_physical_gpu_order_even_when_second_is_faster(self):
        self.config["gpus"].append(dict(gpu=1, vram_mib=7168))
        cards = [dict(CARD, gpu=1), CARD]
        for samples in ([dict(SLOW, gpu=3), dict(FAST, gpu=1)], [SLOW, FAST]):
            rows = recommend(HOST, cards, self.config, calibration=samples)
            self.assertIn("GPU 1", rows[1]["reason"])
            for row in rows:
                self.assertEqual(row["config"]["gpus"], self.config["gpus"])
