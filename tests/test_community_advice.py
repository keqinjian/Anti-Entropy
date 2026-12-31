"""Synthetic, offline community observations. No model or directory access."""
from copy import deepcopy
import unittest

from tools import observation
from tools.community_advice import advise


def setup(layers=(16, 12, 12)):
    ids = [3, 0, 5, 1][:len(layers)]
    devices = [dict(gpu=i, sm=89, vram_bytes=24 << 30, name="NVIDIA GeForce RTX 4090") for i in ids]
    grants = [dict(gpu=i, vram_mib=16384) for i in ids]
    config = dict(gpus=grants, cores=4, ram_mib=26624, pinned_mib=128, reserve_mib=1024,
                  goal="balanced", parallel=1, context=8192, max_tokens=256, inference={})
    rows = [dict(gpu=i, sm=89, fp32_tflops=55, device_gbps=870, copy_gbps=25, mapped_gbps=24) for i in ids]
    gpus = [dict(name="RTX 4090", vram_mib=24576, **{k: v for k, v in row.items() if k != "gpu"}) for row in rows]
    cases = [dict(input_tokens=n, cached_tokens=c, output_tokens=101, prompt_ms=500,
                  decode_ms=1000, total_ms=1550, ttft_ms=510, passed=True)
             for n, c in zip(observation.INPUT_TOKENS, (0, 500))]
    b = dict(**observation.CONDITIONS, ram_mib=26624, pinned_mib=128, grants_mib=[16384] * len(ids),
             layers=list(layers), window=1024, mtp=2, lookup=7, resident=40 if len(ids) > 1 else 12, cases=cases)
    r = dict(format=observation.FORMAT, kind="benchmark", engine=observation.ENGINE,
             platform="windows", cores=4, gpus=gpus, benchmark=b)
    return config, devices, rows, observation.validate(r)


class CommunityAdviceTest(unittest.TestCase):
    def test_nearby_calibration_in_grant_order_is_only_a_trial(self):
        for counts, cuts in (((16, 12, 12), [16, 28]), ((12, 11, 9, 8), [12, 23, 32])):
            cfg, devices, rows, record = setup(counts)
            original = deepcopy(cfg)
            rows[1]["fp32_tflops"] = 51
            result = advise([record, record], cfg, devices[::-1], rows)
            self.assertEqual((result["cuts"], result["matched"]), (cuts, 1))
            self.assertIn("候选", result["message"])
            self.assertIn("单次", result["message"])
            self.assertEqual(cfg, original)
            self.assertIsNone(advise([record], cfg, devices, rows[::-1]))

    def test_hardware_and_failing_cases_cannot_supply_speed(self):
        cfg, devices, rows, record = setup()
        hardware = dict(record, kind="hardware")
        del hardware["benchmark"]
        record["benchmark"]["cases"][1]["passed"] = False
        self.assertIsNone(advise([hardware, record], cfg, devices, rows))

    def test_comparison_never_pools_different_generation_lengths_or_cache_hits(self):
        cfg, devices, rows, record = setup()
        repeat = deepcopy(record)
        repeat["benchmark"]["cases"][0]["total_ms"] += 100
        fast = deepcopy(record)
        fast["benchmark"]["layers"] = [14, 14, 12]
        fast["benchmark"]["cases"][0].update(output_tokens=10, decode_ms=90, total_ms=610)
        cached = deepcopy(fast)
        cached["benchmark"]["cases"][0]["cached_tokens"] = 900
        result = advise([fast, cached, record, repeat], cfg, devices, rows)
        self.assertEqual((result["matched"], result["samples"], result["total_ms"]), (2, 2, 3150))
        self.assertEqual(result["cuts"], [16, 28])

    def test_equal_support_prefers_faster_median_with_identical_work(self):
        cfg, devices, rows, record = setup()
        _, _, _, other = setup((14, 14, 12))
        other["benchmark"]["cases"][1].update(decode_ms=850, total_ms=1420)
        result = advise([record, other], cfg, devices, rows)
        self.assertEqual((result["matched"], result["cuts"]), (2, [14, 28]))

    def test_release_migration_preserves_but_never_pools_historical_times(self):
        cfg, devices, rows, record = setup()
        old = deepcopy(record)
        old["engine"] = observation.LEGACY_ENGINE
        old["benchmark"]["cases"][0]["total_ms"] += 300
        self.assertIn(old["engine"], advise([old], cfg, devices, rows)["message"])
        result = advise([old, record], cfg, devices, rows)
        self.assertEqual((result["matched"], result["total_ms"]), (1, 3100))

    def test_single_and_pair_are_references_even_with_calibration(self):
        for layers in ((40,), (20, 20)):
            cfg, devices, rows, record = setup(layers)
            result = advise([record], cfg, devices, rows)
            self.assertIsNone(result["cuts"])
            self.assertEqual((result["prefill"], result["decode"]), (2522, 100))
            if len(layers) == 1:
                self.assertIn("12/40", result["message"])
                self.assertIn("本机的解码速度", result["message"])
        cfg, devices, rows, record = setup()
        result = advise([record], cfg, devices, [])
        self.assertIsNone(result["cuts"])
        self.assertIn("先标定", result["message"])
        devices[0]["name"] = "RTX 4080 SUPER"
        self.assertIsNone(advise([record], cfg, devices, None))

    def test_no_transfer_across_budget_topology_or_execution_contract(self):
        cfg, devices, rows, record = setup()
        for change in (dict(ram_mib=8192), dict(pinned_mib=64), dict(cores=2), dict(parallel=2),
                       dict(context=4096), dict(kv_format="adaptive"), dict(inference={"matmul": "guarded"})):
            self.assertIsNone(advise([record], dict(cfg, **change), devices, rows))
        for change in (dict(fp32_tflops=20), dict(device_gbps=400), dict(copy_gbps=6), dict(sm=70)):
            self.assertIsNone(advise([record], cfg, devices, [dict(rows[0], **change), *rows[1:]]))
        cfg["inference"] = dict(stage_cuts=[10, 20])
        self.assertIsNone(advise([record], cfg, devices, rows)["cuts"])
        devices[1]["free_bytes"] = 16 << 30
        self.assertIsNone(advise([record], cfg, devices, rows))

    def test_resident_layers_have_to_fit_each_grant(self):
        cfg, devices, rows, record = setup((28, 6, 6))
        self.assertIsNone(advise([record], cfg, devices, rows)["cuts"])
