"""Offline stage ranking against synthetic, already admitted Qwen4 plans."""
import unittest

from tools import studio_runtime as native
from tools.studio_partition import fixed, reprice, suggest


def schedule(ends, goal="prefill", budget=32 * 1024):
    ids = [5, 0, 7, 2][:len(ends)]
    grants = [dict(gpu=g, vram_mib=budget) for g in ids]
    devices = [dict(gpu=g, sm=80 + i, vram_bytes=48 << 30) for i, g in enumerate(ids)]
    config = dict(gpus=grants, goal=goal, reserve_mib=1024, ram_mib=32768, parallel=1,
                  cores=4, context=8192, max_tokens=512, inference={})
    stages = []
    for gpu, a, b in zip(ids, (0, *ends), ends):
        wanted = (b - a) * 700
        stages.append(dict(gpu=gpu, begin=a, end=b, bytes=min(wanted, budget) << 20,
                           cold_bytes=max(0, wanted - budget) << 20))
    plan = dict(model_id=native.QWEN, stages=stages, prefill_window=1024)
    samples = [dict(gpu=d["gpu"], sm=d["sm"], device_gbps=800, fp32_tflops=40, copy_gbps=20)
               for d in devices]
    return config, plan, devices, samples


class StageSuggestions(unittest.TestCase):
    def test_two_to_four_cards_follow_measured_prefill_rates(self):
        for ends in ((20, 40), (14, 27, 40), (10, 20, 30, 40)):
            with self.subTest(cards=len(ends)):
                cfg, plan, devices, samples = schedule(ends)
                self.assertIsNone(suggest(cfg, plan, devices, samples))
                samples[0]["fp32_tflops"] *= 3
                result = suggest(cfg, plan, devices[::-1], samples)
                self.assertGreater(result["cuts"][0], ends[0])
                self.assertEqual(result["gpu_order"], [g["gpu"] for g in cfg["gpus"]])
                self.assertEqual(len(result["cuts"]), len(ends)-1)
                self.assertEqual(sorted(set(result["cuts"])), result["cuts"])
                self.assertTrue(all(2 <= cut <= 39 for cut in result["cuts"]))
                self.assertAlmostEqual(1 - result["after_ms"] / result["before_ms"], result["gain"])
                self.assertGreaterEqual(result["gain"], .05)
                self.assertEqual([s["end"] for s in plan["stages"]], list(ends))

    def test_fixed_cuts_reach_native_arguments_in_order(self):
        cfg, plan, devices, samples = schedule((10, 20, 30, 40))
        samples[0]["fp32_tflops"] *= 2
        cuts = suggest(cfg, plan, devices, samples)["cuts"]
        source = native.defaults(dict(physical_cores=4), devices)
        source.update(cfg, inference=dict(model_id=native.QWEN, stage_cuts=cuts))
        args = native.serve_args("ae", native.normalize(source))
        self.assertEqual([int(args[i+1]) for i, a in enumerate(args) if a == "--stage-cut"], cuts)
        self.assertNotIn("--prefill-helper", args)

    def test_decode_is_serial_and_constrained_by_live_capacity(self):
        cfg, plan, devices, samples = schedule((20, 40), "decode")
        samples[0].update(device_gbps=200, fp32_tflops=120)
        devices[1]["free_bytes"] = (25 * 700 + 1024) << 20
        self.assertEqual(suggest(cfg, plan, devices, samples)["cuts"], [15])
        cfg["gpus"][1]["vram_mib"] = 20 * 700
        self.assertIsNone(suggest(cfg, plan, devices, samples))

    def test_slow_upload_shifts_streaming_to_fast_link(self):
        cfg, plan, devices, samples = schedule((20, 40), "balanced", 10 * 1024)
        samples[0]["copy_gbps"] = 4
        result = suggest(cfg, plan, devices, samples)
        self.assertLess(result["cuts"][0], 20)
        samples[0]["copy_gbps"], samples[1]["copy_gbps"] = 20, 4
        self.assertGreater(suggest(cfg, plan, devices, samples)["cuts"][0], 20)

    def test_boost_split_retains_arithmetic_and_rechecks_actual_allocation(self):
        cfg, plan, devices, samples = schedule((20, 40), "balanced", 10 * 1024)
        cfg["inference"] = dict(model_id=native.QWEN, matmul="guarded", mtp="engine", lookup=None)
        plan.update(matmul="guarded", resident_expert_layers=0)
        samples[0]["copy_gbps"] = 4
        proposed = suggest(cfg, plan, devices, samples)
        selected = fixed(cfg, proposed["cuts"])
        self.assertEqual(native.matmul(selected), "guarded")
        _, actual, _, _ = schedule((*proposed["cuts"], 40), "balanced", 10 * 1024)
        actual.update(matmul="guarded", resident_expert_layers=0)
        self.assertIsNotNone(reprice(cfg, plan, actual, devices, samples))
        for other in (plan, dict(actual, matmul="strict"), dict(actual, ssd_backing_bytes=1 << 30)):
            self.assertIsNone(reprice(cfg, plan, other, devices, samples))

    def test_reversed_native_pair_is_priced_in_grant_order(self):
        cfg, plan, devices, samples = schedule((20, 40), "decode")
        plan["stages"][0]["gpu"], plan["stages"][1]["gpu"] = 0, 5
        samples[0].update(device_gbps=1600, gpu=0)
        samples[1].update(gpu=1)
        result = suggest(cfg, plan, devices, samples)
        self.assertEqual(result["gpu_order"], [5, 0])
        self.assertGreater(result["cuts"][0], 20)
        self.assertEqual([s["gpu"] for s in plan["stages"]], [0, 5])

    def test_measured_volta_pair_compares_the_same_fast_layout(self):
        cfg, plan, devices, samples = schedule((20, 40), "balanced")
        for device, sample, sm, rate in zip(devices, samples, (89, 70), (85, 11)):
            device["sm"] = sample["sm"] = sm
            sample["fp32_tflops"] = rate
        cfg.update(codec_policy="phase", inference=dict(model_id=native.QWEN, matmul="guarded"))
        plan.update(codec_policy="phase", matmul="guarded", resident_expert_layers=40)
        cuts = suggest(cfg, plan, devices, samples)["cuts"]
        chosen = fixed(cfg, cuts)
        self.assertEqual((chosen["codec_policy"], native.matmul(chosen)), ("phase", "guarded"))
        _, actual, _, _ = schedule((*cuts, 40))
        actual = dict(plan, stages=actual["stages"], vram_bytes=sum(s["bytes"] for s in actual["stages"]))
        native.check_stage_cuts(chosen, actual)
        self.assertIsNotNone(reprice(cfg, plan, actual, devices, samples))
        actual["codec_policy"] = "baseline"
        self.assertIsNone(reprice(cfg, plan, actual, devices, samples))

    def test_incomplete_or_conflicting_inputs_do_not_override_native(self):
        cfg, plan, devices, samples = schedule((10, 40))
        samples[0]["fp32_tflops"] *= 2
        self.assertIsNotNone(suggest(cfg, plan, devices, samples))
        for invalid in (None, samples[:1], samples[::-1], [dict(samples[0], copy_gbps=0), samples[1]],
                        [dict(samples[0], sm=75), samples[1]], [dict(samples[0], device_gbps=float("nan")), samples[1]]):
            self.assertIsNone(suggest(cfg, plan, devices, invalid))
        for changes in (dict(prefill_helper={"gpu": 0}), dict(model_id=native.FLASH), dict(matmul="boost")):
            self.assertIsNone(suggest(cfg, dict(plan, **changes), devices, samples))
        cfg["inference"]["stage_cuts"] = [10]
        self.assertIsNone(suggest(cfg, plan, devices, samples))
