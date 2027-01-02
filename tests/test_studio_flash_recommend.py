"""Flash first-run recommendations: no GPU probe or model download."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from tools import studio_runtime as native
from tools.studio_recommend import check_flash_plan, flash_readiness, preview_flash, recommend_flash


HOST = dict(physical_cores=8, available_bytes=48 << 30)
GPU = dict(gpu=3, sm=89, vram_bytes=24 << 30, free_bytes=23 << 30)
OTHER = dict(GPU, gpu=1, sm=75)
WEIGHTS = str(Path(__file__).resolve().parent)


def fixture(cfg, *, full=False, disk=2 << 30, window=1024):
    """Synthetic native-plan contract; not evidence of physical capacity."""
    opts = cfg["inference"]
    stages = [dict(gpu=g["gpu"], begin=i*48//len(cfg["gpus"]),
                   end=(i+1)*48//len(cfg["gpus"]), bytes=g["vram_mib"] << 19)
              for i, g in enumerate(cfg["gpus"])]
    rt = bool(opts.get("draft_dir"))
    return SimpleNamespace(config=deepcopy(cfg), plan=dict(
        model_id=native.FLASH, parallel=1, context_per_lane=cfg["context"], kv_pool_tokens=0,
        kv_format="f32", matmul=native.matmul(cfg), stages=stages,
        vram_bytes=sum(s["bytes"] for s in stages), host_weights=1 << 30, state_and_work_bytes=256 << 20,
        pinned_bytes=16 << 20, peak_pinned_bytes=16 << 20, prefill_window=window,
        expert_cache_slots=512 if full else 128, expert_cache_bytes=(4 if full else 1) << 30,
        expert_full_bytes=4 << 30, ssd_backing_bytes=disk, graph=opts.get("graph", False),
        flash_checkpoint_bytes=opts.get("checkpoint_mib", 0) << 20, mtp_max=1 if rt else 0,
        flash_draft_bytes=(1 << 30) if rt else 0, boost_matmul=native.FLASH_IQ if rt else "strict",
        flash_packed_experts=rt, sgemm=rt))


class StudioFlashRecommendTest(unittest.TestCase):
    def cfg(self, devices=(GPU,)):
        cfg = native.defaults(HOST, list(devices), WEIGHTS)
        cfg.update(gpus=[dict(gpu=d["gpu"], vram_mib=12288) for d in devices],
                   context=16384, cores=8, pinned_mib=192)
        return cfg

    def test_candidates_preserve_order_budget_context_and_other_model_settings(self):
        cfg = self.cfg((OTHER, GPU))
        cfg.update(parallel=2, kv_pool_tokens=8192, inference=dict(model_id=native.QWEN, matmul="guarded"))
        before = deepcopy(cfg)
        rows = recommend_flash(HOST, [GPU, OTHER], cfg)
        self.assertEqual([r["kind"] for r in rows], ["balanced", "fast", "economy"])
        for row in rows:
            candidate = row["config"]
            self.assertEqual(row["model_id"], native.FLASH)
            self.assertEqual(candidate["context"], cfg["context"])
            self.assertEqual(candidate["gpus"], cfg["gpus"])
            self.assertEqual(candidate["parallel"], 1)
            self.assertEqual(candidate["kv_pool_tokens"], 0)
            self.assertEqual(candidate["inference"], {})
            self.assertEqual(native.configuration(candidate, HOST, [GPU, OTHER]), candidate)
            for budget in ("ram_mib", "pinned_mib", "cores"):
                self.assertLessEqual(candidate[budget], cfg[budget])
        rows[0]["config"]["gpus"][0]["gpu"] = 999
        self.assertEqual(rows[1]["config"]["gpus"], cfg["gpus"])
        self.assertEqual(cfg, before)

    def test_inventory_and_unknown_gpu(self):
        self.assertIn("CPU", flash_readiness(HOST, [])["message"])
        self.assertIn("未实测", flash_readiness(HOST, [GPU])["message"])
        cfg = self.cfg()
        for devices in ([], [dict(GPU, sm=60)], [dict(GPU, free_bytes=0)]):
            rows = recommend_flash(HOST, devices, cfg)
            self.assertTrue(all(r["config"] is None for r in rows))
        cfg["gpus"] = []
        self.assertIn("CPU", recommend_flash(HOST, [], cfg)[0]["reason"])

    def test_balanced_uses_ram_only_for_a_verified_spill_reduction(self):
        balanced, _, economy = recommend_flash(HOST, [GPU], self.cfg())
        def preview(cfg):
            return fixture(cfg, disk=0 if cfg["codec_policy"] == "phase" else 2 << 30)
        _, selected = preview_flash(balanced, None, preview)
        self.assertEqual(selected.config, dict(balanced["config"], codec_policy="phase"))
        _, unchanged = preview_flash(economy, None, preview)
        self.assertEqual(unchanged.config, economy["config"])

    def test_streamed_phase_only_when_native_capacity_improves(self):
        offer = recommend_flash(HOST, [GPU], self.cfg())[1]
        for disk, window, expected in [(0, 1024, "phase"), (0, 512, "baseline"),
                                       (3 << 30, 1024, "baseline")]:
            def preview(cfg):
                return fixture(cfg, disk=disk, window=window) if cfg["codec_policy"] == "phase" else fixture(cfg)
            chosen, result = preview_flash(offer, None, preview)
            self.assertEqual(result.config["codec_policy"], expected)
            self.assertEqual(result.config, chosen["config"])
            self.assertIn("未测量", chosen["reason"])

    def test_explicit_local_rt_and_boost_only_after_native_admission(self):
        devices = [OTHER, GPU]
        cfg = self.cfg(devices)
        with TemporaryDirectory() as draft:
            cfg["inference"] = dict(model_id=native.FLASH, graph=True, checkpoint_mib=256, draft_dir=draft)
            no_files = recommend_flash(HOST, devices, cfg)
            self.assertFalse(no_files[1]["config"]["inference"])
            for name in ("dense.txt", "dense.bin", "experts.txt", "experts.bin"):
                (Path(draft) / name).touch()
            rows = recommend_flash(HOST, devices, cfg)
            self.assertFalse(rows[0]["config"]["inference"])
            self.assertFalse(rows[2]["config"]["inference"])
            offer = rows[1]
            for boost, expected in [(False, "strict"), (True, native.FLASH_IQ)]:
                _, result = preview_flash(offer, None, lambda c: fixture(c, full=True), boost=boost)
                self.assertTrue(result.plan["mtp_max"])
                self.assertEqual(result.plan["matmul"], expected)
            _, result = preview_flash(offer, None, lambda c: fixture(c), boost=True)
            self.assertFalse(result.plan["mtp_max"])
            self.assertEqual(result.plan["matmul"], "strict")

    def test_fast_preserves_requested_rt_chain_or_explains_single_step(self):
        cards = [GPU, dict(OTHER, sm=89)]
        cfg = self.cfg(cards)
        with TemporaryDirectory() as draft:
            for name in ("dense.txt", "dense.bin", "experts.txt", "experts.bin"):
                (Path(draft) / name).touch()
            cfg["inference"] = dict(model_id=native.FLASH, graph=True, checkpoint_mib=256,
                                    draft_dir=draft, rt_chain="auto")
            offer = recommend_flash(HOST, cards, cfg)[1]

            def preview(c):
                result = fixture(c, full=True)
                if c["inference"].get("rt_chain"):
                    result.plan.update(mtp_max=2, adaptive_mtp=True, flash_rt_max_proposals=2,
                                       resident_expert_layers=48)
                return result

            _, fast = preview_flash(offer, None, preview, boost=True)
            self.assertEqual(fast.config["inference"]["rt_chain"], "auto")
            fallback, fast = preview_flash(offer, None, lambda c: fixture(c, full=True), boost=True)
            self.assertEqual(fast.plan["mtp_max"], 1)
            self.assertIn("改试 RT 单步", fallback["reason"])
            self.assertNotIn("rt_chain", fast.config["inference"])

    def test_optional_rejection_not_fatal_failure(self):
        offer = recommend_flash(HOST, [GPU], self.cfg())[1]
        def preview(cfg):
            if cfg["inference"]:
                raise native.Error("engine_error", "Flash graph needs resident experts")
            return fixture(cfg, full=True)
        _, result = preview_flash(offer, None, preview)
        self.assertFalse(result.plan["graph"])
        def unexpected(cfg):
            if cfg["inference"]:
                raise native.Error("engine_error", "could not read model file")
            return fixture(cfg, full=True)
        with self.assertRaises(native.Error):
            preview_flash(offer, None, unexpected)

    def test_real_engine_format_for_resource_rejection(self):
        rows = recommend_flash(HOST, [GPU], self.cfg())
        balanced = fixture(rows[0]["config"])
        def rejected(cfg):
            raise native.Error("engine_error", "ae: Flash resource budgets cannot fit the requested layers, context and experts")
        chosen, result = preview_flash(rows[1], balanced, rejected)
        self.assertIs(result, balanced)
        self.assertIn("保留均衡档", chosen["reason"])
        with self.assertRaises(native.Error):
            preview_flash(rows[1], None, rejected)

    def test_plan_mismatch_rejected(self):
        cfg = recommend_flash(HOST, [GPU], self.cfg())[0]["config"]
        for field, value in (("model_id", native.QWEN), ("parallel", 2), ("kv_pool_tokens", 1),
                             ("context_per_lane", 1024), ("host_weights", 64 << 30),
                             ("peak_pinned_bytes", 128 << 20), ("mtp_max", 1),
                             ("cpu_gate_slots", 1), ("vram_bytes", 1)):
            with self.subTest(field=field):
                result = fixture(cfg)
                result.plan[field] = value
                with self.assertRaises(native.Error):
                    check_flash_plan(cfg, result.plan)
        result = fixture(cfg)
        result.plan["stages"][0]["gpu"] = 99
        with self.assertRaises(native.Error):
            check_flash_plan(cfg, result.plan)


if __name__ == "__main__":
    unittest.main()
