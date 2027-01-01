"""First deployment from inventory or selected-device readings, without CUDA."""
from pathlib import Path
import unittest

from tools import studio_runtime as native


class StudioDefaultsTest(unittest.TestCase):
    def test_qwen_desktop_budgets_keep_experts_in_ordinary_ram(self):
        host = dict(physical_cores=16, available_bytes=32 << 30)
        for size in (6, 8, 12, 16, 24, 32):
            cap = size * 1024 - 256
            with self.subTest(size=size):
                card = dict(gpu=3, vram_bytes=size << 30, free_bytes=None)
                cfg = native.defaults(host, [card], str(Path(__file__).parent))
                self.assertEqual(cfg["gpus"], [dict(gpu=3, vram_mib=cap)])
                self.assertEqual((cfg["pinned_mib"], cfg["reserve_mib"], cfg["cores"]), (128, 256, 4))
                self.assertGreaterEqual(cfg["ram_mib"], 40 * 630 + 256 + cfg["pinned_mib"])
                self.assertLessEqual(cfg["ram_mib"], 26 * 1024)
                args = native.serve_args("ae", cfg, model_id=native.QWEN)
                for option, value in (("--matmul", "strict"), ("--kv-format", "f32"), ("--parallel", "1"),
                                      ("--gpu", "3"), ("--vram-mib", str(cap))):
                    self.assertEqual(args[args.index(option) + 1], value)
                self.assertEqual((cfg["codec_policy"], cfg["inference"]), ("baseline", {}))

    def test_capacity_then_architecture_and_live_headroom(self):
        old = dict(gpu=0, sm=70, vram_bytes=24 << 30)
        new = dict(gpu=2, sm=89, vram_bytes=(16 << 30) - (8 << 20))
        self.assertEqual(native.defaults({}, [new, old])["gpus"][0]["gpu"], 0)
        old["free_bytes"] = 15 << 30
        self.assertEqual(native.defaults({}, [old, new])["gpus"], [dict(gpu=2, vram_mib=16 * 1024 - 8 - 256)])
        new["free_bytes"] = 9 << 30
        self.assertEqual(native.defaults({}, [new])["gpus"], [dict(gpu=2, vram_mib=9 * 1024 - 256)])
        self.assertEqual(native.gpu_budget_mib(dict(new, free_bytes=32 << 30), 1024), 15 * 1024 - 8)
        self.assertEqual(native.defaults({}, [dict(old, free_bytes=0), dict(new, free_bytes=256 << 20)])["gpus"], [])

    def test_low_memory_and_explicit_grants(self):
        host = dict(physical_cores=2, available_bytes=6 << 30)
        cards = [dict(gpu=i, vram_bytes=size << 30) for i, size in enumerate((8, 24))]
        cfg = native.defaults(host, cards, str(Path(__file__).parent.resolve()))
        self.assertEqual((cfg["ram_mib"], cfg["cores"]), (3072, 2))
        manual = dict(cfg, gpus=[dict(gpu=0, vram_mib=4500)], ram_mib=2048, pinned_mib=64, reserve_mib=768)
        self.assertEqual(native.configuration(manual, host, cards), manual)
