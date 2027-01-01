"""Check first-run Bunny proposals and grants without a native process."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import bunny, studio_bunny, studio_recommend, studio_runtime as native


class QuickPolicyTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.ae, weights = self.root / "ae", self.root / "model.gguf"
        self.ae.touch()
        weights.touch()
        self.host = dict(physical_cores=8, available_bytes=48 << 30)
        self.cards = [dict(gpu=0, pci="01:00.0", sm=89, vram_bytes=48 << 30)]
        self.source = native.defaults(self.host, self.cards, str(weights))

    def trial(self, config):
        cfg = native.configuration(config, self.host, self.cards)
        workspace = studio_bunny.Workspace(self.root, self.ae, cfg, self.cards)
        with patch.dict("os.environ", CUDA_VISIBLE_DEVICES="0"):
            args = workspace.arguments("trial", dict(quick=True), v2=True)
        self.assertEqual((args.goal, args.search, args.seconds, args.max_runs, args.recheck),
                         ("complete", "active", 180, 6, False))
        self.assertEqual(args.kv_format, "f32")
        self.assertEqual(args.vram_mib, cfg["gpus"][0]["vram_mib"])
        for key in native.LIMITS:
            self.assertEqual(getattr(args, key), cfg[key])
        return args

    def test_resident_fast_keeps_the_window_and_the_owners_arithmetic(self):
        fast = studio_recommend.recommend(self.host, self.cards, self.source)[1]["config"]
        strict = self.trial(fast)
        self.assertEqual(strict.matmul, "strict")
        explicit = self.trial(dict(fast, inference=dict(fast["inference"], matmul="guarded")))
        self.assertEqual(explicit.matmul, "boost")
        for args in (strict, explicit):
            self.assertEqual(args.fixed_recipe, bunny.WIDE_CACHE)
            plan = dict(parallel=1, prefill_window=4096, adaptive_mtp=True, mtp_max=2, lookup_max=7,
                        bunny_capabilities=dict(window=[1024, 4096], cache=["auto"], mtp=["0", "2", "auto"],
                                                lookup=[0, 7]))
            names = bunny.recipe.propose(plan, args.goal, None, "", args.fixed_recipe)
            self.assertIn("v2:cache=auto,lookup=7,mtp=2,window=4096", names)

    def test_streamed_balanced_keeps_small_pin_and_live_vram_limit(self):
        self.cards[0]["free_bytes"] = 8 << 30
        base = studio_recommend.recommend(self.host, self.cards, self.source)[0]["config"]
        args = self.trial(base)
        self.assertEqual((args.matmul, args.vram_mib, args.pinned_mib), ("strict", 8 * 1024 - 256, 128))
        plan = dict(parallel=1, prefill_window=1024, codec_policy="baseline", max_expert_h2d_per_step=1,
                    lookup_max=0, bunny_capabilities=dict(codec=["elastic"], mtp=["0", "2"], lookup=[0]))
        self.assertIn("v2:codec=elastic", bunny.recipe.propose(plan, args.goal, None, ""))
