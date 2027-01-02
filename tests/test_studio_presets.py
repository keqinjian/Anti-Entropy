"""Local Studio presets; only temporary metadata fixtures, no model or engine."""
import json
from pathlib import Path
import tempfile
import unittest

from tools import studio_presets as presets, studio_runtime as native
from tools.gguf_files import model_files


CARDS = [dict(gpu=i, name="GPU", pci=f"0{i}:00.0", sm=89, vram_bytes=16 << 30) for i in range(2)]


class PresetTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = presets.Presets(self.root / "新配置")
        self.model = self.root / "main.gguf"
        self.model.write_bytes(b"fixture")
        self.config = native.defaults({}, CARDS, str(self.model))

    def test_changed_weights_reset_only_model_settings(self):
        cfg = dict(self.config, kv_format="adaptive", inference=dict(model_id=native.QWEN, matmul="guarded"))
        self.store.save("长文", cfg, native.QWEN, CARDS, boost_key="matched")
        restored, _, offer = self.store.prepare("长文", CARDS, lambda _: "matched")
        self.assertEqual((restored["kv_format"], offer["matmul"]), ("adaptive", "guarded"))
        self.model.write_bytes(b"replacement")
        restored, notes, offer = self.store.prepare("长文", CARDS, lambda _: "matched")
        self.assertIsNone(offer)
        self.assertEqual(restored, self.config)
        self.assertIn("权重已变化", "".join(notes))

    def test_single_shard_selection_binds_both_files(self):
        pair = [self.root / f"权重-{i:05d}-of-00002.gguf" for i in (1, 2)]
        for path in pair:
            path.touch()
        for selected, other in (pair, pair[::-1]):
            cfg = dict(self.config, weights=str(selected), kv_format="adaptive")
            self.store.save(selected.name, cfg, native.QWEN, CARDS)
            self.model.write_bytes(b"unrelated")
            self.assertEqual(self.store.load(selected.name, CARDS)[0], cfg)
            other.write_bytes(b"replaced")
            self.assertEqual(self.store.load(selected.name, CARDS)[0]["kv_format"], "f32")
        pair[0].rename(self.root / "moved.gguf")
        self.assertEqual(self.store.load(pair[1].name, CARDS)[0]["weights"], "")

    def test_directory_selection_tracks_the_same_files_as_the_engine(self):
        root = self.root / "模型"
        root.mkdir()
        first, second = [root / f"模型-{i:05d}-of-00002.gguf" for i in (1, 2)]
        first.touch()
        second.touch()
        cfg = dict(self.config, weights=str(root))
        self.store.save("双分片", cfg, native.QWEN, CARDS)
        self.assertEqual(self.store.load("双分片", CARDS)[0]["weights"], str(root))
        for extra in ("model.safetensors.index.json", "other.safetensors", "other.gguf"):
            path = root / extra
            path.touch()
            self.assertFalse(self.store.load("双分片", CARDS)[0]["weights"])
            self.assertEqual(model_files(second), [first, second])
            path.unlink()
        first.unlink()
        self.assertFalse(self.store.load("双分片", CARDS)[0]["weights"])

    def test_missing_draft_drops_rt_dependencies_and_preserves_budget(self):
        draft = self.root / "rt"
        grants = [dict(gpu=i, vram_mib=8192+i) for i in range(2)]
        opts = dict(model_id=native.FLASH, graph=True, checkpoint_mib=640, turn_cache=True)
        for name, flags in [("双流", dict(duet=True)), ("双步", dict(rt_chain=True, ahead=True))]:
            draft.mkdir()
            cfg = dict(self.config, codec_policy="phase", gpus=grants,
                       inference=dict(opts, draft_dir=str(draft), matmul=native.FLASH_IQ, **flags))
            self.store.save(name, cfg, native.FLASH, CARDS, boost_key="matched")
            draft.rename(self.root / name)
            restored, notes, offer = self.store.prepare(name, CARDS, lambda _: "matched")
            self.assertIsNone(offer)
            self.assertIn("RT 草稿目录", "".join(notes))
            self.assertEqual(restored["gpus"], grants)
            self.assertEqual(restored["inference"], dict(opts, draft_dir=""))
            native.configuration(restored, {}, CARDS)
        self.model.rename(self.root / "moved.gguf")
        restored, _ = self.store.load("双流", CARDS)
        self.assertEqual(restored, dict(self.config, weights="", gpus=grants))

    def test_invalid_entries_do_not_hide_other_presets_or_raise_limits(self):
        self.store.save("valid", self.config, native.QWEN, CARDS)
        entries = self.store.read()
        valid = entries["valid"]
        valid.pop("weights_key")  # A local preset written by a previous release.
        entries["retired"] = dict(valid, config=dict(valid["config"], inference={"model_id": "removed"}))
        entries["larger"] = dict(valid, devices=[dict(valid["devices"][0], vram_mib=32000)])
        self.store.file.write_text(json.dumps(entries), encoding="utf-8")
        warnings = []
        self.assertEqual([p["name"] for p in self.store.catalog(warnings)], ["valid"])
        self.assertEqual([w["code"] for w in warnings], ["invalid_preset"] * 2)
        self.assertEqual(self.store.load("valid", CARDS)[0], self.config)
        with self.assertRaises(native.Error):
            self.store.load("larger", CARDS)
        self.store.save("new", self.config, native.QWEN, CARDS)
        self.assertEqual(self.store.read()["larger"], entries["larger"])

    def test_portable_flash_does_not_enable_experimental_compute(self):
        cfg = dict(self.config, codec_policy="phase-fused", kv_format="adaptive",
                   inference=dict(model_id=native.FLASH, graph=True, checkpoint_mib=640))
        self.store.save("flash", cfg, native.FLASH, CARDS)
        intent = self.store.catalog()[0]["portable"]
        self.assertNotIn("weights_key", intent)
        restored, notes = presets.migrate(intent)
        self.assertEqual((restored["codec_policy"], restored["kv_format"]), ("phase", "f32"))
        self.assertIn("融合计算", "".join(notes))
        self.assertEqual(restored["inference"]["checkpoint_mib"], 640)
        self.assertEqual((restored["weights"], restored["gpus"]), ("", []))

    def test_lost_peer_clears_rt_and_precision_for_live_and_saved_configs(self):
        opts = dict(model_id=native.FLASH, graph=True, checkpoint_mib=768, turn_cache=True,
                    draft_dir=str(self.root), duet=True, matmul=native.FLASH_IQ)
        cfg = dict(self.config, gpus=[dict(gpu=i, vram_mib=8192) for i in (1, 0)],
                   codec_policy="phase-fused", inference=opts)
        self.store.save("lost", cfg, native.FLASH, CARDS, boost_key="local")
        recovered, notes, offer = self.store.prepare("lost", CARDS[:1], lambda _: "local")
        self.assertEqual(recovered, native.unbind_devices(cfg, []))
        self.assertIsNone(offer)
        self.assertIn("RT 草稿", "".join(notes))
        self.assertEqual(recovered["gpus"], [])
        self.assertEqual(recovered["codec_policy"], "phase")
        self.assertEqual(recovered["inference"], dict(model_id=native.FLASH, graph=True,
                                                     checkpoint_mib=768, turn_cache=True, draft_dir=""))
        native.configuration(dict(recovered, gpus=cfg["gpus"][1:]), {}, CARDS[:1])
        self.assertTrue(opts["duet"])

    def test_legacy_draft_and_binding_checked_before_default_options_collapse(self):
        cfg = dict(self.config, bonsai_mtp="auto", bonsai_lookup=7)
        self.store.save("legacy", cfg, native.BONSAI27, CARDS)
        restored, _ = self.store.load("legacy", CARDS)
        self.assertEqual(restored["inference"], dict(model_id=native.BONSAI27, mtp="auto", lookup=7))
        with self.assertRaises(native.Error):
            native.normalize(dict(cfg, inference=None))
        entry = self.store.read()["legacy"]
        for config in (cfg, dict(self.config, inference=dict(model_id=native.FLASH))):
            with self.subTest(config=config), self.assertRaises(native.Error):
                presets.saved_config(dict(entry, model_id=native.QWEN, config=config))

    def test_presets_and_previews_reject_the_same_invalid_grants(self):
        grant = self.config["gpus"][0]
        for change in (dict(gpus=[grant, grant]), dict(gpus=[dict(grant, gpu=True)]),
                       dict(gpus=[dict(grant, gpu=7)]), dict(reserve_mib=16384),
                       dict(gpus=None, inference=dict(model_id=native.QWEN, matmul="guarded"))):
            cfg = dict(self.config, **change)
            with self.subTest(change=change):
                with self.assertRaises(native.Error) as preview:
                    native.configuration(cfg, {}, CARDS)
                with self.assertRaises(native.Error) as saved:
                    self.store.save("invalid", cfg, native.QWEN, CARDS)
                self.assertEqual(preview.exception.code, saved.exception.code)
