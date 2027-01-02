"""Cross-version reads of the first public Studio writer's synthetic presets."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from tools import studio_presets as presets, studio_runtime as native


FIXTURE = Path(__file__).parent / "reference/studio_migration/first-public-snapshot.json"
CARDS = [dict(gpu=i, name=f"synthetic GPU {name}", pci=f"0{i+1}:00.0",
              sm=89, vram_bytes=16 << 30) for i, name in enumerate("AB")]
REMAPPED = [dict(card, gpu=1-card["gpu"]) for card in reversed(CARDS)]
# The historical grant contract must not shrink if the current LIMITS tuple does.
OLD_LIMITS = ("ram_mib", "pinned_mib", "reserve_mib", "cores", "context", "max_tokens", "parallel", "kv_pool_tokens")


class MigrationTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.model = self.root / "权重 data"
        self.model.mkdir()
        self.parts = [self.model / f"synthetic-{i:05d}-of-00002.gguf" for i in (1, 2)]
        for i, part in enumerate(self.parts, 1):
            part.write_bytes(f"synthetic shard {i}".encode())
        draft = self.root / "draft local"
        draft.mkdir()
        self.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        entries = self.fixture["deployments"]
        # Recreate the historical path/size/mtime digest, not current weights_key().
        stamps = [[os.path.normcase(str(part)), part.stat().st_size, part.stat().st_mtime_ns]
                  for part in self.parts]
        encoded = json.dumps(stamps, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        key = hashlib.sha256(encoded.encode()).hexdigest()
        for entry in entries.values():
            cfg = entry["config"]
            self.assertEqual(cfg["weights"], "${WEIGHTS}")
            cfg["weights"] = str(self.parts[0])
            self.assertEqual(entry["weights_key"], "${WEIGHTS_KEY}")
            entry["weights_key"] = key
            if "draft_dir" in cfg.get("inference", {}):
                self.assertEqual(cfg["inference"]["draft_dir"], "${DRAFT_DIR}")
                cfg["inference"]["draft_dir"] = str(draft)
        self.store = presets.Presets(self.root / "state")
        self.store.file.parent.mkdir()
        self.store.file.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
        self.original = self.store.file.read_bytes()

    def assert_limits(self, config, name):
        expected = self.fixture["portable"][name]
        self.assertEqual({k: config[k] for k in OLD_LIMITS}, {k: expected[k] for k in OLD_LIMITS})

    def test_read_reordered_devices_and_resave_legacy_preferences(self):
        old_intents = self.fixture["portable"]
        self.assertEqual({entry["name"]: entry["portable"] for entry in self.store.catalog()}, old_intents)
        for name in old_intents:
            # Original placement as well as changed ordinals must retain the
            # old grant order: a sorted-by-ordinal result is not equivalent.
            original, _, offer = self.store.prepare(name, CARDS)
            self.assertIsNone(offer)
            self.assert_limits(original, name)
            self.assertEqual(original["gpus"], self.fixture["deployments"][name]["config"]["gpus"])
            config, _, offer = self.store.prepare(name, REMAPPED)
            self.assertIsNone(offer)
            self.assert_limits(config, name)
            self.assertEqual(config["weights"], str(self.parts[0]))
            self.assertEqual(config["gpus"], [dict(gpu=1-grant["gpu"], vram_mib=grant["vram_mib"])
                             for grant in self.fixture["deployments"][name]["config"]["gpus"]])
            if name == "Bonsai legacy":
                self.assertEqual(config["inference"], dict(model_id=native.BONSAI27, mtp="auto", lookup=31))
            else:
                self.assertTrue(config["inference"]["rt_chain"])
                self.assertNotIn("matmul", config["inference"])
                self.assertEqual(config["kv_format"], "adaptive")
            imported, _ = presets.migrate(old_intents[name])
            self.assert_limits(imported, name)
            self.assertEqual((imported["weights"], imported["gpus"], imported["port"]), ("", [], 0))
            if name == "Flash legacy":
                self.assertEqual(imported["kv_format"], "f32")
                self.assertEqual(imported["inference"], dict(model_id=native.FLASH, graph=True, checkpoint_mib=640, draft_dir=""))
            else:
                self.assertEqual(imported["inference"], config["inference"])
            imported.update(weights=config["weights"], gpus=config["gpus"])
            current = presets.Presets(self.root / "new state")
            current.save(name, imported, old_intents[name]["model_id"], REMAPPED)
            exported = {entry["name"]: entry["portable"] for entry in current.catalog()}[name]
            expected = dict(old_intents[name], kv_format="f32")
            if name == "Flash legacy":
                self.assertIn("matmul", expected["inference"])
                expected["inference"] = {k: v for k, v in expected["inference"].items() if k != "matmul"}
            self.assertEqual(exported, expected)
            self.assertEqual(current.load(name, REMAPPED)[0], imported)
        self.assertEqual(self.store.file.read_bytes(), self.original)

    def test_missing_device_and_model_fail_closed_without_budget_changes(self):
        name = "Flash legacy"
        replacement = [CARDS[0], dict(CARDS[1], name="different GPU in same slot")]
        # A legacy record has no capacity identity, but the new inventory
        # must reject even a matching PCI/name if the saved grant cannot fit.
        reduced_capacity = [dict(CARDS[0], vram_bytes=8 << 30), CARDS[1]]
        for scenario, devices in (("missing", CARDS[:1]), ("replacement", replacement),
                                  ("smaller capacity", reduced_capacity)):
            with self.subTest(scenario=scenario):
                config, _, offer = self.store.prepare(name, devices, lambda _: "synthetic-local-measurement")
                self.assertIsNone(offer)
                self.assert_limits(config, name)
                self.assertEqual(config["gpus"], [])
                self.assertEqual(config["kv_format"], "f32")
                self.assertEqual(config["inference"], dict(model_id=native.FLASH, graph=True,
                                                          checkpoint_mib=640, draft_dir=""))
        missing = self.parts[1].rename(self.root / "missing.gguf")
        config, _, offer = self.store.prepare(name, CARDS, lambda _: "synthetic-local-measurement")
        self.assertIsNone(offer)
        self.assert_limits(config, name)
        self.assertEqual((config["weights"], config["inference"], config["codec_policy"], config["kv_format"]),
                         ("", {}, "baseline", "f32"))
        missing.rename(self.parts[1])
        self.model.rename(self.root / "moved weights")
        config, _, offer = self.store.prepare(name, CARDS, lambda _: "synthetic-local-measurement")
        self.assertIsNone(offer)
        self.assert_limits(config, name)
        self.assertEqual((config["weights"], config["inference"], config["codec_policy"], config["kv_format"]),
                         ("", {}, "baseline", "f32"))
        self.assertEqual(config["gpus"], self.fixture["deployments"][name]["config"]["gpus"])
        self.assertEqual(self.store.file.read_bytes(), self.original)
