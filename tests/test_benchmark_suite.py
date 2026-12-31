"""Freeze the public exercises and check admission with tiny local stand-ins."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import benchmark_suite as suite


class PublicTasksTest(unittest.TestCase):
    def test_v1_utf8(self):
        self.assertEqual((suite.SUITE, suite.MAX_TOKENS, suite.WARMUP),
                         ("qwen4-code-v1", 128, "只回答 3+4 的结果。"))
        self.assertEqual([(hashlib.sha256(p.encode("utf-8")).hexdigest(), key) for p, key in suite.tasks()], [
            ("b4dfc2b7054c0c67da806e7ccb2c3e681b4f4d81d19caac3455b535c4b49ad24", "RX-724"),
            ("8cd3b44beb935fa1c0219da674a7863c8ff4976db6e821b0be21ec83bd6d0b6f", "7826"),
        ])

    def test_first_line_only(self):
        self.assertTrue(suite.passed("**RX-724**\r\n与 RX-519 同时过账。", "RX-724"))
        self.assertTrue(suite.passed("答案：７８２６\nF70 已撤销。", "7826"))
        for answer in ("", "7831\n曾为 7826", "7826 或 7831", "17826", "78260"):
            self.assertFalse(suite.passed(answer, "7826"))
        self.assertFalse(suite.passed("RX-7240", "RX-724"))


class WeightCheckTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "本机私人目录"
        self.folder.mkdir()
        shards = []
        for i, (name, _, _) in enumerate(suite.SHARDS):
            data = bytes([i]) * 12
            (self.folder / name).write_bytes(data)
            shards.append((name, len(data), hashlib.sha256(data).hexdigest()))
        self.first, self.second = (self.folder / part[0] for part in shards)
        stub = patch.multiple(suite, SHARDS=tuple(shards), BLOCK=4)
        stub.start()
        self.addCleanup(stub.stop)

    def test_path_matches_engine_selection(self):
        suite.verify_weights(self.folder, lambda: None)()
        for name in ("another.gguf", "other.safetensors", "model.safetensors.index.json"):
            extra = self.folder / name
            extra.touch()
            with self.assertRaises(ValueError):
                suite.verify_weights(self.folder, lambda: None)
            suite.verify_weights(self.second, lambda: None)()
            extra.unlink()

    def test_missing_short_and_same_size_corruption(self):
        self.second.unlink()
        with self.assertRaises(ValueError) as missing:
            suite.verify_weights(self.first, lambda: None)
        self.assertNotIn(self.folder.name, str(missing.exception))
        self.second.write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "大小"):
            suite.verify_weights(self.first, lambda: None)
        self.second.write_bytes(b"\x01" * 11 + b"x")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            suite.verify_weights(self.folder, lambda: None)

    def test_cancel_mid_shard(self):
        calls = 0

        def check():
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("cancel")

        with self.assertRaisesRegex(RuntimeError, "cancel"):
            suite.verify_weights(self.folder, check)

    def test_recheck_after_measurement(self):
        recheck = suite.verify_weights(self.second, lambda: None)
        os.utime(self.first, (1700000000, 1700000000))
        with self.assertRaisesRegex(ValueError, "变化"):
            recheck()
        recheck = suite.verify_weights(self.second, lambda: None)
        replacement = self.folder / "copy"
        replacement.write_bytes(self.first.read_bytes())
        os.utime(replacement, (1700000000, 1700000000))
        replacement.replace(self.first)
        with self.assertRaisesRegex(ValueError, "变化"):
            recheck()
