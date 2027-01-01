"""Synthetic headers only. The reported 78 GiB payload is never allocated."""
from contextlib import contextmanager
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_gguf_qwen4 import directory, tensor
from tools import doctor, gguf_flash as flash, gguf_qwen4, studio_models, studio_recommend, studio_weights


def flash_metadata():
    # Geometry mirrors the test release; use placeholder tokenizer strings
    # because admission checks only the descriptor counts, not token content.
    return {
        "general.architecture": "qwen4exp", "general.file_type": 26, "general.name": "PRIVATE",
        **{"qwen4exp." + key: value for key, value in flash.GEOMETRY.items()},
        "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen4exp.ple.eos_token_id": 248044,
        "qwen4exp.ple.layer_multipliers": pack("<IIQ3Q", 9, 10, 3, 23703573157769, 20109073645365, 8052911324071),
        "qwen4exp.ple.head_offsets": (0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228,
                                     140000297, 160000374, 180000455, 200000548, 220000655,
                                     240000802, 260000955, 280001114, 300001275),
        "qwen4exp.ple.head_vocab_sizes": (20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069,
                                          20000077, 20000081, 20000093, 20000107, 20000147,
                                          20000153, 20000159, 20000161, 20000171),
        "tokenizer.ggml.pre": "qwen35",
        "tokenizer.ggml.tokens": pack("<IIQ", 9, 8, 248320) + bytes(8 * 248320),
        "tokenizer.ggml.token_type": pack("<IIQ", 9, 5, 248320) + bytes(4 * 248320),
        "tokenizer.ggml.merges": pack("<IIQ", 9, 8, 247587) + bytes(8 * 247587),
    }


def synthetic_headers(main_updates=None, tail_updates=None, main_layout=None, tail_layout=None, overlap=False):
    split = {"split.count": 2, "split.tensors.count": 1224}
    metadata = [flash_metadata() | split | {"split.no": 0} | (main_updates or {}),
                split | {"split.no": 1} | (tail_updates or {})]
    layouts = [flash.MAIN_TENSORS if main_layout is None else main_layout,
               {flash.PLE: (20, 160, 320001536)} if tail_layout is None else tail_layout]
    headers, lengths = [], []
    for index, (meta, layout) in enumerate(zip(metadata, layouts)):
        rows, size = [], 0
        for name, (kind, *dims) in layout.items():
            rows.append(tensor(name, kind, dims, 0 if overlap and index == 0 else size))
            block, stride = flash.FLASH_BLOCKS[kind]
            size = (size + prod(dims) // block * stride + 31) & -32
        data = directory(meta, rows)
        headers.append(data)
        lengths.append(((len(data) + 31) & -32) + size)
    return headers, lengths


class FlashDirectoryTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "PRIVATE"
        self.root.mkdir()
        self.first = self.root / "renamed-00001-of-00002.gguf"
        self.second = self.root / "renamed-00002-of-00002.gguf"

    def fixture(self, **updates):
        headers, lengths = synthetic_headers(**updates)
        limit = max(map(len, headers))
        parts = [(self.first, lengths[0]), (self.second, lengths[1])]
        for (path, _), head in zip(parts, headers):
            path.write_bytes(head.ljust(limit, b"\0"))
        return parts, limit

    @contextmanager
    def fixture_sizes(self, parts, limit):
        # Simulate file sizes for portable Windows/Linux tests; mmap remains
        # bounded to the actual fixture headers. No sparse file assumptions.
        sizes = dict(parts)
        real_stat = Path.stat

        def fake_stat(path, *args, **options):
            result = real_stat(path, *args, **options)
            if path not in sizes:
                return result
            fields = list(result)
            fields[6] = sizes[path]
            return os.stat_result(fields)

        with patch.object(Path, "stat", fake_stat), patch.object(flash, "HEADER_LIMIT", limit),                 patch.object(gguf_qwen4, "HEADER_LIMIT", limit), patch.object(doctor.subprocess, "run") as run:
            yield
            run.assert_not_called()

    def check(self, parts, limit, *, path=None, **kwargs):
        with self.fixture_sizes(parts, limit):
            result = doctor.weights_check(path or self.first, **kwargs)
        self.assertNotIn("PRIVATE", json.dumps(result))
        return result

    def test_layout_matches_pinned_public_directory(self):
        # Independent descriptor digest of the 1,223 primary tensor records
        # obtained from the pinned Hugging Face GGUF header (metadata only).
        self.assertEqual(len(flash.MAIN_TENSORS), 1223)
        digest = sha256(json.dumps(sorted(flash.MAIN_TENSORS.items()), separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(digest, "ab6b526be668450abcd91df46f991126b598858fd0973c6f6a1580a63122833e")
        total = sum(prod(dims) // flash.FLASH_BLOCKS[kind][0] * flash.FLASH_BLOCKS[kind][1]
                    for kind, *dims in flash.MAIN_TENSORS.values())
        self.assertEqual(total, 55037268480)
        self.assertEqual(flash.PLE_ROWS * 90, 28800138240)

    def test_model_id_from_both_shards_and_directory(self):
        parts, limit = self.fixture()
        for path in (self.first, self.second, self.root):
            result = self.check(parts, limit, path=path, require_recommendable=True)
            self.assertEqual((result["status"], result["model_id"], result["variant"], result["tensors"]),
                             ("ok", flash.MODEL_ID, flash.VARIANT, 1224))
            self.assertFalse(result["nextn"])
            self.assertEqual(result["shards"], 2)
            self.assertIn("未计算完整哈希", result["message"])
            self.assertEqual(self.check(parts, limit, path=path, require_qwen4=True)["status"], "blocked")

    def test_library_groups_two_shards_into_one_ready_model(self):
        parts, limit = self.fixture()
        with self.fixture_sizes(parts, limit):
            view = studio_models.inventory([str(self.root)], [], initial=str(self.second))
        item, = view["items"]
        self.assertTrue(item["ready"])
        self.assertEqual((item["model_id"], item["variant"], item["quantization"]),
                         (flash.MODEL_ID, flash.VARIANT, "Q8G IQ3_S"))
        self.assertEqual((item["parts"], item["total"], item["bytes"]), (2, 2, sum(x[1] for x in parts)))
        self.assertEqual(item["initial"], str(self.second))

    def test_doctor_selects_model_specific_advice(self):
        host = dict(physical_cores=8, ram_bytes=32 << 30, available_bytes=16 << 30,
                    devices=[dict(gpu=0, name="PRIVATE", sm=75, vram_bytes=8 << 30)])
        with patch.object(studio_recommend, "flash_readiness", create=True,
                          return_value=dict(status="warning", message="Flash advisory")) as advice:
            report = doctor.inventory(json.dumps(host), variant=flash.VARIANT, model_id=flash.MODEL_ID)
        advice.assert_called_once_with(host, host["devices"])
        self.assertEqual(report["message"], "Flash advisory")
        self.assertNotIn("PRIVATE", json.dumps(report))

    def test_catalog_named_model_is_not_confused_with_qwen4(self):
        # A download receipt constrains filenames/sizes even though Doctor
        # structurally recognizes renamed files by metadata.
        self.first = self.root / "flash-00001-of-00002.gguf"
        self.second = self.root / "flash-00002-of-00002.gguf"
        parts, limit = self.fixture()
        old_shards = studio_weights.shards
        names = tuple((path.name, length, "unused") for path, length in parts)

        def shards(variant):
            return names if variant == flash.VARIANT else old_shards(variant)

        with patch.dict(studio_weights.VARIANTS, {flash.VARIANT: "Q8G IQ3_S"}),                 patch.object(studio_weights, "shards", side_effect=shards):
            self.assertEqual(self.check(parts, limit)["variant"], flash.VARIANT)
            truncated = [(self.first, parts[0][1]), (self.second, parts[1][1] - 1)]
            self.assertIn("Flash Next 分片大小", self.check(truncated, limit)["message"])

    def test_missing_or_mixed_shards_not_ready(self):
        parts, limit = self.fixture()
        (self.root / "different.gguf").write_bytes(directory({"general.architecture": "qwen35"}))
        self.assertEqual(self.check(parts, limit, path=self.root)["status"], "blocked")
        self.assertEqual(self.check(parts, limit)["status"], "ok")
        self.second.unlink()
        self.assertIn("分片缺失", self.check(parts, limit)["message"])
        view = studio_models.inventory([str(self.root)], [])
        item = next(item for item in view["items"] if item["weights"] == str(self.first))
        self.assertFalse(item["ready"])
        self.assertIn("缺少第 2 片", item["issue"])

    def test_invalid_metadata_and_wrong_tensor_schedule(self):
        changed = flash.MAIN_TENSORS | {"blk.0.ffn_gate_exps.weight": (22, 2560, 640, 512)}
        removed = dict(flash.MAIN_TENSORS)
        removed.pop("blk.1.ple_conv1d.weight")
        test_cases = (
            ({"main_updates": {"qwen4exp.block_count": 40}}, "架构"),
            ({"main_updates": {"general.file_type": 23}}, "量化"),
            ({"main_updates": {"tokenizer.ggml.pre": "qwen4"}}, "分词器"),
            ({"main_updates": {"qwen4exp.ple.head_offsets": (320001536,) * 16}}, "PLE"),
            ({"main_layout": changed}, "张量"),
            ({"main_layout": removed}, "张量"),
            ({"overlap": True}, "区间"),
            ({"main_updates": {"split.no": 1}}, "分片"),
            ({"tail_updates": {"split.no": 0}}, "分片"),
            ({"tail_updates": {"general.architecture": "qwen35"}}, "分片"),
            ({"tail_updates": {"qwen4exp.expert_count": 256}}, "分片"),
            ({"tail_layout": {flash.PLE: (20, 160, 1)}}, "PLE"),
            ({"tail_layout": {flash.PLE: (8, 160, 320001536)}}, "PLE"),
        )
        for updates, message in test_cases:
            with self.subTest(updates=list(updates), message=message):
                parts, limit = self.fixture(**updates)
                result = self.check(parts, limit)
                self.assertEqual(result["status"], "blocked")
                self.assertIn(message, result["message"])
                self.assertNotIn("model_id", result)

    def test_truncated_ple_is_blocked(self):
        parts, limit = self.fixture()
        parts[-1] = (self.second, parts[-1][1] - 1)
        self.assertIn("截断", self.check(parts, limit)["message"])


if __name__ == "__main__":
    unittest.main()
