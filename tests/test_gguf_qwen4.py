"""Offline GGUF directories. No native engine, tokenizer implementation or weight data."""
import json
from math import prod
from pathlib import Path
from struct import pack
import tempfile
import unittest
from unittest.mock import patch

from tools import doctor, gguf_qwen4 as gguf


def string(value):
    return pack("<Q", len(value)) + value.encode()


def entry(key, value):
    if isinstance(value, bytes):
        payload = value
    elif isinstance(value, str):
        payload = pack("<I", 8) + string(value)
    elif isinstance(value, tuple):
        payload = pack("<IIQ", 9, 4, len(value)) + pack(f"<{len(value)}I", *value)
    elif isinstance(value, float):
        payload = pack("<If", 6, value)
    else:
        payload = pack("<II", 4, value)
    return string(key) + payload


def directory(meta, tensors=()):
    return (pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta))
            + b"".join(entry(k, v) for k, v in meta.items()) + b"".join(tensors))


def tensor(name, kind, dims, offset=0):
    return string(name) + pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, offset)


def manual_gguf(index=None, *, kind=0):
    """Small, structurally valid generic model (or complete shard)."""
    meta = {"general.architecture": "qwen35"}
    if index is not None:
        meta.update({"split.count": 2, "split.no": index, "split.tensors.count": 2})
    head = directory(meta, [tensor(f"weight{index}", kind, (1,))])
    return head.ljust((len(head) + 31) & -32, b"\0") + bytes(4)


def qwen_metadata():
    fields = {
        "block_count": 41, "embedding_length": 2048, "expert_count": 256, "expert_used_count": 8,
        "expert_feed_forward_length": 512, "expert_shared_feed_forward_length": 512,
        "attention.head_count": 16, "attention.head_count_kv": 2,
        "attention.key_length": 256, "attention.value_length": 256,
        "hyper_connection.count": 4, "hyper_connection.low_rank": 256,
        "nextn_predict_layers": 1, "full_attention_interval": 4, "attention.indexer.top_k": 2048,
        "attention.recurrent_layers": (1, 1, 1, 0) * 10 + (0,),
        "rope.dimension_count": 64, "rope.freq_base": 1e7, "attention.layer_norm_rms_epsilon": 1e-6,
        "ple.layers": (1,), "ple.ngram_size": 3, "ple.eos_token_id": 248044,
        "ple.layer_multipliers": (1, 2, 3), "ple.head_offsets": tuple(range(16)),
        "ple.head_vocab_sizes": (1,) * 16,
    }
    return {
        "general.architecture": "qwen4exp", "general.file_type": 18, "general.name": "PRIVATE",
        **{"qwen4exp." + name: value for name, value in fields.items()},
        "tokenizer.ggml.pre": "qwen4",
        "tokenizer.ggml.tokens": pack("<IIQ", 9, 8, 248320) + bytes(8 * 248320),
        "tokenizer.ggml.token_type": pack("<IIQ", 9, 5, 248320) + bytes(4 * 248320),
        "tokenizer.ggml.merges": pack("<IIQ", 9, 8, 247587) + bytes(8 * 247587),
    }


class QwenDirectoryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.model = Path(temp.name) / "PRIVATE.gguf"

    def blocked(self, data, reason):
        self.model.write_bytes(data)
        result = doctor.weights_check(self.model)
        self.assertEqual(result["status"], "blocked")
        self.assertIn(reason, result["message"])
        self.assertNotIn("PRIVATE", json.dumps(result))

    def test_complete_shards_and_one_byte_truncation(self):
        self.check_shards("q6_k_xl", file_type=18, ple=8, row_bytes=136, total=52200480256)
        self.check_shards("iq3_xxs", file_type=23, ple=20, row_bytes=72, total=28811116032)

    def check_shards(self, variant, *, file_type, ple, row_bytes, total):
        first, second = self.model, self.model.with_name("PRIVATE2.gguf")
        split = {"split.count": 2, "split.tensors.count": 912}
        rows, size = [], 0
        for name, (kind, *dims) in gguf.LAYOUTS[variant].items():
            if name == "per_layer_token_embd.weight":
                continue
            rows.append(tensor(name, kind, dims, size))
            block, stride = gguf.BLOCKS[kind]
            size += prod(dims) // block * stride
        table = tensor("per_layer_token_embd.weight", ple, (128, 160003584))
        self.assertEqual((len(rows), size + row_bytes * 160003584), (911, total))
        head = directory(qwen_metadata() | split | {"split.no": 0, "general.file_type": file_type}, rows)
        tail = directory(split | {"split.no": 1}, [table])
        first.write_bytes(head)
        second.write_bytes(tail.ljust(len(head), b"\0"))
        length = ((len(head) + 31) & -32) + size
        # Simulate the payload sizes while mapping only the small test fixtures.
        with patch.object(gguf, "HEADER_LIMIT", len(head)):
            end = 192 + row_bytes * 160003584
            self.assertEqual(gguf.identify([(first, length), (second, end)]), variant)
            with self.assertRaisesRegex(gguf.Incompatible, "截断"):
                gguf.matches([(first, length), (second, end-1)])

    def test_iq3_mixed_types_are_layer_specific(self):
        meta = qwen_metadata() | {"general.file_type": 23}
        for name, kind, dims, reason in (
                ("blk.8.ffn_gate_exps.weight", 18, (2048, 512, 256), "专家"),
                ("blk.16.ffn_down_exps.weight", 23, (512, 2048, 256), "专家"),
                ("blk.40.ffn_up_exps.weight", 8, (2048, 512, 256), "NextN"),
                ("per_layer_token_embd.weight", 8, (128, 160003584), "PLE")):
            with self.subTest(name=name):
                self.blocked(directory(meta, [tensor(name, kind, dims)]), reason)

    def test_quantization_shape_duplicates_and_ranges(self):
        meta = qwen_metadata()
        row = tensor("token_embd.weight", 8, (2048, 248320))
        for rows, reason in [
            ([tensor("blk.39.ffn_up_exps.weight", 8, (2048, 512, 256))], "Q6_K"),
            ([tensor("blk.40.ffn_down_exps.weight", 14, (512, 2048, 256))], "NextN"),
            ([tensor("per_layer_token_embd.weight", 8, (128, 1))], "PLE"),
            ([tensor("PRIVATE", 8, (2048, 512))], "名称"),
            ([row, row], "重复"),
            ([tensor("blk.0.ssm_a", 0, (32,)), tensor("blk.0.ssm_dt.bias", 0, (32,))], "区间"),
        ]:
            with self.subTest(reason=reason):
                self.blocked(directory(meta, rows) + bytes(256), reason)

    def test_metadata_and_internal_split_number(self):
        meta = qwen_metadata()
        for updates, reason in [
            ({"qwen4exp.block_count": 40}, "架构"),
            ({"general.file_type": 15}, "量化"),
            ({"tokenizer.ggml.tokens": (8, 248320)}, "分词器"),
            ({"qwen4exp.ple.head_offsets": (160003584,) * 16}, "PLE"),
            ({"split.count": 2, "split.no": 1, "split.tensors.count": 912}, "分片"),
            ({}, "缺少"),
        ]:
            with self.subTest(reason=reason):
                self.blocked(directory(meta | updates), reason)
        self.blocked(directory({"PRIVATE": pack("<IIQQ", 9, 8, 1, 2**64 - 1)}), "元数据")

    def test_other_models_keep_their_own_admission(self):
        flash = {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 512,
                 "qwen4exp.embedding_length": 2560}
        self.model.write_bytes(directory(flash))
        result = doctor.weights_check(self.model)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("Flash Next", result["message"])
        self.assertNotIn("model_id", result)
        self.assertEqual(doctor.weights_check(self.model, require_qwen4=True)["status"], "blocked")
        self.model.write_bytes(manual_gguf())
        result = doctor.weights_check(self.model)
        self.assertEqual(result["status"], "ok")
        self.assertNotIn("model_id", result)
        self.assertEqual(doctor.weights_check(self.model, require_qwen4=True)["status"], "blocked")
        self.assertEqual(doctor.weights_check(self.model, require_recommendable=True)["status"], "blocked")

    def test_generic_manual_models_check_structure_without_claiming_compatibility(self):
        self.model.write_bytes(manual_gguf(kind=999))
        result = doctor.weights_check(self.model)
        self.assertEqual(result["status"], "ok")
        self.assertNotIn("model_id", result)
        self.assertIn("手动预览", result["message"])
        self.assertEqual(doctor.weights_check(self.model, require_recommendable=True)["status"], "blocked")

        meta = {"general.architecture": "qwen35"}
        def padded(rows, payload=bytes(64)):
            head = directory(meta, rows)
            return head.ljust((len(head) + 31) & -32, b"\0") + payload

        self.blocked(padded([tensor("PRIVATE", 0, ())]), "维数")
        self.blocked(padded([tensor("PRIVATE", 0, (0,))]), "维数")
        self.blocked(padded([tensor("PRIVATE", 0, (1,))], bytes(3)), "截断")
        self.blocked(padded([tensor("PRIVATE", 0, (1,), 1)]), "偏移")
        self.blocked(padded([tensor("PRIVATE", 8, (31,))]), "行宽")
        self.blocked(padded([tensor("PRIVATE", 999, (1,), 64)]), "截断")
        self.blocked(padded([tensor("PRIVATE", 0, (1,)), tensor("PRIVATE", 0, (1,), 32)]), "重复")
        self.blocked(padded([tensor("PRIVATE", 0, (1,)), tensor("other", 0, (1,))]), "区间")
        self.blocked(padded([]), "缺失")

    def test_generic_native_block_formats_check_the_full_extent(self):
        for kind, width, stride in ((10, 256, 84), (11, 256, 110), (2, 32, 18),
                                    (25, 1, 2), (42, 64, 18), (143, 128, 28)):
            with self.subTest(kind=kind):
                head = directory({"general.architecture": "qwen35"},
                                 [tensor("weight", kind, (width, 2))])
                complete = head.ljust((len(head) + 31) & -32, b"\0") + bytes(2 * stride)
                self.model.write_bytes(complete)
                result = doctor.weights_check(self.model)
                self.assertEqual(result["status"], "ok")
                self.assertNotIn("model_id", result)
                self.blocked(complete[:-1], "截断")

    def test_generic_array_scan_budget_is_aggregate(self):
        arrays = {key: pack("<IIQ", 9, 8, 3) + bytes(24) for key in ("a", "b")}
        head = directory({"general.architecture": "qwen35", **arrays},
                         [tensor("weight", 0, (1,))])
        self.model.write_bytes(head.ljust((len(head) + 31) & -32, b"\0") + bytes(4))
        with patch.object(gguf, "MANUAL_STRING_LIMIT", 5):
            result = doctor.weights_check(self.model)
            self.assertEqual(result["status"], "ok")
            self.assertIn("尚未核对全部结构", result["message"])
        with patch.object(gguf, "MANUAL_STRING_LIMIT", 6):
            result = doctor.weights_check(self.model)
            self.assertEqual(result["status"], "ok")
            self.assertIn("目录结构通过初步检查", result["message"])

    def test_generic_scan_budget_defers_instead_of_rejecting_manual_selection(self):
        # The preview metadata cap still applies to known Qwen/Flash, but
        # structurally plausible other models may defer a bounded UI scan.
        for meta, rows in [
            ({"general.architecture": "qwen35", **{f"extra{i}": i for i in range(4096)}},
             [tensor("weight", 0, (1,))]),
            ({"general.architecture": "qwen35"}, [tensor("w" * 1025, 0, (1,))]),
            ({"general.architecture": "qwen35", "k" * 1025: "value"}, [tensor("weight", 0, (1,))]),
        ]:
            with self.subTest(fields=len(meta)):
                head = directory(meta, rows)
                self.model.write_bytes(head.ljust((len(head) + 31) & -32, b"\0") + bytes(4))
                result = doctor.weights_check(self.model)
                self.assertEqual(result["status"], "ok")
                self.assertIn("尚未核对全部结构", result["message"])
                self.assertNotIn("model_id", result)
                self.assertEqual(doctor.weights_check(self.model, require_recommendable=True)["status"], "blocked")

    def test_generic_directory_can_extend_beyond_preview_limit(self):
        # Sparse fixture: a long metadata string is skipped, then the single
        # descriptor and its extent are checked. No weight payload scan.
        prefix = (pack("<4sIQQ", b"GGUF", 3, 1, 2)
                  + entry("general.architecture", "qwen35")
                  + string("long-description") + pack("<IQ", 8, 33 << 20))
        with self.model.open("wb") as stream:
            stream.write(prefix)
            stream.seek(33 << 20, 1)
            stream.write(tensor("weight", 0, (1,)))
            stream.write(bytes((-stream.tell()) % 32 + 4))
        result = doctor.weights_check(self.model)
        self.assertEqual(result["status"], "ok")
        self.assertIn("目录结构通过初步检查", result["message"])

    def test_generic_split_validates_every_descriptor_and_internal_number(self):
        first = self.model.with_name("PRIVATE-00001-of-00002.gguf")
        second = self.model.with_name("PRIVATE-00002-of-00002.gguf")
        first.write_bytes(manual_gguf(0))
        second.write_bytes(manual_gguf(1))
        self.assertEqual(doctor.weights_check(second)["status"], "ok")
        second.write_bytes(manual_gguf(0))
        self.assertEqual(doctor.weights_check(first)["status"], "blocked")
        for key, value in (("split.no", 1.0), ("split.count", 2.0), ("split.tensors.count", 2.0)):
            with self.subTest(key=key):
                meta = {"general.architecture": "qwen35", "split.count": 2,
                        "split.no": 1, "split.tensors.count": 2, key: value}
                head = directory(meta, [tensor("weight1", 0, (1,))])
                second.write_bytes(head.ljust((len(head) + 31) & -32, b"\0") + bytes(4))
                self.assertEqual(doctor.weights_check(first)["status"], "blocked")
        second.write_bytes(manual_gguf(1)[:-1])
        self.assertEqual(doctor.weights_check(first)["status"], "blocked")
