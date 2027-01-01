"""Offline end-to-end checks of the native --compat command, without model weights.

Run after building ae: python tests/compat_cli.py --ae /path/to/ae.
Positive fixtures have real Qwen4 descriptor geometry and sparse, zero-filled
payload ranges. The parser verifies complete file lengths; no payload is read.
"""
import argparse
from collections import Counter
import json
from math import prod
import os
from pathlib import Path
import shutil
from struct import pack
import subprocess
import sys
import tempfile
import unittest

# Reuse the established Doctor fixture's *known release* layouts, not the new
# native capability detector under test. The formats below include unsupported
# routed encodings that the GGUF container itself can still parse.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_gguf_qwen4 import directory, qwen_metadata, tensor
from tools import doctor, gguf_qwen4 as gguf

GiB = 1 << 30
BLOCKS = gguf.BLOCKS | {10: (256, 84), 11: (256, 110), 16: (256, 66),
                        17: (256, 74), 19: (256, 50), 22: (256, 82),
                        29: (256, 56), 42: (64, 18)}
NAMES = {0: "F32", 1: "F16", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS",
         18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
         22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16", 42: "Q2_0"}
PLE = "per_layer_token_embd.weight"


def sparse_mark(stream):
    if os.name != "nt":
        return
    # Windows must explicitly mark the file sparse before extending it. Never
    # create a model-sized fixture on a filesystem that refuses this operation.
    import ctypes
    import msvcrt
    from ctypes import wintypes

    ioctl = ctypes.WinDLL("kernel32", use_last_error=True).DeviceIoControl
    ioctl.argtypes = (wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                      ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                      ctypes.c_void_p)
    ioctl.restype = wintypes.BOOL
    returned = wintypes.DWORD()
    if not ioctl(msvcrt.get_osfhandle(stream.fileno()), 0x000900C4, None, 0,
                 None, 0, ctypes.byref(returned), None):  # FSCTL_SET_SPARSE
        raise OSError(ctypes.get_last_error(), "filesystem refused sparse file")


def allocated_bytes(path):
    if os.name != "nt":
        blocks = getattr(path.stat(), "st_blocks", None)
        if blocks is None:
            raise OSError("filesystem does not expose allocated block count")
        return blocks * 512
    import ctypes
    from ctypes import wintypes

    size = ctypes.WinDLL("kernel32", use_last_error=True).GetCompressedFileSizeW
    size.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD))
    size.restype = wintypes.DWORD
    high = wintypes.DWORD()
    ctypes.set_last_error(0)
    low = size(str(path), ctypes.byref(high))
    if low == 0xFFFFFFFF and ctypes.get_last_error():
        raise OSError(ctypes.get_last_error(), "cannot query sparse allocation")
    return (high.value << 32) | low


def aligned(n):
    return (n + 31) & -32


def payload(kind, dims):
    block, width = BLOCKS[kind]
    if dims[0] % block:
        raise AssertionError("fixture row does not match its quantization block")
    return prod(dims) // block * width


def write_gguf(path, meta, items, *, sparse=False):
    """Write valid GGUF header plus a bounded actual or marked-sparse extent."""
    records, end = [], 0
    for name, (kind, *dims) in items:
        offset = aligned(end)
        records.append(tensor(name, kind, dims, offset))
        end = offset + payload(kind, dims)
    header = directory(meta, records)
    total = aligned(len(header)) + end
    with path.open("wb") as stream:
        if sparse:
            sparse_mark(stream)
        elif total > 1 << 20:
            raise AssertionError("refusing non-sparse model-sized fixture")
        stream.write(header)
        if total > len(header):
            stream.seek(total - 1)
            stream.write(b"\0")
    if path.stat().st_size != total:
        raise AssertionError("incorrect fixture extent")
    return total


def group_of(name):
    if name.startswith("blk.40."):
        return "mtp"
    if name == PLE:
        return "ple"
    if name == "token_embd.weight":
        return "embedding"
    if name == "output.weight":
        return "head"
    if name.endswith("_exps.weight"):
        return "routed"
    if name.startswith("blk.") or name.startswith("output_hc_") or name == "output_norm.weight":
        return "backbone"
    return "other"


class CompatCli(unittest.TestCase):
    ae = None

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="ae compat ")
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def require_sparse(self):
        # Check a harmless extent before ever asking the filesystem for the
        # model-sized sparse fixtures. This also catches filesystems like FAT.
        if shutil.disk_usage(self.folder).free < 64 << 20:
            self.skipTest("insufficient free space for sparse GGUF test")
        probe = self.folder / "sparse-test"
        try:
            with probe.open("wb") as stream:
                sparse_mark(stream)
                stream.write(b"sparse")
                stream.seek((8 << 20) - 1)
                stream.write(b"\0")
            if allocated_bytes(probe) > 512 << 10:
                self.skipTest("temporary filesystem does not preserve sparse holes")
        except OSError as error:
            self.skipTest(f"sparse files unavailable: {error}")
        finally:
            probe.unlink(missing_ok=True)

    def make_model(self, variant="q6_k_xl", change=None, *, metadata=None):
        self.require_sparse()
        layout = dict(gguf.LAYOUTS[variant])
        if change:
            change(layout)
        meta = qwen_metadata() | {"general.file_type": 18 if variant == "q6_k_xl" else 23}
        if metadata:
            meta.update(metadata)
        count = len(layout)
        split = {"split.count": 2, "split.tensors.count": count}
        first = self.folder / "model-00001-of-00002.gguf"
        second = self.folder / "model-00002-of-00002.gguf"
        model = [(name, spec) for name, spec in layout.items() if name != PLE]
        table = [(PLE, layout[PLE])] if PLE in layout else []
        n1 = write_gguf(first, meta | split | {"split.no": 0}, model, sparse=True)
        n2 = write_gguf(second, split | {"split.no": 1}, table, sparse=True)
        for p in (first, second):
            self.assertLess(allocated_bytes(p), 16 << 20, "sparse fixture unexpectedly allocated payload")
        return first, second, layout, n1 + n2

    def invoke(self, *args, compat=True):
        command = [str(self.ae), "inspect", "model", *map(str, args)]
        if compat:
            command.extend(("--compat", "--json"))
        env = os.environ | {"CUDA_VISIBLE_DEVICES": "-1"}
        return subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, check=False)

    def report(self, *args, expected="legacy_compatible"):
        result = self.invoke(*args)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
        result = json.loads(result.stdout)
        self.assertEqual(result["schema"], 1)
        self.assertEqual(result["kind"], "qwen4_weight_compat")
        self.assertEqual(result["status"], expected, result.get("issues"))
        self.assertIsInstance(result["cuda_build"], bool)
        self.assertIs(result["metadata_only"], True)
        self.assertIs(result["runtime_verified"], False)
        self.assertNotIn("host", result)
        self.assertNotIn("devices", result)
        self.assertNotIn("candidates", result)
        return result

    def assert_partition(self, report, layout, file_bytes):
        raw = Counter()
        counts = Counter()
        types = {}
        for name, (kind, *dims) in layout.items():
            group = group_of(name)
            n = payload(kind, dims)
            raw[group] += n
            counts[group] += 1
            key = (group, NAMES[kind])
            group_count, group_bytes = types.get(key, (0, 0))
            types[key] = (group_count + 1, group_bytes + n)
        self.assertEqual(report["file_bytes"], file_bytes)
        self.assertEqual(report["payload_bytes"], sum(raw.values()))
        self.assertEqual(report["tensors"], len(layout))
        self.assertGreater(file_bytes, report["payload_bytes"])
        groups = report["groups"]
        self.assertEqual(set(groups), {"routed", "ple", "mtp", "embedding", "head", "backbone", "other"})
        self.assertEqual(sum(g["bytes"] for g in groups.values()), report["payload_bytes"])
        self.assertEqual(sum(g["tensors"] for g in groups.values()), report["tensors"])
        for name, fact in groups.items():
            self.assertEqual(fact["bytes"], raw[name], name)
            self.assertEqual(fact["tensors"], counts[name], name)
            expected = {kind: {"tensors": n, "bytes": size}
                        for (group, kind), (n, size) in types.items() if group == name}
            self.assertEqual(fact["types"], expected, name)
        return raw

    def assert_budgets(self, report, raw):
        budgets = report["weight_only_budgets"]
        self.assertEqual([x["budget_bytes"] for x in budgets], [n * GiB for n in (8, 10, 12, 16, 20, 24, 32, 48)])
        nonexpert = raw["backbone"] + raw["embedding"] + raw["head"] + raw["other"]
        backbone = nonexpert + raw["routed"]
        for item in budgets:
            self.assertEqual(item["raw_nonexpert_bytes"], nonexpert)
            self.assertEqual(item["raw_nonexpert_fits"], nonexpert <= item["budget_bytes"])
            self.assertEqual(item["raw_non_ple_non_mtp_bytes"], backbone)
            self.assertEqual(item["raw_non_ple_bytes"], backbone + raw["mtp"])
            self.assertEqual(item["raw_non_ple_non_mtp_fits"], backbone <= item["budget_bytes"])
            self.assertEqual(item["raw_non_ple_fits"], backbone + raw["mtp"] <= item["budget_bytes"])
            self.assertEqual(item["raw_routed_room_bytes"],
                             min(raw["routed"], max(0, item["budget_bytes"] - nonexpert)))

    def test_known_q6_descriptor_geometry_and_storage(self):
        first, second, layout, size = self.make_model()
        result = self.report(first)
        self.assertTrue(result["legacy_geometry_valid"])
        self.assertEqual(result["profile"], "uniform_q6")
        self.assertEqual(result["variant"], "q6_k_xl")
        self.assertEqual(result["role_scope"], "qwen4_41_layer_names")
        self.assertEqual(result["ple_type"], "Q8_0")
        self.assertEqual((result["parts"], result["scope"], result["format"]), (2, "gguf_model", "gguf"))
        self.assertEqual(result["payload_bytes"], 52200480256)
        raw = self.assert_partition(result, layout, size)
        self.assertEqual(result["routed_projection_count"], 120)
        self.assertFalse(result["routed_projections_truncated"])
        self.assertEqual(len(result["routed_projections"]), 120)
        self.assertEqual({p["type"] for p in result["routed_projections"]}, {"Q6_K"})
        self.assertEqual({p["layer"] for p in result["routed_projections"]}, set(range(40)))
        self.assertEqual(result["groups"]["mtp"]["tensors"], sum(name.startswith("blk.40.") for name in layout))
        self.assert_budgets(result, raw)
        # The old inspect command is not a compatibility report or a renamed
        # schema; keep it as a separate API. No actual GPU is visible.
        legacy = self.invoke(first, "--json", compat=False)
        self.assertEqual(legacy.returncode, 0, legacy.stderr.decode("utf-8", "replace"))
        data = json.loads(legacy.stdout)
        self.assertEqual(data["tensor_bytes"], result["payload_bytes"])
        self.assertEqual(data["path_support"], "q8_0_rows_f32_exact")
        self.assertIn("host", data)
        self.assertNotIn("weight_only_budgets", data)

    def test_known_mixed_order_and_exact_types(self):
        first, second, layout, size = self.make_model("iq3_xxs")
        result = self.report(second, first)
        self.assertEqual(result, self.report(self.folder))
        self.assertEqual(result, self.report(second))
        plain = self.invoke(first, "--compat", compat=False)
        self.assertEqual(plain.returncode, 0, plain.stderr)
        self.assertEqual(result, json.loads(plain.stdout))
        self.assertTrue(result["legacy_geometry_valid"])
        self.assertEqual(result["profile"], "mixed_iq")
        self.assertEqual(result["ple_type"], "IQ4_NL")
        self.assertEqual(result["variant"], "iq3_xxs")
        self.assertEqual(result["payload_bytes"], 28811116032)
        self.assert_partition(result, layout, size)
        expected = {(int(n.split(".")[1]), n): (NAMES[k], list(dims), payload(k, dims))
                    for n, (k, *dims) in layout.items() if group_of(n) == "routed"}
        actual = {(x["layer"], x["tensor"]): (x["type"], x["dims_fastest_first"], x["bytes"])
                  for x in result["routed_projections"]}
        self.assertEqual(actual, expected)
        self.assertEqual(len(result["routed_projections"]), len(expected))

    def test_extra_known_output_tail_and_global_are_counted(self):
        def extra(layout):
            layout["output_norm.weight"] = (0, 2048)
            layout["optional.weight"] = (0, 1024)
        first, _, layout, size = self.make_model(change=extra)
        report = self.report(first)
        raw = self.assert_partition(report, layout, size)
        self.assertEqual(raw["other"], 4096)
        self.assert_budgets(report, raw)

    def test_budget_distinguishes_nonexpert_shortfall(self):
        def extra(layout):
            layout["future_optional.weight"] = (0, 10 * GiB // 4)
        first, _, layout, size = self.make_model("iq3_xxs", change=extra)
        report = self.report(first)
        raw = self.assert_partition(report, layout, size)
        self.assert_budgets(report, raw)
        low, high = report["weight_only_budgets"][0], report["weight_only_budgets"][-1]
        self.assertFalse(low["raw_nonexpert_fits"])
        self.assertEqual(low["raw_routed_room_bytes"], 0)
        self.assertTrue(high["raw_nonexpert_fits"])

    def test_ple_and_expert_facts_are_independent(self):
        def alternate_ple(layout):
            layout[PLE] = (20, *layout[PLE][1:])
        first, _, layout, size = self.make_model(change=alternate_ple)
        report = self.report(first, expected="unsupported")
        self.assertTrue(report["legacy_geometry_valid"])
        self.assertEqual(report["ple_type"], "IQ4_NL")
        self.assertEqual(report["profile"], "uniform_q6")
        self.assertEqual(set(x["type"] for x in report["routed_projections"]), {"Q6_K"})
        self.assertTrue(report["issues"])
        self.assert_partition(report, layout, size)

    def test_parseable_but_unsupported_expert_type(self):
        name = "blk.0.ffn_gate_exps.weight"
        def alternate_expert(layout):
            layout[name] = (10, *layout[name][1:])  # Q2_K: GGUF accepted, Qwen4 native path absent.
        first, _, layout, size = self.make_model("iq3_xxs", change=alternate_expert)
        report = self.report(first, expected="unsupported")
        self.assertTrue(report["legacy_geometry_valid"])
        self.assertEqual([x["type"] for x in report["routed_projections"] if x["tensor"] == name], ["Q2_K"])
        self.assertTrue(any(i.get("tensor") == name for i in report["issues"]), report["issues"])
        self.assert_partition(report, layout, size)

    def test_lowbit_reference_only_projection_mix(self):
        # Independently known GGUF block geometry remains valid. Neither
        # reference decoder may broaden the legacy execution layout contract.
        types = {"blk.0.ffn_gate_exps.weight": 10, "blk.13.ffn_up_exps.weight": 11,
                 "blk.39.ffn_down_exps.weight": 22}
        def alternate_experts(layout):
            for name, kind in types.items():
                layout[name] = (kind, *layout[name][1:])
        first, _, layout, size = self.make_model("iq3_xxs", change=alternate_experts)
        report = self.report(first, expected="unsupported")
        self.assertEqual(report["profile"], "unsupported")
        self.assertIsNone(report["variant"])
        self.assertTrue(report["legacy_geometry_valid"])
        self.assertEqual(report["ple_type"], "IQ4_NL")
        self.assertEqual(report["routed_projection_count"], 120)
        self.assertEqual(len(report["routed_projections"]), 120)
        selected = {x["tensor"]: x for x in report["routed_projections"] if x["tensor"] in types}
        self.assertEqual(set(selected), set(types))
        for name, kind in types.items():
            _, *dims = layout[name]
            self.assertEqual(selected[name]["type"], NAMES[kind])
            self.assertEqual(selected[name]["dims_fastest_first"], dims)
            self.assertEqual(selected[name]["bytes"], payload(kind, dims))
        issues = {i["tensor"]: i["detail"] for i in report["issues"]
                  if i["code"] == "unsupported_expert_encoding"}
        self.assertEqual(set(issues), set(types))
        for name in types:
            self.assertEqual("CPU reference decoder available" in issues[name], types[name] in (10, 11))
            self.assertEqual("runtime execution not admitted" in issues[name], types[name] in (10, 11))
        raw = self.assert_partition(report, layout, size)
        self.assert_budgets(report, raw)

    def test_missing_projection_and_wrong_shape(self):
        name = "blk.0.ffn_gate_exps.weight"
        for label, change in (("missing", lambda layout: layout.pop(name)),
                              ("shape", lambda layout: layout.__setitem__(name, (14, 2048, 512, 128))),
                              ("swapped", lambda layout: layout.__setitem__(name, (14, 512, 2048, 256)))):
            with self.subTest(case=label):
                first, _, _, _ = self.make_model(change=change)
                report = self.report(first, expected="invalid")
                self.assertFalse(report["legacy_geometry_valid"])
                self.assertFalse(report["weight_only_budgets"])
                self.assertTrue(any(i.get("tensor") == name for i in report["issues"]), report["issues"])

    def test_malformed_layer_name_is_not_admitted(self):
        name = "blk.0x.ffn_gate_exps.weight"
        first, _, _, _ = self.make_model(change=lambda layout: layout.__setitem__(name, (0, 1)))
        report = self.report(first, expected="invalid")
        self.assertFalse(report["legacy_geometry_valid"])
        self.assertTrue(any(i.get("tensor") == name for i in report["issues"]), report["issues"])

    def test_other_architecture_is_not_a_qwen4_admission(self):
        path = self.folder / "other.gguf"
        write_gguf(path, {"general.architecture": "qwen35"}, [("blk.40.attn_q.weight", (0, 1))])
        report = self.report(path, expected="unsupported")
        self.assertFalse(report["legacy_geometry_valid"])
        self.assertFalse(report["weight_only_budgets"])
        self.assertEqual(report["payload_bytes"], 4)
        self.assertEqual(report["groups"]["other"]["bytes"], 4)
        self.assertEqual(report["groups"]["mtp"]["bytes"], 0)
        self.assertEqual(report["role_scope"], "unclassified")
        flash = self.folder / "flash.gguf"
        write_gguf(flash, {"general.architecture": "qwen4exp", "qwen4exp.block_count": 48,
                           "qwen4exp.embedding_length": 2560, "qwen4exp.expert_count": 512},
                   [("blk.40.ffn_gate_exps.weight", (0, 1))])
        report = self.report(flash, expected="unsupported")
        self.assertEqual(report["role_scope"], "unclassified")
        self.assertEqual(report["groups"]["mtp"]["bytes"], 0)
        self.assertEqual(report["groups"]["other"]["bytes"], 4)
        self.assertFalse(report["legacy_geometry_valid"])
        self.assertFalse(report["weight_only_budgets"])

    def test_manual_directory_block_geometry_matches_native(self):
        # Every encoded block size in Doctor must agree with the native
        # reader, without treating parseable weights as an executable model.
        for kind, (block, stride) in gguf.BLOCKS.items():
            with self.subTest(kind=kind):
                path = self.folder / f"manual-{kind}.gguf"
                write_gguf(path, {"general.architecture": "qwen35"}, [("weight", (kind, block))])
                report = self.report(path, expected="unsupported")
                self.assertEqual(report["payload_bytes"], stride)
                checked = doctor.weights_check(path)
                self.assertEqual(checked["status"], "ok", checked)
                self.assertNotIn("model_id", checked)
                with path.open("r+b") as stream:
                    stream.truncate(path.stat().st_size - 1)
                self.assertEqual(doctor.weights_check(path)["status"], "blocked")
                self.assertNotEqual(self.invoke(path).returncode, 0)

    def test_invalid_utf8_label_is_valid_json(self):
        # A GGUF metadata value is raw bytes in the container. The report must
        # produce valid UTF-8 JSON even for malformed labels; json.loads(bytes)
        # rejects bad UTF-8, unlike a decoder configured to replace errors.
        path = self.folder / "invalid-label.gguf"
        raw = b"qwen\xff"
        write_gguf(path, {"general.architecture": pack("<IQ", 8, len(raw)) + raw},
                   [("scalar", (0, 1))])
        report = self.report(path, expected="unsupported")
        self.assertEqual(report["architecture"], "qwen\ufffd")

    def test_missing_metadata_reports_invalid_without_hardware(self):
        path = self.folder / "small.gguf"
        write_gguf(path, {"general.architecture": "qwen4exp"}, [("scalar", (0, 1))])
        report = self.report(path, expected="invalid")
        self.assertFalse(report["legacy_geometry_valid"])
        self.assertTrue(report["issues"])
        for flags in (("--gpu", "0"), ("--tensor", "scalar"), ("--rows", "1"),
                      ("--cores", "1"), ("--not-an-option",)):
            with self.subTest(flags=flags):
                result = self.invoke(path, *flags)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout.strip())

    def test_repeated_shard_architecture_must_agree(self):
        first, second, layout, _ = self.make_model()
        split = {"split.count": 2, "split.tensors.count": len(layout), "split.no": 1}
        table = [(PLE, layout[PLE])]
        write_gguf(second, split | {"general.architecture": "qwen4exp"}, table, sparse=True)
        self.report(first)
        write_gguf(second, split | {"general.architecture": "other"}, table, sparse=True)
        report = self.report(first, expected="invalid")
        self.assertEqual(report["role_scope"], "unclassified")
        self.assertFalse(report["legacy_geometry_valid"])
        self.assertEqual(report["issues"][0]["code"], "conflicting_shard_architecture")

    def test_container_errors_not_reported_as_compatibility(self):
        # Tiny malformed inputs must still be rejected by the existing parser
        # even on platforms where model-sized sparse tests are skipped.
        path = self.folder / "bad.gguf"
        malformed = (
            b"GGUF",
            directory({"general.architecture": "qwen4exp"}, [tensor("x", 0xFFFF, (1,))]) + bytes(64),
            directory({}, [tensor("x", 0, (1,)), tensor("x", 0, (1,), 32)]) + bytes(128),
        )
        for data in malformed:
            with self.subTest(data_len=len(data)):
                path.write_bytes(data)
                result = self.invoke(path)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout.strip())

    def test_large_issue_report_is_bounded_without_losing_storage_counts(self):
        path = self.folder / "many.gguf"
        # Deliberately invalid routed names but valid GGUF descriptors; no
        # need to write any large tensors to exercise output size limits.
        names = [(f"blk.0.extra_{i}_exps.weight", (0, 1)) for i in range(300)]
        meta = {k: v for k, v in qwen_metadata().items() if not k.startswith("tokenizer.")}
        write_gguf(path, meta, names)
        report = self.report(path, expected="invalid")
        self.assertTrue(report["issues_truncated"])
        self.assertGreater(report["issue_count"], len(report["issues"]))
        self.assertEqual(len(report["issues"]), 256)
        self.assertTrue(report["routed_projections_truncated"])
        self.assertEqual(report["routed_projection_count"], len(names))
        self.assertEqual(len(report["routed_projections"]), 256)
        self.assertEqual(report["groups"]["routed"]["tensors"], len(names))
        self.assertEqual(report["payload_bytes"], 4 * len(names))

    def test_missing_duplicate_and_truncated_shards(self):
        first = self.folder / "tiny-00001-of-00002.gguf"
        second = self.folder / "tiny-00002-of-00002.gguf"
        split = {"split.count": 2, "split.tensors.count": 2}
        write_gguf(first, split | {"split.no": 0}, [("tensor.0", (0, 1))])
        result = self.invoke(first)
        self.assertNotEqual(result.returncode, 0)
        # Duplicate whole tensor across two separate, internally valid shards.
        write_gguf(second, split | {"split.no": 1}, [("tensor.0", (0, 1))])
        self.assertNotEqual(self.invoke(first).returncode, 0)
        write_gguf(second, split | {"split.no": 0}, [("tensor.1", (0, 1))])
        self.assertNotEqual(self.invoke(first).returncode, 0)
        length = write_gguf(second, split | {"split.no": 1}, [("tensor.1", (0, 1))])
        with second.open("r+b") as stream:
            stream.truncate(length - 1)
        self.assertNotEqual(self.invoke(first).returncode, 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ae", type=Path, required=True, help="path to the native ae executable")
    args = parser.parse_args()
    CompatCli.ae = args.ae.resolve(strict=True)
    unittest.main(argv=[sys.argv[0]], verbosity=2)
