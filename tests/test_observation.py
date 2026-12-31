"""Public report contracts, independent of the engine and the network."""
from copy import deepcopy
import hashlib
import json
import unittest

from tools import observation as obs


CARD = dict(name="RTX 4090", sm=89, vram_mib=49152, device_gbps=870.1,
            fp32_tflops=55.4, copy_gbps=25.1, mapped_gbps=24.3)
HARDWARE = dict(format="ae-observation-v1", kind="hardware", engine=obs.ENGINE,
                platform="windows", cores=4, gpus=[CARD])
BENCHMARK = dict(HARDWARE, kind="benchmark", benchmark=dict(
    suite="qwen4-code-v1", model="qwen4-35b-a3b", weights="ud-q6-k-xl-85a51187",
    precision="strict", kv="f32", context=8192, ram_mib=26624, pinned_mib=128,
    grants_mib=[45056], layers=[40], window=1024, mtp=2, lookup=7, resident=40,
    cases=[dict(input_tokens=1069, output_tokens=128, cached_tokens=10, prompt_ms=400.5,
                decode_ms=800.25, total_ms=1202.0, ttft_ms=401.0, passed=True),
           dict(input_tokens=1953, output_tokens=122, cached_tokens=25, prompt_ms=599.5,
                decode_ms=1199.75, total_ms=1802.125, ttft_ms=600.25, passed=False)]))


class ObservationTest(unittest.TestCase):
    def test_legacy_release_remains_readable(self):
        old = dict(BENCHMARK, engine="0.1.0-preview.5")
        self.assertEqual(obs.loads(obs.canonical(old)), old)
        self.assertEqual(obs.metrics(BENCHMARK), obs.metrics(old))

    def test_gpu_names_are_full_matches_with_no_private_suffix(self):
        for raw, name in [
            ("NVIDIA GeForce RTX 4090", "RTX 4090"),
            ("GeForce RTX 4080 SUPER", "RTX 4080 SUPER"),
            ("NVIDIA Tesla V100-SXM2-32GB", "Tesla V100-SXM2-32GB"),
            ("NVIDIA GeForce RTX 4070 Ti SUPER", "RTX 4070 Ti SUPER"),
            ("NVIDIA RTX A6000", "RTX A6000"),
            ("RTX 4090 (user)", "NVIDIA GPU"), ("GPU-RTX 4090", "NVIDIA GPU"),
            ("RTX 4090\n", "NVIDIA GPU"), ("RTX ４０９０", "NVIDIA GPU"), (None, "NVIDIA GPU"),
        ]:
            self.assertEqual(obs.gpu_name(raw), name)
            self.assertEqual(obs.gpu_name(name), name)

    def test_canonical_round_trip_and_weighted_rates(self):
        text = obs.canonical(BENCHMARK)
        self.assertEqual(obs.loads(text), BENCHMARK)
        self.assertEqual(obs.digest(BENCHMARK), hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual(obs.canonical(dict(reversed(list(BENCHMARK.items())))), text)
        self.assertIn('"total_ms":1202,', text)
        self.assertEqual(obs.metrics(BENCHMARK), dict(prefill=2987, decode=124, total_ms=3004.125,
                                                      ttft_ms=500.625, passed=1))
        self.assertIsNone(obs.metrics(dict(HARDWARE, gpus=[dict(CARD, copy_gbps=None, mapped_gbps=None)])))

    def test_duplicate_keys_and_non_finite_values(self):
        text = obs.canonical(HARDWARE)
        for bad in [text.replace('"sm":89', '"sm":89,"sm":89'), text.replace("870.1", "NaN"),
                    text.replace("870.1", "Infinity"), text.replace("870.1", "1e999")]:
            with self.assertRaises(ValueError):
                obs.loads(bad)

    def test_closed_schema_precision_and_timing(self):
        for path, key, value in [
            ((), "path", "private"), ((), "cores", True), ((), "engine", "0.1.0-private"),
            (("gpus", 0), "pci", "private"), (("gpus", 0), "name", "private"),
            (("gpus", 0), "copy_gbps", None), (("gpus", 0), "device_gbps", 123.456),
            (("gpus", 0), "vram_mib", 49151), (("benchmark",), "weights", "custom"),
            (("benchmark",), "context", 8192.0), (("benchmark",), "layers", [39]),
            (("benchmark",), "cases", []), (("benchmark",), "pinned_mib", 30000),
            (("benchmark",), "grants_mib", [65000]), (("benchmark",), "window", 4),
            (("benchmark", "cases", 0), "prompt", "private"), (("benchmark", "cases", 0), "passed", 1),
            (("benchmark", "cases", 0), "input_tokens", 940),
            (("benchmark", "cases", 0), "output_tokens", 129), (("benchmark", "cases", 0), "cached_tokens", 1069),
            (("benchmark", "cases", 0), "ttft_ms", 400), (("benchmark", "cases", 0), "total_ms", 1201),
            (("benchmark", "cases", 0), "prompt_ms", 400.1234),
        ]:
            report = deepcopy(BENCHMARK)
            obj = report
            for item in path:
                obj = obj[item]
            obj[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                obs.canonical(report)

    def test_layer_vectors_bind_to_gpu_count(self):
        report = dict(BENCHMARK, gpus=[CARD] * 4)
        with self.assertRaises(ValueError):
            obs.validate(report)
        report["benchmark"] = dict(BENCHMARK["benchmark"], layers=[17, 10, 8, 5], grants_mib=[12288] * 4)
        self.assertEqual(obs.validate(report), report)
        with self.assertRaises(ValueError):
            obs.validate(dict(report, kind="hardware"))
