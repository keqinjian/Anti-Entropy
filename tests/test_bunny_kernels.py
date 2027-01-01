"""Offline coverage for the Studio kernel path. No GPU, compiler or weights."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools import bench_ops, bunny_kernels as kernels, studio_runtime as native


def hc(layer, candidate, us, exact=1):
    samples = {f"us_{i}": us for i in range(1, 8)}
    return dict(layer=layer, rows=32, op="hc", candidate=candidate, n=2, m=260, k=8192, retained=0, graph=1,
                scratch=0, exact=exact, median_us=us, p95_us=us, **samples)


class KernelCalibration(unittest.TestCase):
    def test_window_savings_require_same_output(self):
        rows = [dict(hc(0, i, us), op="iq-win5", n=1024, m=12288, k=2048, graph=0, scratch=96 << 20)
                for i, us in enumerate((110, 80))]
        self.assertEqual(bench_ops.select_ops(rows, stable=True)[0]["saving_ns"], 30000)
        rows[1]["exact"] = 0
        self.assertEqual(bench_ops.select_ops(rows, stable=True)[0]["saving_ns"], 0)

    def test_iq_prefill_gate_savings_require_sm80_and_exact_output(self):
        rows = [dict(hc(0, i, us), op="iq-prefill-gate", n=2048, m=512, k=2048, graph=0, scratch=96 << 20)
                for i, us in enumerate((700, 650))]
        with tempfile.TemporaryDirectory() as folder:
            for sm in (75, 80):
                info = dict(capture=kernels.CAPTURE, binding=f"bunny-ops-v1/sm{sm}/test/123/123/0/build",
                            runs=[dict(records=rows)])
                table = Path(folder) / f"{sm}.ops"
                bench_ops.write_ops(table, info)
                expected = ["iq-prefill-gate-v1 512 2048 0 0 100663296 50000"] if sm >= 80 else []
                self.assertEqual(table.read_text().splitlines()[1:], expected)
        self.assertEqual(info["operators"]["iq-prefill-gate"]["n"], [2048])
        rows[1]["exact"] = 0
        self.assertEqual(bench_ops.select_ops(rows, stable=True)[0]["saving_ns"], 0)

    def test_turing_cli_only_candidates(self):
        mma, dp = "AE_TURING_MMA", "AE_TURING_Q5_DP4A"
        card = dict(gpu=0, sm=75, turing_tensor_device=True)
        flip = False

        def sample(command, *, env, **kwargs):
            self.assertNotIn("AE_QWEN_PROMPT_WINDOW", env)
            if command[1] == "devices":
                return subprocess.CompletedProcess(command, 0, json.dumps(dict(devices=[card])))
            self.assertTrue(card["turing_tensor_device"] or mma not in env)
            rows = len(command[-1].split(","))
            row = dict(variant="iq3_xxs", prefill_window=512, prompt_tokens=rows, resident_expert_layers=4,
                       expert_cache_slots=128, projection_cache_bytes=0, prefill_tps=250,
                       output_ids=[int(flip and rows == 1002 and dp in env)] * 128,
                       prefill_expert_rows=dict(i8x2=0, i8x3=512 if mma in env else 0),
                       ttft_ms=rows * (3 if mma in env else 4), decode_tps=35 if dp in env else 30)
            return subprocess.CompletedProcess(command, 0, b"", json.dumps(row).encode())

        with (tempfile.TemporaryDirectory() as folder, patch.object(kernels.local_service, "check_benchmark_host"),
              patch.object(kernels.Budget, "execute", staticmethod(sample))):
            out = Path(folder)
            def run():
                return kernels.calibrate(Path(__file__), out, 0, out, vram_mib=13824, ram_mib=8192,
                                         mode="turing", env={mma: "1", dp: "1", "AE_QWEN_PROMPT_WINDOW": "1"})
            result = run()
            self.assertEqual(result["status"], "candidate")
            self.assertEqual([r["flags"] for r in result["runs"]],
                             [{}, {dp:"1"}, {mma:"1"}, {mma:"1", dp:"1"}, {mma:"1", dp:"1"}, {}])
            self.assertEqual(result["table"], "")
            self.assertFalse((out / kernels.RECEIPT).exists())
            self.assertNotIn("output_ids", (out / "turing.json").read_text())
            card["turing_tensor_device"] = False
            flip = True
            self.assertEqual(run()["status"], "unchanged")
            card["sm"] = 89
            self.assertEqual(run()["status"], "unavailable")

    def test_nvcc_target_check_respects_explicit_compiler(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            primary = root / "13/bin/nvcc.exe"
            volta = root / "12/bin/nvcc.exe"
            volta.parent.mkdir(parents=True)
            volta.touch()
            env = {"CUDA_PATH_V12_8": str(volta.parent.parent)}
            calls = []

            def query(command, **kwargs):
                calls.append(command)
                return subprocess.CompletedProcess(command, 0, "sm_70\nsm_89" if command[0] == volta else "sm_89")

            choose = kernels.bunny_compile.cuda_for_sm
            self.assertEqual(choose(primary, 70, env, query), volta)
            self.assertEqual(calls, [[primary, "--list-gpu-code"], [volta, "--list-gpu-code"]])
            with self.assertRaisesRegex(ValueError, "sm_70"):
                choose(primary, 70, dict(env, CUDACXX=str(primary)), query)
            self.assertEqual(choose(primary, 89, env, query), primary)

    def test_selection_requires_correctness_and_repeatability(self):
        records = [hc(0, 0, 10), hc(3, 0, 10), hc(0, 1, 6), hc(3, 1, 11), hc(0, 2, 8), hc(3, 2, 8, exact=0)]
        self.assertEqual(bench_ops.select_ops(records, stable=True)[0]["candidate"], 0)
        records[3] = hc(3, 1, 9)
        choices = bench_ops.select_ops(records, stable=True)
        self.assertEqual(choices[0]["candidate"], 1)
        panel = [hc(i, 0, 5) for i in (0, 3)]
        inputs = dict(records=records, panels=panel)
        self.assertTrue(bench_ops.panel_measurements(inputs, choices)[0]["faster"])
        panel[1]["exact"] = 0
        self.assertFalse(bench_ops.panel_measurements(inputs, choices)[0]["faster"])

    def test_projection_choice_tracks_the_shipping_kernel_and_matrix(self):
        rows = [dict(hc(layer, i, us), op='verify', m=m, k=2048)
                for layer, m, times in [(0,12288,(50,40,41)), (3,8192,(50,45,39))]
                for i, us in enumerate(times)]
        choices = bench_ops.select_ops(rows, stable=True)
        self.assertEqual([(c['static_path'], c['path']) for c in choices],
                         [('joined','joined'), ('joined','wide')])
        rows[-1]['exact'] = 0
        choices = bench_ops.select_ops(rows, stable=True, verify_default=0)
        self.assertEqual((choices[1]['static_path'], choices[1]['path']), ('split','joined'))

    def test_iq_layout_savings_require_both_shapes_and_bitwise_parity(self):
        rows = [dict(hc(0, i, us), op='iq-gate', n=n, m=512, k=2048)
                for n, times in [(2, (10, 8.25)), (3, (10, 9.99))]
                for i, us in enumerate(times)]
        self.assertEqual(bench_ops.select_ops(rows[:-1], stable=True), [])
        with tempfile.TemporaryDirectory() as folder:
            info = dict(capture=kernels.CAPTURE, binding="bunny-ops-v1/sm89/test/123/123/0/build",
                        runs=[dict(records=rows)])
            table = Path(folder) / "iq.ops"
            bench_ops.write_ops(table, info)
            self.assertEqual(table.read_text().splitlines()[1:],
                             ["iq-gate-v1 512 2 0 1 0 1750", "iq-gate-v1 512 3 0 1 0 0"])
        rows[-1]["median_us"] = 10.5
        self.assertEqual([c["saving_ns"] for c in bench_ops.select_ops(rows, stable=True)], [0, 0])
        rows[-1]["median_us"] = 9.99
        rows[-1]["exact"] = 0
        self.assertEqual([c["saving_ns"] for c in bench_ops.select_ops(rows, stable=True)], [0, 0])

    def test_receipt_and_device_scope(self):
        binding = "bunny-ops-v1/sm89/test/123/123/0/build"

        def sample(command, *, env, **kwargs):
            self.assertIn("--slice", command)
            self.assertEqual(command[command.index("--gpu") + 1], "0")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")
            self.assertFalse({"AE_API_KEY", "AE_BUNNY_OPS", "AE_BUNNY_TRACE", "AE_TURING_MMA",
                              "AE_TURING_Q5_DP4A", "AE_QWEN_PROMPT_WINDOW", "AE_TEST_EXPECT_TURING"} & env.keys())
            rows = [hc(i, k, 10 - k) for i in (0, 3) for k in (0, 1, 2)]
            lines = [",".join(rows[0]), *[",".join(map(str, r.values())) for r in rows]]
            return subprocess.CompletedProcess(command, 0, "\n".join(lines), "bunny_binding=" + binding)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "独立 目录"
            root.mkdir()
            engine, weights = root / "ae.exe", root / "qwen.gguf"
            for f in (engine, weights, root / "ae_opbench.exe"):
                f.write_bytes(b"mock")
            args = engine, weights, 0, root / "receipts"
            env = dict(CUDA_VISIBLE_DEVICES="3", AE_API_KEY="private", AE_BUNNY_OPS="old",
                       AE_TURING_MMA="1", AE_TURING_Q5_DP4A="1", AE_QWEN_PROMPT_WINDOW="1", AE_TEST_EXPECT_TURING="1")
            with (patch.object(bench_ops, "check_benchmark_host"),
                  patch.object(kernels.Budget, "execute", staticmethod(sample)),
                  patch.object(kernels.bunny_compile, "toolchain", side_effect=ValueError("缺少编译工具"))):
                result = kernels.calibrate(*args, env=env, mode="deep", vram_mib=512)
            self.assertEqual(result["status"], "ready")
            self.assertEqual(result["deep"]["status"], "unavailable")
            self.assertEqual(result["overrides"], 1)
            receipt = args[-1] / "receipt.json"
            self.assertEqual(kernels.verified_table(engine, receipt), result["table"])
            with self.assertRaises(InterruptedError):
                kernels.calibrate(*args, cancel=lambda: True)
            info = json.loads(receipt.read_text(encoding="utf8"))
            self.assertEqual(info["capture"], "weight-slice-v1")
            self.assertNotIn("private", str(info))
            engine.write_bytes(b"upgrade")
            self.assertFalse(kernels.verified_table(engine, receipt))
            engine.write_bytes(b"mock")
            Path(result["table"]).write_text("tampered", encoding="ascii")
            self.assertFalse(kernels.verified_table(engine, receipt))

    def test_panel_admission_is_per_shape_and_follows_the_device_default(self):
        raw = [dict(hc(layer, 0, 10), n=n) for layer in (0, 3) for n in (2, 3)]
        panels = [dict(hc(r["layer"], 0, 8 if r["n"] == 2 else 11), n=r["n"],
                       retained=1, op="hc-panel") for r in raw]
        with tempfile.TemporaryDirectory() as folder:
            for sm in (70, 89):
                info = dict(capture=kernels.CAPTURE, binding=f"bunny-ops-v1/sm{sm}/test/123/123/0/build",
                            runs=[dict(records=raw, panels=panels)])
                table = Path(folder) / f"{sm}.ops"
                bench_ops.write_ops(table, info)
                expected = ["hc-panel-f32-v1 260 2 1 1 0 0"] if sm == 70 else []
                self.assertEqual(table.read_text().splitlines()[1:], expected)

    def test_specialization_is_a_separate_trial(self):
        def build(directory, unroll, **kwargs):
            directory.mkdir()
            artifacts = {}
            for name in ("ae", "ae_opbench"):
                path = directory / name
                path.write_bytes(b"specialized")
                artifacts[name] = dict(file=name, sha256=bench_ops.digest(path))
            return dict(status="built", artifacts=artifacts, unroll=unroll, build_seconds=20)

        def sample(command, **kwargs):
            self.assertEqual(command[3:5], ["32", "staged"])
            local = command[0].parent.name == "sm70"
            rows = [hc(i, k, 10-k) for i in (0,3) for k in (0,1,2,3) if k!=3 or local]
            lines = [",".join(rows[0]), *[",".join(map(str,r.values())) for r in rows]]
            key = f"bunny_binding=bunny-ops-v1/sm70/test/123/123/{8 if local else 0}/build"
            return subprocess.CompletedProcess(command, 0, "\n".join(lines), key)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("ae", "ae_opbench", "input.gguf"):
                (root/name).write_bytes(b"stock")
            with (patch.object(bench_ops, "check_benchmark_host"),
                  patch.object(kernels.local_service, "check_benchmark_host"),
                  patch.object(kernels.Budget, "execute", staticmethod(sample)),
                  patch.object(kernels.bunny_compile, "toolchain", return_value={"nvcc": root/"nvcc"}),
                  patch.object(kernels.bunny_compile, "configure", return_value={}),
                  patch.object(kernels.bunny_compile, "build", build)):
                result = kernels.calibrate(root/"ae", root/"input.gguf", 1, root/"ops", mode="deep",
                                           matmul="staged", vram_mib=12288, ram_mib=16384)
            trial = result["deep"]
            self.assertTrue(trial["local_selected"])
            self.assertNotEqual(result["engine"],trial["engine"])
            self.assertEqual(kernels.verified_table(trial["engine"],trial["receipt"]),trial["table"])
            self.assertFalse(kernels.verified_table(result["engine"],trial["receipt"]))
            self.assertEqual(trial["command"][-4:], ["--vram-mib","12288","--ram-mib","16384"])
            plan = json.loads(Path(trial["receipt"]).read_text(encoding="utf8"))["trial"]
            self.assertEqual([plan["action"], *plan["options"]], ["run", *trial["command"][3:]])

    def test_studio_replays_grants_precision_and_current_recipe(self):
        cfg = dict(gpus=[dict(gpu=2, vram_mib=11264)], weights="example.gguf", context=32768,
                   max_tokens=512, ram_mib=49152, pinned_mib=256, reserve_mib=640, cores=8,
                   codec_policy="mapped", port=9393, parallel=1, kv_pool_tokens=0, goal="balanced",
                   kv_format="adaptive", inference=dict(model_id=native.QWEN, matmul="guarded",
                                                        wide_cache=True, cpu_experts=4, mtp="2", lookup=7))
        run = native.deep_trial(cfg, {})
        self.assertEqual(run[0], "run")
        self.assertNotIn("--port", run)
        self.assertNotIn("--kv-pool-tokens", run)
        for key, value in [("gpu", 2), ("vram-mib", 11264), ("ram-mib", 49152), ("reserve-mib", 640),
                           ("kv-format", "adaptive"), ("codec-policy", "mapped"), ("cpu-experts", 4),
                           ("context", 32768), ("window", 4096), ("matmul", "guarded"), ("mtp", 2)]:
            self.assertEqual(run[run.index("--" + key) + 1], str(value))
        pooled = dict(cfg, parallel=2, kv_format="f32", kv_pool_tokens=32768, inference={})
        self.assertEqual(native.deep_trial(pooled, {}), native.serve_args(None, pooled, model_id=native.QWEN)[1:])
        recipe = "v2:codec=mapped"
        trial = native.deep_trial(cfg, dict(trial="accepted", profile=recipe))
        self.assertEqual(trial[0], "serve")
        self.assertNotIn("--bunny-state", trial)
        self.assertEqual(trial[-2:], ["--bunny-trial", recipe])


if __name__ == "__main__":
    unittest.main()
