"""Offline checks for the Windows preview's benchmark and serving recipes."""
import argparse
from copy import deepcopy
from io import StringIO
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from tools import compare_preview, local_service, preview_bench as bench


class PreviewBench(unittest.TestCase):
    def test_original_preview_task_material(self):
        reviews, question, answer = bench.workload()
        self.assertEqual(len(reviews), 3)
        self.assertEqual(bench.wf.digest([reviews, question, answer]),
                         "3aa7807e49c9fcc4faeeb85f8f794816a0ab83312c93bda2eb278c33ae07b96f")

    def test_private_launch_keeps_plan_and_drops_inherited_keys(self):
        args = argparse.Namespace(ae=Path("ae"), gpu=0, context=8192, weights="gguf", options=[])
        env = dict(AE_LOAD_PROGRESS="1", AE_API_KEY="old", AE_CLIENT_KEYS="old", AE_CONTROL_KEY="old")
        with (patch.object(local_service, "check_benchmark_host"),
              patch.object(local_service.LocalService, "call", return_value={"data": [{"id": "model"}]}),
              patch.object(subprocess, "Popen") as spawn):
            child = spawn.return_value
            child.poll.return_value = None
            child.stderr = StringIO('{"stages":[]}\n{"ae_load":"ready"}\n{"listening":"127.0.0.1","port":8123}\n')
            with bench.launch(args, env=bench.benchmark_environment(env)) as server:
                self.assertEqual(server.plan, {"stages": []})
            sent = spawn.call_args.kwargs["env"]
            self.assertNotIn("AE_CONTROL_KEY", sent)
            self.assertNotIn("AE_CLIENT_KEYS", sent)
            self.assertNotEqual(sent["AE_API_KEY"], env["AE_API_KEY"])
            child.wait.assert_called_once_with(timeout=12)
            self.assertTrue(child.stderr.closed)

    def test_interrupted_api_allows_cleanup_then_reaps_stuck_worker(self):
        argv = ["preview_bench.py", "--ae", "ae", "--weights", "model", "--recipe", "bonsai-2b",
                "--gpu", "0", "--serve-port", "8080"]
        with (patch("sys.argv", argv), patch.dict(bench.os.environ, AE_API_KEY="local"),
              patch.object(bench, "check_benchmark_host"), patch.object(subprocess, "Popen") as spawn):
            child = spawn.return_value
            child.poll.return_value = None
            child.wait.side_effect = [KeyboardInterrupt, subprocess.TimeoutExpired("ae", 12), 1]
            with self.assertRaises(SystemExit) as stopped:
                bench.main()
            self.assertEqual(stopped.exception.code, 1)
            child.send_signal.assert_not_called()
            child.kill.assert_called_once()
            self.assertEqual([c.kwargs.get("timeout") for c in child.wait.call_args_list], [None, 12, 5])

    def test_dual_gpu_service_preserves_order_and_draft_path(self):
        args = argparse.Namespace(ae=Path("ae"), recipe="flash-boost-pair", gpu=3, helper=1,
                                  draft=Path("RT Q4"), weights="gguf", options=[], context=None,
                                  quality=False, serve_port=8123, effort="low", max_tokens=4096)
        bench.configure(argparse.ArgumentParser(), args)
        cmd = bench.serve_command(args, port=args.serve_port)
        self.assertEqual([cmd[i+1] for i, flag in enumerate(cmd) if flag == "--gpu"], ["3", "1"])
        for option, value in (("--flash-draft", "RT Q4"), ("--effort", "low"),
                              ("--context", "65536"), ("--port", "8123"), ("--max-tokens", "4096")):
            self.assertEqual(cmd[cmd.index(option)+1], value)

    def test_resource_grants_keep_device_order_and_drop_paths(self):
        options = "-- --vram-mib 4096 --flash-draft private --gpu 3 --vram-mib 8192 --cores 4 --disk-mib 0".split()
        self.assertEqual(bench.resource_grants(2, options), dict(
            gpus=[dict(gpu=2, vram_mib=4096), dict(gpu=3, vram_mib=8192)], cores=4, disk_mib=0))
        self.assertEqual(bench.resource_grants(0, []), dict(gpus=[dict(gpu=0)]))

    def test_mapped_boost_changes_only_matrix_mode(self):
        self.assertIn("--mtp auto", bench.RECIPES["q4-v100-16-mapped"][1])
        self.assertIn("--mtp 2", bench.RECIPES["q4-v100-16"][1])
        for cap in (7, 12, 24):
            context, baseline = bench.RECIPES[f"q4-mapped-{cap}"]
            self.assertEqual(bench.RECIPES[f"q4-boost-mapped-{cap}"],
                             (context, baseline.replace("--matmul strict", "--matmul boost")))

    def test_iq3_recipe_requires_matching_layout(self):
        identity = dict(variant="iq3_xxs", quantization="UD-IQ3_XXS")
        with patch.object(bench.doctor, "qwen4_receipt", return_value=identity):
            for cap in (5, 9, 11, 15, 16, 22, 44):
                key = f"q4-iq3-boost-{cap}"
                bench.check_recipe(key, "local")
                context, options = bench.RECIPES[key]
                self.assertEqual(context, 16384)
                for pair in (f"--vram-mib {cap * 1024}", "--codec-policy baseline", "--mtp auto"):
                    self.assertIn(pair, options)
                self.assertNotIn("--window", options)
            with self.assertRaisesRegex(ValueError, "IQ3_XXS"):
                bench.check_recipe("q4-boost-44", "local")

    def test_throughput_weights_real_tokens_and_keeps_the_check_separate(self):
        def row(tokens, cached, output, ms):
            return dict(new_tokens=tokens, first_ms=ms, total_ms=ms*2, finish="stop",
                        engine=dict(prompt_ms=ms, decode_ms=ms, output_tokens=output, cached_tokens=cached))
        data = {"review1": row(100, 0, 21, 20), "review2": row(200, 0, 11, 80),
                "follow1": row(30, 1000, 6, 40),
                "select": dict(grade="truncated", fields_correct=0, finish="length")}
        result = bench.summarize(data)
        self.assertEqual(result["fresh_tps"], 3000)
        self.assertEqual(result["follow_tps"], 750)
        self.assertEqual(result["decode_tps"], 250)
        self.assertEqual(result["truncated"], ["select"])

    def test_score_row_keeps_plan_order_and_omits_local_identifiers(self):
        plan = dict(stages=[dict(gpu=2, bytes=3 << 30), dict(gpu=0, bytes=2 << 30)],
                    matmul="strict", kv_format="f32", context_per_lane=8192)
        cards = [dict(gpu=i, name=name, pci="not-shared", vram_bytes=8 << 30)
                 for i, name in [(0, "Volta"), (2, "Ada")]]
        quality = dict(plan=plan, requests={}, scenario_sha256="frozen", ae=dict(sha256="build"),
                       weights=[dict(name="not-shared", sampled_sha256="q6", bytes=512)],
                       summary=dict(elapsed_s=9, truncated=[], passed=11, output_tokens=648), effort="low",
                       startup_s=2, model="model")
        row = bench.score_row(quality, "dual", cards)
        self.assertEqual(row["显卡与物理容量"], "Ada (8.0 GiB) + Volta (8.0 GiB)")
        self.assertEqual(row["工程题通过数"], 11)
        self.assertEqual(row["输出 tokens"], 648)
        self.assertIsNone(row["解码 tok/s"])
        self.assertNotIn("not-shared", str(row))
        speed = dict(plan=plan, scenario="frozen", exe_sha256="build", weights=quality["weights"],
                     startup_s=2, model="model", summary=dict(first_ms=[2], follow_ms=[1], generated=222,
                                                            total_s=3, truncated=["review1", "select"]))
        self.assertEqual(bench.score_row(speed, "dual", cards)["截断笔数"], 1)
        speed.update(variant="iq3_xxs", quantization="UD-IQ3_XXS")
        self.assertIn("UD-IQ3_XXS", bench.score_row(speed, "dual", cards)["模型"])

    def test_later_round_excludes_history_but_rejects_unseen_work(self):
        before = dict(completed=5, failed=0, cancelled=0, input_tokens=100, cached_tokens=60,
                      output_tokens=31, reasoning_tokens=0)
        after = dict(before, active=0, queued=0, completed=6, input_tokens=107, cached_tokens=62, output_tokens=34)
        recent = [dict(id="old"), dict(id="new", reason="stop", input_tokens=7, cached_tokens=2,
                                       output_tokens=3, reasoning_tokens=0)]
        server = argparse.Namespace(call={"requests": dict(requests=[], recent=recent), "stats": after}.get)

        def checked():
            usage = dict(prompt_tokens=7, completion_tokens=3, prompt_tokens_details=dict(cached_tokens=2))
            rows = {"review": dict(id="new", usage=usage, finish="stop")}
            return bench.wf.ledger_check(server, rows, since=before)[2]

        self.assertTrue(checked())
        after["completed"] += 1
        self.assertFalse(checked())


class ComparePreview(unittest.TestCase):
    def setUp(self):
        rows = {}
        for name in (*compare_preview.TURNS, "select"):
            engine = dict.fromkeys(compare_preview.WORK, 0)
            engine.update(input_tokens=100, cached_tokens=0, output_tokens=11, reasoning_tokens=0,
                          max_tokens=1024, reasoning_effort="off", reason="stop", prompt_ms=20,
                          decode_ms=30, ple_read_ms=8, draft_cost=[dict(batches=3, elapsed_ms=22)])
            rows[name] = dict(engine=engine, new_tokens=100, input_sha256=name, output_sha256="answer",
                              first_ms=21, total_ms=52, finish="stop")
        rows["select"].update(grade="wrong_answer", fields_correct=1, total_ms=500)
        self.base = dict(records=rows, model="qwen4", scenario="review", recipe="q4-boost-44",
                         devices=[{"gpu": 0}], weights=[dict(bytes=123, sampled_sha256="weights")],
                         plan=dict(matmul="guarded"), exe_sha256="binary", startup_s=4)

    def test_recompute_six_turns_and_separate_repeated_inputs(self):
        warm = deepcopy(self.base)
        warm.update(round=2, rounds=2, startup_s=0, load_id="session", summary=dict(total_s=99))
        for row in warm["records"].values():
            row["total_ms"] -= 5
            row["engine"].update(prompt_ms=15, ple_read_ms=3)
            row["engine"]["draft_cost"][0]["elapsed_ms"] = 21
        result = compare_preview.compare([self.base, warm, warm])
        cold, run, duplicate = result["reports"]
        self.assertEqual(cold["total_s"], .312)
        self.assertEqual(run["fresh_ple_read_ms"], 9)
        self.assertAlmostEqual(run["ratios"]["fresh_tps"], 4/3)
        self.assertEqual(run["ratios"]["decode_tps"], 1)
        self.assertEqual(run["delta_ms"]["prefill"], -30)
        self.assertIn("duplicate", duplicate["differences"])
        self.assertEqual({k: v["n"] for k, v in result["medians"].items()}, {"new": 1, "resident": 1})

    def test_decode_payload_excludes_prefill_and_the_grading_turn(self):
        for r in self.base["records"].values():
            r["engine"].update(expert_h2d_bytes=19, expert_prefill_bytes=12, decode_ple_ms=2)
        summary = compare_preview.measure(self.base)
        self.assertEqual(summary["decode_expert_bytes"], 6 * 7)
        self.assertEqual(summary["decode_ple_ms"], 6 * 2)

    def test_changed_output_or_work_cannot_be_paired(self):
        other = deepcopy(self.base)
        other["records"]["select"]["output_sha256"] = "different"
        other["records"]["review1"]["engine"]["drafted"] += 1
        del other["weights"]
        row = compare_preview.compare([self.base, other])["reports"][1]
        self.assertEqual(row["differences"], dict(outputs=["select.output_sha256"], missing=["weights"],
                                                  speculation=["review1.drafted"]))
        self.assertNotIn("ratios", row)
