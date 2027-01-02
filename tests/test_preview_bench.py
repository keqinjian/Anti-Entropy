"""Offline checks for the Windows preview's benchmark and serving recipes."""
import argparse
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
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

    def distinct(self):
        other = deepcopy(self.base)
        self.base["load_id"] = "base"
        other["load_id"] = "candidate"
        return other

    def test_matching_seven_answers_need_not_mean_matching_verification_work(self):
        for name, n, rows, batches in zip(compare_preview.TURNS, (1, 2, 11, 1, 3, 4),
                                          (0, 2, 16, 0, 4, 3), (0, 1, 7, 0, 2, 1)):
            self.base["records"][name]["engine"].update(output_tokens=n, verified_rows=rows,
                                                        verified_batches=batches)
        # The seventh turn is a grading check, not part of the timed cohort.
        self.base["records"]["select"]["engine"].update(verified_rows=900, verified_batches=300)
        other = self.distinct()
        other["records"]["review2"]["engine"].update(verified_rows=22, verified_batches=8)
        other["plan"]["matmul"] = "other"
        cold, run = compare_preview.compare([self.base, other])["reports"]
        self.assertEqual(cold["verification_work"], dict(generated_tokens=22, first_tokens=6,
                         decode_tokens=16, verified_rows=25, verified_batches=11, rows_per_decode_token=25/16))
        self.assertEqual(run["verification_work"]["rows_per_decode_token"], 31/16)
        self.assertEqual(run["work_comparison"], dict(matched=True, same_verification_counts=False,
                         verified_rows_delta=6, verified_batches_delta=1))
        self.assertEqual(run["differences"]["setup"], ["plan"])
        self.assertNotIn("ratios", run)
        # Equal totals also do not prove equal per-turn verification counts.
        other["records"]["review2"]["engine"].update(verified_rows=15, verified_batches=7)
        other["records"]["follow1"]["engine"]["verified_rows"] = 3
        result = compare_preview.compare([self.base, other])
        row = result["reports"][1]
        self.assertEqual(row["work_comparison"], dict(matched=True, same_verification_counts=False,
                         verified_rows_delta=0, verified_batches_delta=0))
        self.assertNotIn("ratios", row)
        for i, report in enumerate(result["reports"]):
            report["file"] = f"{i}.json"
        with patch("sys.stdout", new_callable=StringIO) as out:
            compare_preview.display(result)
        self.assertIn("per-turn verification counts differ", out.getvalue())
        self.assertIn("+0 rows, +0 batches", out.getvalue())

    def test_select_only_changes_do_not_relax_strict_ratios(self):
        other = self.distinct()
        other["records"]["select"].update(output_sha256="new", grade="correct")
        other["records"]["select"]["engine"].update(verified_batches=4, verified_rows=9)
        cold, row = compare_preview.compare([self.base, other])["reports"]
        self.assertEqual(cold["verification_work"], row["verification_work"])
        self.assertTrue(row["work_comparison"]["matched"])
        self.assertTrue(row["work_comparison"]["same_verification_counts"])
        self.assertNotIn("ratios", row)

    def test_work_pair_checks_every_timed_input_output_and_cache(self):
        for field, value, engine in (("input_sha256", "different", False),
                                     ("output_sha256", "different", False),
                                     ("output_tokens", 12, True),
                                     ("reasoning_tokens", 1, True),
                                     ("max_tokens", 64, True),
                                     ("reasoning_effort", "low", True),
                                     ("cached_tokens", 1, True)):
            with self.subTest(field=field):
                other = self.distinct()
                target = other["records"]["follow3"]
                (target["engine"] if engine else target)[field] = value
                if field == "cached_tokens":
                    target["new_tokens"] -= 1
                row = compare_preview.compare([self.base, other])["reports"][1]
                self.assertFalse(row["work_comparison"]["matched"])
                self.assertIn("follow3." + field, row["work_comparison"]["reasons"])
                self.assertNotIn("ratios", row)
        other = self.distinct()
        del other["records"]["review1"]["input_sha256"]
        self.assertFalse(compare_preview.compare([self.base, other])["reports"][1]["work_comparison"]["matched"])

    def test_length_is_bounded_evidence_and_must_match(self):
        self.base["records"]["review1"]["finish"] = "length"
        self.base["records"]["review1"]["engine"].update(reason="length", max_tokens=11)
        other = self.distinct()
        row = compare_preview.compare([self.base, other])["reports"][1]
        self.assertEqual(row["truncated"], ["review1"])
        self.assertTrue(row["work_comparison"]["matched"])
        self.assertIn("ratios", row)
        # EOS can be counted at the exact cap, but its termination reason differs.
        other["records"]["review1"]["finish"] = "stop"
        other["records"]["review1"]["engine"]["reason"] = "stop"
        row = compare_preview.compare([self.base, other])["reports"][1]
        self.assertFalse(row["work_comparison"]["matched"])
        self.assertNotIn("ratios", row)
        self.base["records"]["review1"]["engine"]["max_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "inconsistent output count"):
            compare_preview.measure(self.base)

    def test_invalid_or_missing_verification_is_never_zero_work(self):
        for value in (None, float("nan"), float("inf"), -1, True, 1.5):
            with self.subTest(value=value):
                other = self.distinct()
                e = other["records"]["follow2"]["engine"]
                if value is None:
                    del e["verified_rows"]
                else:
                    e["verified_rows"] = value
                row = compare_preview.compare([self.base, other])["reports"][1]
                self.assertIsNone(row["verification_work"]["verified_rows"])
                self.assertIsNone(row["verification_work"]["rows_per_decode_token"])
                self.assertFalse(row["work_comparison"]["matched"])
                self.assertNotIn("ratios", row)
                json.dumps(row, allow_nan=False)
        other = self.distinct()
        other["records"]["review1"]["engine"].update(verified_rows=0, verified_batches=1)
        other["records"]["follow1"]["engine"].update(verified_rows=20, verified_batches=1)
        # Per-turn contradictions must not be masked by plausible sums.
        row = compare_preview.compare([self.base, other])["reports"][1]
        self.assertIsNone(row["verification_work"]["verified_batches"])
        self.assertFalse(row["work_comparison"]["matched"])
        self.assertNotIn("ratios", row)

    def test_ledger_and_individual_timing_validation(self):
        for field, value in (("output_tokens", True), ("output_tokens", 1025), ("cached_tokens", 101),
                             ("input_tokens", float("inf")), ("reasoning_tokens", -1),
                             ("prompt_ms", -1), ("decode_ms", float("nan")), ("ple_read_ms", float("inf"))):
            with self.subTest(field=field):
                other = self.distinct()
                row = other["records"]["review2"]
                row["engine"][field] = value
                if field == "cached_tokens":
                    row["new_tokens"] = -1
                with self.assertRaises(ValueError):
                    compare_preview.compare([self.base, other])
        for field in ("first_ms", "p95_gap_ms", "total_ms"):
            other = self.distinct()
            other["records"]["follow2"][field] = float("nan")
            with self.assertRaisesRegex(ValueError, "invalid timing"):
                compare_preview.compare([self.base, other])
        other = self.distinct()
        other["records"]["select"]["fields_correct"] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid grade"):
            compare_preview.compare([self.base, other])

    def test_zero_decode_steps_do_not_invent_a_rate(self):
        for name in compare_preview.TURNS:
            self.base["records"][name]["engine"]["output_tokens"] = 1
        work = compare_preview.verification_work(self.base["records"])
        self.assertEqual(work["decode_tokens"], 0)
        self.assertEqual(work["first_tokens"], 6)
        self.assertIsNone(work["rows_per_decode_token"])
        # The existing strict speed gate still requires positive decode throughput.
        with self.assertRaisesRegex(ValueError, "timing"):
            compare_preview.measure(self.base)

    def test_one_impossible_turn_cannot_lower_aggregate_time(self):
        for field in ("total_ms", "first_ms", "prompt_ms", "decode_ms"):
            other = self.distinct()
            turn = other["records"]["review1"]
            (turn if field in turn else turn["engine"])[field] = 53 if field == "first_ms" else 0
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "invalid timing"):
                compare_preview.measure(other)

    def test_invalid_signatures_do_not_match_each_other(self):
        self.base["records"]["review1"]["output_sha256"] = False
        self.base["weights"][0]["sampled_sha256"] = None
        row = compare_preview.compare([self.base, self.distinct()])["reports"][1]
        self.assertEqual(row["differences"]["missing"], ["review1.output_sha256", "weights"])
        self.assertFalse(row["work_comparison"]["matched"])
        self.assertNotIn("ratios", row)

    def test_anonymous_copy_and_repeated_ledger_id_are_not_independent(self):
        copy = dict(deepcopy(self.base), startup_s=5)
        result = compare_preview.compare([self.base, copy])
        self.assertEqual(result["medians"]["new"]["n"], 1)
        self.base["records"]["review1"]["engine"]["id"] = "same"
        other = self.distinct()
        self.assertIn("duplicate", compare_preview.compare([self.base, other])["reports"][1]["differences"])
        other["records"]["review1"]["id"] = "different"
        with self.assertRaisesRegex(ValueError, "request ID"):
            compare_preview.compare([self.base, other])

    def test_repeated_process_round_or_any_timed_request_is_unpaired(self):
        other = self.distinct()
        for n in compare_preview.TURNS:
            self.base["records"][n]["id"] = "base-" + n
            other["records"][n]["id"] = "other-" + n
        overlapping = deepcopy(other)
        overlapping["load_id"] = "third"
        for n in compare_preview.TURNS[:-1]:
            overlapping["records"][n]["id"] = "third-" + n
        rows = compare_preview.compare([self.base, other, deepcopy(other), overlapping])["reports"]
        self.assertEqual(rows[1]["work_comparison"], dict(matched=True, same_verification_counts=True,
                         verified_rows_delta=0, verified_batches_delta=0))
        self.assertIn("ratios", rows[1])
        for repeated in rows[2:]:
            self.assertIn("duplicate", repeated["differences"])
            self.assertFalse(repeated["work_comparison"]["matched"])
            self.assertNotIn("ratios", repeated)
        # Legacy anonymous reports cannot get a second vote by repeating the exact report.
        del self.base["load_id"]
        for n in compare_preview.TURNS:
            del self.base["records"][n]["id"]
        row = compare_preview.compare([self.base, deepcopy(self.base)])["reports"][1]
        self.assertFalse(row["work_comparison"]["matched"])

    def test_duplicate_timed_request_in_reference_blocks_all_pairing(self):
        other = self.distinct()
        self.base["records"]["review1"]["id"] = "repeated"
        self.base["records"]["follow2"]["id"] = "repeated"
        result = compare_preview.compare([self.base, other])
        for row in result["reports"]:
            self.assertIn("duplicate", row["differences"])
            self.assertFalse(row["work_comparison"]["matched"])
            self.assertNotIn("ratios", row)
        self.assertEqual(result["medians"], {})

    def test_cli_keeps_json_counts_when_speed_ratios_are_refused(self):
        other = self.distinct()
        other["records"]["review1"]["engine"].update(verified_rows=8, verified_batches=2)
        command = [sys.executable, str(Path(compare_preview.__file__).resolve())]
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("base.json", "run.json")]
            paths[0].write_text(json.dumps(self.base), encoding="utf-8")
            paths[1].write_text(json.dumps(other), encoding="utf-8")
            args = command + [str(path) for path in paths]
            run = subprocess.run(args + ["--json"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, run.stderr)
            report = json.loads(run.stdout)["reports"][1]
            self.assertEqual(report["work_comparison"]["verified_rows_delta"], 8)
            self.assertNotIn("ratios", report)
            run = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn("not a speed comparison", run.stdout)
            other["records"]["review1"]["engine"]["verified_rows"] = float("nan")
            paths[1].write_text(json.dumps(other), encoding="utf-8")
            run = subprocess.run(args + ["--json"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertFalse(json.loads(run.stdout)["reports"][1]["work_comparison"]["matched"])
            other["records"]["review1"]["first_ms"] = float("nan")
            paths[1].write_text(json.dumps(other), encoding="utf-8")
            run = subprocess.run(args + ["--json"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("invalid timing", run.stderr)
            self.assertNotIn("Traceback", run.stderr)
