"""Offline paired Boost selection. No engine or model required."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import bunny_precision as precision, session_bench


def pair(prefix=16, *, ms=2100, paths=True, lost=False):
    fast = prefix != 16
    plan = dict(model_id="qwen4-35b-a3b", matmul="guarded", parallel=1, effective_vram_bytes=16 << 30,
                context_per_lane=65536, kv_format="mixed", stages=[dict(gpu=0, end=40, bytes=prefix + 5)],
                boost_prefix=prefix, boost_attention="fast" if fast else "default")
    deployment = dict(plan=plan, gpu=0, devices=[dict(gpu=0, sm=86, name="GPU", pci="01:00", vram_bytes=24 << 30)],
                      matmul="guarded", ae=dict(sha256="build"), weights=[dict(sampled_sha256="weights")],
                      options=["--matmul", "boost", "--cores", "8"] + (precision.options(f"{prefix}+fast") if fast else []))
    def ledger(n, enabled=True):
        tail = n * (40-max(1, prefix)) if enabled else 0
        fp32 = n * int(prefix > 0) if enabled else 40*n
        return dict(prefill_dense_rows=dict(f16=tail, fp32=40*n-tail),
                    prefill_expert_rows=dict(i8x2=tail, i8x3=40*n-tail-fp32, fp32=fp32))

    steps, cached = {}, 0
    for k in session_bench.STEPS:
        engine = dict(input_tokens=cached+4096, cached_tokens=cached, output_tokens=21, prompt_ms=ms/10,
                      decode_ms=ms/10, **ledger(4096))
        steps[k] = dict(ok=True, engine=engine, first_ms=ms/10, start_ms=0, total_ms=ms/5,
                        cache_shortfall=0, input_sha256=k, output_sha256=str(prefix), new_tokens=4096,
                        finish="tool_calls" if k == "inspect" else "stop")
        cached += 4096+21
    session = dict(format="ae.session.v1", requests=steps, scenario_sha256="task", **deployment,
                   summary=dict(drained=True, balanced=True, passed=5, elapsed_ms=ms))
    checks = {}
    for i in range(4):
        ok = i != (1 if lost else 2)
        checks[str(i)] = dict(input_sha256=str(i), new_tokens=2048, finish="stop", ok=ok,
                              output_sha256=str(prefix), verdict="pass" if ok else "wrong_answer",
                              engine=ledger(2048, paths))
    quality = dict(format="ae.quality.v1", scenario_sha256="held", suite="test", effort="off", max_tokens=1024, **deployment,
                   requests=checks, summary=dict(total=4, passed=3, drained=True, balanced=True, path_misses={},
                                                repeating=[]))
    quality["options"] = ["--", "--cores", "8", "--matmul", "boost", *deployment["options"][4:]]
    return session, quality


class Precision(unittest.TestCase):
    def test_runner_serializes_only_allowed_candidates(self):
        calls = []
        def run(cmd, **kwargs):
            path = Path(cmd[cmd.index("--out")+1])
            calls.append(path.name)
            self.assertEqual(cmd[cmd.index("--")+1:][:4], ["--matmul", "boost", "--cores", "8"])
            fast = "--boost-prefix" in cmd
            if fast:
                self.assertEqual(cmd[-4:], precision.options("8+fast"))
            quality = "quality" in cmd
            self.assertIn("1536" if quality else "143", cmd)
            reports = pair(8, ms=1700) if fast else pair()
            path.write_text(json.dumps(reports[int(quality)]), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0)

        out = StringIO()
        with TemporaryDirectory() as tmp, patch.object(subprocess, "run", run), redirect_stdout(out), redirect_stderr(StringIO()):
            precision.main(["--run", str(Path(tmp)/"trial"), "--ae", "ae", "--weights", "model",
                            "--allow", "8+fast", "--", "--cores", "8"])
        self.assertEqual(calls, [f"{n}.{task}.json" for n in ("16+default", "8+fast") for task in ("session", "quality")])
        self.assertEqual(json.loads(out.getvalue())["selected"], "8+fast")

    def test_owner_grant_and_lost_task_budget(self):
        pairs = [pair(), pair(8, ms=1800), pair(0, ms=1600, lost=True)]
        self.assertEqual(precision.select(pairs)["options"], [])
        allow = ["8+fast", "0+fast"]
        decision = precision.select(pairs, allow)
        self.assertEqual(decision["options"], ["--boost-prefix", "8", "--boost-attention", "fast"])
        self.assertFalse(decision["trials"]["8+fast"]["same_transcript"])
        self.assertEqual(decision["trials"]["0+fast"]["lost"], ["1"])
        self.assertEqual(precision.select(pairs, allow, max_lost=1)["selected"], "0+fast")

    def test_missing_evidence_and_mismatched_scopes(self):
        for key in ("devices", "weights", "ae"):
            run, quality = pair(8, ms=1700)
            del quality[key]
            self.assertEqual(precision.select([pair(), (run, quality)], ["8+fast"])["status"], "keep")
        run = pair(8, ms=1500)
        run[0]["devices"][0]["pci"] = "04:00"
        self.assertEqual(precision.select([pair(), run], ["8+fast"])["status"], "keep")
        run = pair(8, ms=1500)
        run[1]["options"][2] = "12"
        self.assertEqual(precision.select([pair(), run], ["8+fast"])["status"], "keep")
        decision = precision.select([pair(paths=False), pair(8, ms=1500, paths=False)], ["8+fast"])
        self.assertIn("holdout_path_unconfirmed", decision["trials"]["8+fast"]["reasons"])
        run = pair(8, ms=1500)
        run[0]["requests"]["inspect"]["engine"] = pair(4)[0]["requests"]["inspect"]["engine"]
        self.assertEqual(precision.select([pair(), run], ["8+fast"])["status"], "keep")

    def test_partial_run_reports_the_actual_failure(self):
        run = pair(0, ms=1400)
        steps = run[0]["requests"]
        steps["small"].update(ok=False, mismatch="unexpected_tool")
        del steps["medium"]
        result = precision.select([pair(), run], ["0+fast"])
        self.assertEqual(result["status"], "keep")
        self.assertIn("small (unexpected_tool)", result["trials"]["0+fast"]["reasons"][0])

    def test_archived_edit_can_only_veto(self):
        def archived(run, failed=None):
            plan = run[0]["plan"]
            edit = dict(format="ae.long-edit.v1", model=plan["model_id"], plan=plan, binary_sha256="old",
                        target=210000, back=9216, output=320, source_sha256="prompt",
                        records=[dict(name=k, input_sha256=k, ok=k != failed, finish="stop")
                                 for k in ("cold", "follow", "edit")])
            return (*run, edit)
        base = archived(pair())
        trial = archived(pair(8, ms=1700), "edit")
        decision = precision.select([base, trial], ["8+fast"], max_lost=1)
        self.assertEqual(decision["selected"], precision.DEFAULT)
        self.assertIn("history_failure", decision["trials"]["8+fast"]["reasons"])
        self.assertEqual(precision.select([base, pair(8, ms=1700)], ["8+fast"])["status"], "keep")

    def test_shorter_generation_does_not_buy_promotion(self):
        run = pair(8, ms=1800)
        for row in run[0]["requests"].values():
            row["engine"].update(output_tokens=11, decode_ms=105)
        decision = precision.select([pair(), run], ["8+fast"])
        trial = decision["trials"]["8+fast"]
        self.assertGreater(trial["ratios"]["complete"], 1.03)
        self.assertLess(trial["ratios"]["equal_output_estimate"], 1)
        self.assertIn("insufficient_speedup", trial["reasons"])

    def test_duplicate_schedule_cannot_hide_failed_evidence(self):
        def failed():
            run = pair(8, ms=1500)
            run[0]["requests"]["review"].update(ok=False, mismatch="wrong_answer")
            return run

        for first, second in ((pair(8, ms=1700), failed()),
                              (failed(), pair(8, ms=1700)), (failed(), failed())):
            with self.subTest(first=first[0]["requests"]["review"]["ok"],
                              second=second[0]["requests"]["review"]["ok"]):
                result = precision.select([pair(), first, second, pair(0, ms=1400)], ["8+fast", "0+fast"])
                self.assertEqual((result["status"], result["selected"], result["options"]),
                                 ("keep", precision.DEFAULT, []))
                self.assertEqual(result["error"], "duplicate schedule: 8+fast")
                self.assertIn(result["error"], result["trials"]["pair_2"]["reasons"])
                failures = result["trials"]["8+fast"]["reasons"] + result["trials"]["pair_2"]["reasons"]
                self.assertTrue(any("review (wrong_answer)" in reason for reason in failures))
                # Keep diagnostics for a distinct valid alternative, but do
                # not recommend it from an invalid comparison set either.
                self.assertEqual(result["trials"]["0+fast"]["reasons"], [])
                self.assertGreater(result["trials"]["0+fast"]["score"], 1)

    def test_duplicate_default_or_unapproved_schedule_also_refused(self):
        bad_default = pair()
        bad_default[0]["requests"]["review"]["ok"] = False
        bad_unapproved = pair(0)
        del bad_unapproved[1]["devices"]
        for reports, schedule in (([pair(), pair(8, ms=1700), bad_default], precision.DEFAULT),
                                  ([pair(), bad_unapproved, pair(8, ms=1700), pair(0)], "0+fast"),
                                  ([pair(), pair(0), pair(0), pair(8, ms=1700)], "0+fast")):
            with self.subTest(schedule=schedule):
                result = precision.select(reports, ["8+fast"])
                self.assertEqual(result["status"], "keep")
                self.assertEqual(result["error"], f"duplicate schedule: {schedule}")
                self.assertEqual(result["trials"]["8+fast"]["reasons"], [])

    def test_offline_cli_refuses_duplicate_failed_report(self):
        good = pair(8, ms=1700)
        failed = pair(8, ms=1500)
        del failed[0]["requests"]["review"]
        with TemporaryDirectory() as tmp:
            args = ["--allow", "8+fast"]
            for i, reports in enumerate([pair(), good, failed]):
                args.append("--pair")
                for j, report in enumerate(reports):
                    path = Path(tmp) / f"pair-{i}-{j}.json"
                    path.write_text(json.dumps(report), encoding="utf-8")
                    args.append(str(path))
            out = StringIO()
            with redirect_stdout(out):
                precision.main(args)
            result = json.loads(out.getvalue())
            self.assertEqual(result["status"], "keep")
            self.assertEqual(result["error"], "duplicate schedule: 8+fast")
            self.assertIn("invalid evidence: missing turn: review", result["trials"]["pair_2"]["reasons"])

    def test_duplicate_quality_loss_is_visible_in_either_order(self):
        good = pair(8, ms=1700)
        lost = pair(8, ms=1500, lost=True)
        lost[1]["requests"]["1"].update(finish="length", verdict="truncated")
        for first, second in ((good, lost), (lost, good)):
            with self.subTest(first=first[1]["requests"]["1"]["ok"]):
                result = precision.select([pair(), first, second], ["8+fast"])
                self.assertEqual(result["status"], "keep")
                self.assertEqual(result["options"], [])
                self.assertEqual(result["error"], "duplicate schedule: 8+fast")
                self.assertIn(result["error"], result["trials"]["pair_2"]["reasons"])
                losing = result["trials"]["pair_2" if first is good else "8+fast"]
                self.assertEqual(losing["lost"], ["1"])
                self.assertEqual(losing["new_truncations"], ["1"])
                self.assertIn("loss_budget", losing["reasons"])
                self.assertIn("new_truncation", losing["reasons"])

    def test_explicit_default_allow_does_not_turn_control_into_trial(self):
        allowed = [precision.DEFAULT, "8+fast"]
        result = precision.select([pair(), pair(8, ms=1700)], allowed)
        self.assertEqual(result["selected"], "8+fast")
        self.assertEqual(list(result["trials"]), ["8+fast"])
        result = precision.select([pair(), pair(8, ms=1700), pair()], allowed)
        self.assertEqual((result["status"], result["selected"], result["options"]),
                         ("keep", precision.DEFAULT, []))
        self.assertEqual(result["error"], "duplicate schedule: 16+default")
        self.assertEqual(result["trials"]["pair_2"]["reasons"], [result["error"]])

    def test_duplicate_schedule_with_malformed_device_entry(self):
        good = pair(8, ms=1700)
        malformed = pair(8, ms=1500)
        malformed[0]["devices"] = [None]
        for first, second in ((good, malformed), (malformed, good)):
            with self.subTest(first=first[0]["devices"]):
                result = precision.select([pair(), first, second], ["8+fast"])
                self.assertEqual(result["status"], "keep")
                self.assertEqual(result["error"], "duplicate schedule: 8+fast")
                self.assertIn(result["error"], result["trials"]["pair_2"]["reasons"])
                invalid = result["trials"]["pair_2" if first is good else "8+fast"]
                self.assertTrue(any(r.startswith("invalid evidence:") for r in invalid["reasons"]))
