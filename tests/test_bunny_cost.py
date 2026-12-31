"""The cost ledger never upgrades evidence or uses screening scores as holdouts."""
import json
import unittest

from tools.bunny_cost import report_cost, warm_comparison


def trial(first, second):
    runs = []
    for case, duration in enumerate((5, first, second)):
        for profile, ms, load in (("v2", 100, 1), ("v2:mtp=auto", duration, 1.05)):
            runs.append(dict(case=case, profile=profile, startup_s=load, seconds=2, input=f"private{case}",
                             output="private", stats=dict(total_ms=ms, sampled_tokens=8, finish="stop")))
    return dict(baseline=dict(profile="v2"), decision=dict(challenger="v2:mtp=auto"),
                elapsed=12, policy=dict(tasks_per_load=10), runs=runs)


class CostTest(unittest.TestCase):
    def test_holdout_payback(self):
        report = report_cost(trial(70, 90))
        self.assertNotIn("private", json.dumps(report, allow_nan=False))
        held = report["holdouts"]
        self.assertEqual(held["mean_saved_ms"], 20)
        self.assertEqual(held["trial_payback_hot_tasks"], 600)
        self.assertEqual(held["startup_payback_tasks"], 3)
        self.assertEqual(held["trial_payback_loads"], 80)
        self.assertEqual(held["signal"], "stop_routing_search")

    def test_clairvoyant_switch_only_on_matched_pairs(self):
        report = trial(70, 110)
        held = report_cost(report)["holdouts"]
        self.assertEqual(held["best_static_ms"], 180)
        self.assertEqual(held["free_switch_ms"], 170)
        self.assertEqual(held["reload_routing_headroom_ms"], 0)
        self.assertEqual(held["routing_probe_payback_tasks"], 400)
        report["runs"][-2]["startup_s"] = .004
        self.assertEqual(report_cost(report)["holdouts"]["reload_routing_headroom_ms"], 6)
        report["runs"][-1]["output"] = "changed"
        self.assertNotIn("holdouts", report_cost(report))

    def test_concurrent_work_is_not_wall_time(self):
        report = trial(70, 90)
        step = dict(prompt_ms=15, decode_ms=60, output_tokens=4, proposed=3,
                    accepted=1, verified_rows=5, verified_batches=2)
        report["runs"][0]["workflow"] = dict(steps=dict(one=step, two=step))
        row = report_cost(report)["runs"][0]
        self.assertEqual(row["task_ms"], 100)
        self.assertEqual(row["decode_ms"], 120)
        self.assertEqual(row["decode_tokens"], 6)
        self.assertEqual(row["rows_per_step"], 10/6)
        self.assertNotIn("expert_decode_bytes", row)

    def test_replay_preserves_failed_tasks(self):
        one = dict(input_sha256="in", output_sha256="out", finish="stop", total_ms=12,
                   new_tokens=5, ok=True, engine=dict(output_tokens=2))
        run = dict(weights=[1], plan=dict(matmul="strict"),
                   requests=dict(cold=one, a=one, b=dict(one, ok=False)))
        result = warm_comparison(run, run)
        self.assertEqual(result["baseline"]["task_ms"], 24)
        self.assertEqual(result["signal"], "timing_only")
