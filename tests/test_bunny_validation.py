"""Offline review of a frozen challenger. No model or service is started."""
from contextlib import redirect_stderr
import io
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import bunny, bunny_validation as validation


def run(case, profile, ratio=1., **fields):
    stats = dict(sampled_tokens=50, finish=["stop", "stop"], decode_tps=100, prefill_tps=1000,
                 ttft_ms=1000 / ratio, total_ms=2000)
    return dict(case=case, profile=profile, input=f"task{case}", output="answer", stats=stats, **fields)


def trial(first=1.022, second=1.045):
    return dict(goal="ttft", baseline=dict(profile="A"), paired_check=True, max_runs=10,
                runs=[run(0, "A"), run(0, "B", 1.2), run(1, "B", first), run(1, "A"),
                      run(2, "A"), run(2, "B", second)])


class ValidationTest(unittest.TestCase):
    def test_mapped_auto_must_change_draft_or_verification_work(self):
        plan = dict(codec_policy="mapped", cpu_gate_workers=4, lookup_max=0, mtp_max=2, adaptive_mtp=False)
        work = dict(batches=20, drafted=40, proposed=40, rows=60)
        a = run(0, "fixed", plan=plan, verification=work)
        b = run(0, "auto", 1.2, plan=dict(plan, adaptive_mtp=True), verification=work)
        report = dict(goal="ttft", baseline=dict(profile="fixed"), runs=[a, b])
        self.assertNotIn("challenger", bunny.review(report))
        b["verification"] = dict(work, proposed=35, rows=55)
        self.assertEqual(bunny.review(report)["challenger"], "auto")
        b.update(verification=work, plan=dict(b["plan"], cpu_gate_workers=6))
        self.assertEqual(bunny.review(report)["challenger"], "auto")

    def test_inactive_cost_control_cannot_displace_a_real_lookup_change(self):
        plan = dict(adaptive_mtp=True, mtp_cost=False, lookup_max=7)
        plans = dict(auto=plan, cost=dict(plan, mtp_cost=True), lookup=dict(plan, lookup_max=15))

        def sample(name, ratio):
            turns = [dict(reason="stop", input_tokens=100, cached_tokens=hit, drafted=16,
                          proposed=15, accepted=10, verified_batches=8, verified_rows=23,
                          draft_cost=[dict(depth=2, batches=8, skipped=0)]) for hit in (0, 80)]
            row = run(0, name, ratio, plan=plans[name], turns=turns, seconds=8)
            row["stats"].update(fresh_prefill_tps=1200, follow_ms=100)
            return row

        auto, cost, lookup = sample("auto", 1), sample("cost", 1.04046), sample("lookup", 1.03691)
        report = dict(baseline=dict(profile="auto"), plans=plans, scope={}, scenario="task0",
                      goal="ttft", search="active", runs=[auto, cost, lookup])
        # Keep an archived selection reproducible, including the measured score.
        old = bunny.review(report)
        self.assertEqual(old["challenger"], "cost")
        report["check_mtp_cost"] = True
        new = bunny.review(report)
        self.assertEqual(new["challenger"], "lookup")
        self.assertEqual(new["screening"]["cost"], dict(old["screening"]["cost"], inactive_mtp_cost=True))
        partial = dict(report, runs=[auto, cost])
        self.assertNotIn("challenger", bunny.review(partial))
        self.assertFalse(bunny.search.model.rank(partial)["lookup"]["stop"])
        with patch.object(bunny, "evidence", return_value=partial):
            bunny.history(report, None, "prior")
        self.assertEqual(report["history"]["screening"], {})
        self.assertEqual(report["history"]["seconds"]["cost"], 8)

        # One veto, missing evidence or another resolved change keeps the trial live.
        width = cost["turns"][1]["draft_cost"][0]
        width["skipped"] = 1
        self.assertEqual(bunny.review(report)["challenger"], "cost")
        width["skipped"] = 0
        plans["cost"]["lookup_max"] = 15
        self.assertEqual(bunny.review(report)["challenger"], "cost")
        plans["cost"]["lookup_max"] = 7
        del cost["turns"][0]["draft_cost"]
        self.assertEqual(bunny.review(report)["challenger"], "cost")

    def test_reverse_both_sides_and_keep_both_samples(self):
        report = trial()
        check = bunny.review(report)["paired_check"]
        self.assertEqual(check, dict(status="required", cases=[1, 2]))
        order = validation.schedule(check["cases"], "A", "B")
        self.assertEqual(order, [(1, "A"), (1, "B"), (2, "B"), (2, "A")])
        report["runs"].extend(run(i, p, ratio, repeat=1) for (i, p), ratio in zip(order, [1, 1.045, 1.022, 1]))
        decision = bunny.review(report)
        self.assertEqual(decision["status"], "eligible")
        self.assertEqual(decision["paired_check"]["status"], "complete")
        for pair in decision["validation"]:
            self.assertAlmostEqual(pair["score"], math.sqrt(1.022 * 1.045))
            self.assertAlmostEqual(pair["ratios"]["ttft"], pair["score"])
            self.assertEqual(len(pair["samples"]), 2)
        # Arithmetic mean is exactly 1.03. The geometric mean is below it.
        report["runs"][5]["stats"]["ttft_ms"] = 1000 / 1.04
        report["runs"][-2]["stats"]["ttft_ms"] = 1000 / 1.02
        self.assertEqual(bunny.review(report)["status"], "inconclusive")

    def test_only_independent_viable_pairs_trigger(self):
        self.assertEqual(bunny.review(trial(1.01, 1.05))["paired_check"]["cases"], [1, 2])
        self.assertEqual(bunny.review(trial(1.2, 1.04))["paired_check"]["cases"], [2])
        self.assertNotIn("paired_check", bunny.review(trial(1.009, 1.04)))
        self.assertEqual(bunny.review(trial(1.06, 1.1))["status"], "eligible")
        report = trial()
        for row in report["runs"][-2:]:
            row["input"] = "task0"
        self.assertNotIn("paired_check", bunny.review(report))
        report = trial(1.04, 1.04)
        del report["paired_check"]
        self.assertEqual(bunny.review(report)["status"], "eligible")

    def test_no_subset_retry_or_budget_bypass(self):
        report = trial(1.04, 1.04)
        rows = report["runs"]
        rows.extend([run(1, "A", repeat=1), run(1, "B", 1.1, repeat=1)])
        self.assertEqual(bunny.review(report)["paired_check"]["status"], "incomplete")
        self.assertEqual(bunny.review(report)["status"], "inconclusive")
        rows[-2:] = reversed(rows[-2:])
        self.assertEqual(bunny.review(report)["status"], "invalid_runs")

    def test_plain_trials_also_freeze_the_winner_before_holdouts(self):
        report = trial(1.1, 1.2)
        del report["paired_check"]
        report["screening_order"] = ["A", "B"]
        rows = report["runs"]
        self.assertEqual(bunny.review(report)["status"], "eligible")
        for changed in (rows + [run(2, "C")], rows + [run(0, "C")],
                        rows[:2] + rows[3:1:-1] + rows[4:]):
            self.assertEqual(bunny.review(dict(report, runs=changed))["status"], "invalid_runs")
        report["screening_order"].append("unmeasured")
        self.assertEqual(bunny.review(report)["status"], "invalid_runs")

    def test_controller_never_starts_an_unaffordable_batch(self):
        for limit, end, reason in [(8, 30, "run_budget"), (10, 8, "time_budget")]:
            report = trial(1.04, 1.04)
            samples = {(r["case"], r["profile"]): dict(r, plan={}, seconds=1) for r in report["runs"]}
            report.update(runs=[], max_runs=limit, plans={"A": {}, "B": {}}, screening_order=["A", "B"])
            session = SimpleNamespace(a=SimpleNamespace(max_runs=limit), end=end,
                                      measure=lambda profile, case: samples[case, profile])
            with patch.object(bunny, "clock", lambda: len(report["runs"])), patch.object(bunny, "write"), \
                    redirect_stderr(io.StringIO()):
                bunny.calibrate(session, report, range(3), None)
            self.assertEqual(len(report["runs"]), 6)
            decision = bunny.review(report)
            self.assertEqual(decision["status"], "inconclusive")
            self.assertEqual(decision["paired_check"]["reason"], reason)

    def test_guards_apply_to_individual_measurements(self):
        report = trial(1.2, 1.04)
        report["runs"][-1]["stats"]["decode_tps"] = 94
        self.assertNotIn("paired_check", bunny.review(report))
        report["runs"][-1]["stats"]["decode_tps"] = 100
        a, b = run(2, "A", repeat=1), run(2, "B", 1.08, repeat=1)
        report["runs"].extend([b, a])
        b["stats"]["decode_tps"] = 94
        self.assertEqual(bunny.review(report)["status"], "regressed")
        b["stats"]["decode_tps"] = 100
        a["output"] = b["output"] = "different on both sides"
        self.assertEqual(bunny.review(report)["status"], "output_changed")
        b["failures"] = {"follow_cache": "missing_history"}
        self.assertEqual(bunny.review(report)["status"], "incomplete")

    def test_cost_pairs_by_attempt_and_weights_tasks_equally(self):
        report = trial(1.2, 1.04)
        a, b = run(2, "A", repeat=1), run(2, "B", 1.08, repeat=1)
        report["runs"].extend([b, a])
        for row, ms in zip(report["runs"][2:], [1900, 2000, 2000, 1800, 2600, 3000]):
            row["stats"]["total_ms"] = ms
        report["elapsed"] = 1
        for row in report["runs"]:
            row["startup_s"] = 1.15 if row["profile"] == "B" else 1
        report["decision"] = bunny.review(report)
        cost = bunny.report_cost(report)
        self.assertEqual([r["saved_ms"] for r in cost["runs"][2:] if r["profile"] == "B"], [100, 200, 400])
        self.assertEqual(cost["holdouts"]["tasks"], 2)
        self.assertEqual(cost["holdouts"]["mean_saved_ms"], 200)

        def price(tasks, span):
            return bunny.report_cost(report, horizon=tasks, load_span=span)["holdouts"]["adoption"]

        frequent = price(5, 1)
        self.assertEqual(frequent["min_span"], 2)
        self.assertEqual(frequent["advice"], "varies_by_task")
        self.assertEqual([c["direct_ms"] for c in frequent["cases"]], [-250, 750])
        short = price(5, 2)
        self.assertEqual((short["loads"], short["direct_ms"], short["net_ms"]), (3, 550, -450))
        self.assertEqual(short["advice"], "use_existing")
        self.assertEqual(price(20, 2)["advice"], "pays_back")
        report["decision"]["status"] = "inconclusive"
        self.assertNotIn("adoption", bunny.report_cost(report)["holdouts"])
        a["output"] = b["output"] = "drift"
        self.assertNotIn("holdouts", bunny.report_cost(report))
