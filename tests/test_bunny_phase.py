"""Cold/warm, traffic and admission checks for offline phase rankings."""
import argparse
import unittest

from tools import bunny_phase as phase


def arm(name, fixed, step, transfer, load=100, steps=10, warmup=None):
    plan = dict(model_id="qwen4", codec_policy=name, codec_decision="", matmul="strict", parallel=1,
                prefix_cache=False, context_per_lane=4096, host_weights=64, ple_mapping_bytes=0,
                pinned_bytes=1, peak_pinned_bytes=1, stages=[dict(gpu=1, bytes=128)], vram_bytes=128,
                elastic_slots=128 if name == "elastic" else 0)
    rows = []
    for i in range(2):
        request = dict(id=str(i), input_tokens=1024, output_tokens=steps+1, reason="length")
        metrics = dict(**request, cached_tokens=0, decode_ms=step*steps, expert_prefill_bytes=100,
                       expert_h2d_bytes=100+steps*transfer)
        if warmup:
            ms, uploads = warmup
            metrics.update(decode_warmup_steps=32, decode_warmup_ms=32*ms, decode_warmup_bytes=32*uploads)
            metrics["decode_ms"] += 32*(ms-step)
            metrics["expert_h2d_bytes"] += 32*(uploads-transfer)
        rows.append(dict(**request, wall_ms=fixed+metrics["decode_ms"], prompt_sha256="a", output_sha256="b", metrics=metrics))
    return dict(policy=name, devices=[dict(gpu=1)], load_ms=load, plan=plan, rows=rows)


class TestBunnyPhase(unittest.TestCase):
    def test_goal_comparison_keeps_caps_and_checks_native_result(self):
        common = ["--gpu", "1", "--goal", "balanced", "--vram-mib", "8192"]
        name = "mapped@prefill"
        options = phase.trial_options(common, name)
        self.assertEqual(options, ["--gpu", "1", "--goal", "prefill", "--vram-mib", "8192",
                                   "--codec-policy", "mapped", "--no-prefix-cache"])
        self.assertEqual(common[3], "balanced")
        plan = dict(codec_policy="mapped", codec_decision="", mapped_expert_bytes=64, goal="balanced")
        self.assertFalse(phase.layout_applied(name, plan))
        plan["goal"] = "prefill"
        self.assertTrue(phase.layout_applied(name, plan))

    def test_shortlist(self):
        plan = arm("baseline", 500, 10, 10)["plan"]
        self.assertEqual(phase.candidates(plan), [])
        self.assertEqual(phase.candidates(plan, [{"sm": 70}]), ["phase"])
        plan["expert_cache_slots"] = 512
        self.assertEqual(phase.candidates(plan), ["phase", "elastic", "mapped"])
        self.assertIn("adaptive", phase.candidates(dict(plan, adaptive_layers=0)))
        plan["stages"].append(dict(gpu=2))
        self.assertEqual(phase.candidates(plan), ["phase", "elastic", "mapped"])
        plan["expert_cache_slots"] = 0
        self.assertEqual(phase.candidates(plan), ["phase"])

    def test_adaptive_must_unlock_mapped_layers(self):
        plan = arm("adaptive", 10, 2, 7)["plan"]
        plan.update(adaptive_layers=2, mapped_expert_bytes=1)
        self.assertTrue(phase.layout_applied("adaptive", plan))
        for changes in (dict(adaptive_layers=0), dict(mapped_expert_bytes=0), dict(codec_decision="unchanged: budget")):
            self.assertFalse(phase.layout_applied("adaptive", dict(plan, **changes)))

    def test_residency_screen_keeps_distinct_native_paths_at_the_same_window(self):
        stages = [dict(gpu=1, begin=0, end=15), dict(gpu=0, begin=15, end=40, slots=943)]
        base = dict(stages=stages, prefill_window=1024, mtp_max=2, adaptive_layers=0,
                    goal="balanced", codec_policy="mapped", mapped_expert_bytes=100, codec_decision="")
        adaptive = dict(base, codec_policy="adaptive", adaptive_layers=2)

        def screen(**changes):
            arms = {"adaptive": adaptive, "adaptive@decode": dict(adaptive, goal="decode", **changes)}
            return phase.residency_candidates(base, arms.__getitem__)

        selected, skipped = screen()
        self.assertEqual(list(selected), ["adaptive"])
        self.assertIn("same resolved plan", skipped["adaptive@decode"])
        shifted = [dict(stages[0], end=16), dict(stages[1], begin=16)]
        for change in (dict(stages=shifted), dict(ple_mapping_bytes=10), dict(graph=False)):
            self.assertEqual(list(screen(**change)[0]), ["adaptive", "adaptive@decode"])
        for change in (dict(prefill_window=512), dict(mtp_max=0), dict(stages=stages[::-1])):
            self.assertEqual(list(screen(**change)[0]), ["adaptive"])
        # A single panel keeps direct lookup and needs no second planner query.
        selected, skipped = phase.residency_candidates(base, {"adaptive": dict(adaptive, adaptive_layers=1)}.__getitem__)
        self.assertFalse(selected)
        self.assertIn("adaptive", skipped)

    def test_mapped_reference_keeps_upload_pressure_and_protects_short_jobs(self):
        runs = {"mapped": arm("mapped", 500, 10, 10, steps=159, warmup=(12, 15)),
                "adaptive": arm("adaptive", 400, 9, 20, steps=159, warmup=(10, 30)),
                "adaptive@decode": arm("adaptive@decode", 450, 9, 10, steps=159, warmup=(11, 15))}
        for name, run in runs.items():
            policy, _, goal = name.partition("@")
            run["plan"].update(codec_policy=policy, goal=goal or "balanced", mapped_expert_bytes=1,
                               prefill_window=1024, adaptive_layers=2 if policy == "adaptive" else 0)
            for row in run["rows"]:
                row["metrics"]["expert_panel_bytes"] = 100 if policy == "adaptive" else 0
        job = dict(reference_policy="mapped", requests=[(1024, 20), (1024, 900)])
        first = phase.advice(runs, self.limits, **job)
        self.assertEqual(first["selected"], "adaptive@decode")
        self.assertEqual(first["vs_baseline"]["adaptive"]["guarded_tail_source"], "whole_step_upload_stress")
        for row in runs["adaptive@decode"]["rows"]:
            row["wall_ms"] += 100
        second = phase.advice(runs, self.limits, **job)
        self.assertEqual(second["selected"], "mapped")
        self.assertIn("shorter requests", second["veto"]["adaptive@decode"])

    def test_request_losses_keep_different_winners_and_charge_load_once(self):
        durations = dict(mapped=[10, 15], adaptive=[15, 10])
        warm = phase.request_losses(durations, "mapped", {})
        self.assertEqual(warm["fastest"], ["mapped", "adaptive"])
        self.assertEqual(warm["regret_ms"], 5)
        cold = phase.request_losses(durations, "adaptive", dict(mapped=10, adaptive=3), [0])
        self.assertEqual(cold["by_policy"]["mapped"]["request_regret_ms"], [2, 5])
        self.assertEqual(cold["by_policy"]["mapped"]["worst_short_saved_ms"], 2)
        self.assertNotIn("avoided_pct", cold["by_policy"]["adaptive"])

    def setUp(self):
        flags = "-- --ram-mib 1 --vram-mib 1 --pinned-mib 1".split()
        self.limits = phase.budget(flags, 1, 4096)
        self.trials = dict(baseline=arm("baseline", 500, 10, 10), elastic=arm("elastic", 400, 12, 20, 200))

    def test_decode_tradeoff_and_launch_cost(self):
        short = phase.advice(self.trials, self.limits, task="extract")
        self.assertEqual(short["selected"], "elastic")
        self.assertEqual(short["vs_baseline"]["elastic"]["crossover_output"], 38.5)
        self.assertEqual(short["vs_baseline"]["elastic"]["saved_ms"], 220)
        for case in [dict(task="review", expected_output=200), dict(horizon=1), dict(launches=1)]:
            self.assertEqual(phase.advice(self.trials, self.limits, **case)["selected"], "baseline")
        with self.assertRaisesRegex(ValueError, "truncated"):
            phase.advice(self.trials, self.limits, task="generate")

    def test_unseen_decode_credit_requires_stable_traffic(self):
        self.trials["baseline"] = arm("baseline", 500, 10, 10, steps=95)
        self.trials["elastic"] = arm("elastic", 635, 9, 15, steps=95)
        self.trials["phase"] = arm("phase", 635, 9, 10, steps=95)
        choice = phase.advice(self.trials, self.limits, expected_output=300)
        self.assertEqual(choice["selected"], "phase")
        self.assertIn("elastic", choice["veto"])
        self.assertEqual(phase.score(self.trials, choice)["status"], "truncated")
        # A slower unseen answer must be charged to the locked choice.
        for arm_result in self.trials.values():
            for row in arm_result["rows"]:
                row["reason"] = row["metrics"]["reason"] = "stop"
        result = phase.score(self.trials, choice)
        self.assertEqual(result["regret_ms"], 40)
        self.assertEqual(result["saved_ms"], -40)

    def test_split_warmup_and_steady_decode(self):
        trials = dict(baseline=arm("baseline", 500, 10, 10, steps=95, warmup=(10, 30)),
                      elastic=arm("elastic", 480, 12, 15, steps=95, warmup=(5, 20)))
        short = phase.advice(trials, self.limits, expected_output=24)
        self.assertEqual(short["forecast_ms"]["elastic"], 100+4*(480+23*5))
        self.assertEqual(short["selected"], "elastic")
        long = phase.advice(trials, self.limits, expected_output=727)
        self.assertEqual(long["forecast_ms"]["elastic"], 100+4*(480+32*5+694*12))
        self.assertEqual(long["selected"], "baseline")
        stats = long["vs_baseline"]["elastic"]
        self.assertEqual(stats["crossover_output"], 123)
        self.assertEqual(stats["extra_expert_bytes_per_step"], 5)

    def test_short_probe_cannot_predict_steady_decode(self):
        self.assertEqual(phase.probe_tokens(None, "review", 727, None), 96)
        self.assertEqual(phase.probe_tokens(24, "review", 727, None), 24)
        choice = phase.advice(self.trials, self.limits, expected_output=727)
        self.assertEqual(choice["selected"], "baseline")
        self.assertIsNone(choice["forecast_ms"]["elastic"])
        self.assertEqual(choice["suggested_probe_tokens"], 96)

    def test_sequence_prices_only_uncached_prefill_and_one_cold_request(self):
        trials = dict(baseline=arm("baseline", 1020, 10, 10, steps=95),
                      elastic=arm("elastic", 520, 12, 10, steps=95))
        trials["elastic"]["rows"][0]["wall_ms"] += 200
        for run in trials.values():
            for row in run["rows"]:
                row["metrics"]["prompt_ms"] = row["wall_ms"] - row["metrics"]["decode_ms"] - 20
        job = [(512, 51), (2048, 51)]
        choice = phase.advice(trials, self.limits, requests=job)
        self.assertEqual(choice["horizon"], 2)
        self.assertEqual(choice["vs_baseline"]["elastic"]["forecast_request_ms"], [970, 1620])
        self.assertEqual(choice["forecast_ms"], dict(baseline=3640, elastic=2690))
        self.assertEqual(phase.advice(trials, self.limits, requests=job[::-1])["forecast_ms"]["elastic"], 2990)
        self.assertEqual(phase.advice(trials, self.limits, requests=[(32, 51)])["selected"], "baseline")
        with self.assertRaisesRegex(ValueError, "context budget"):
            phase.advice(trials, self.limits, requests=[(512, 51), (4096, 1)])

    def test_challengers_and_pinned_peak(self):
        trials = dict(baseline=arm("baseline", 1000, 10, 2000, steps=95),
                      phase=arm("phase", 390, 8, 999, steps=95),
                      mapped=arm("mapped", 400, 8, 500, steps=95),
                      adaptive=arm("adaptive", 300, 7.9, 1000, steps=95))
        trials["phase"]["plan"]["peak_pinned_bytes"] = 128
        for name, peak in (("mapped", 128), ("adaptive", 64)):
            trials[name]["plan"].update(mapped_expert_bytes=32, pinned_bytes=48, peak_pinned_bytes=peak)
        trials["adaptive"]["plan"]["adaptive_layers"] = 2
        self.assertEqual(phase.advice(trials, self.limits)["selected"], "adaptive")
        long = phase.advice(trials, self.limits, expected_output=1000)
        self.assertEqual(long["selected"], "mapped")
        self.assertEqual([r["selected"] for r in long["pinned_frontier"]], ["baseline", "adaptive", "mapped"])
        # The first runner-up barely differs in traffic. The next arm matters.
        check = long["vs_baseline"]["adaptive"]["vs_lower_traffic"]
        self.assertEqual(check["policy"], "mapped")
        self.assertLess(check["guarded_saved_ms"], 0)
        # An isolated cold excess is not a sustained increase.
        trials["adaptive"]["rows"][1]["metrics"]["expert_h2d_bytes"] = 100 + 95*400
        self.assertEqual(phase.advice(trials, self.limits, expected_output=1000)["selected"], "adaptive")

    def test_cold_score_charges_load_and_the_whole_sequence(self):
        choice = phase.advice(self.trials, self.limits)
        self.trials["elastic"]["rows"][1]["wall_ms"] += 200
        score = phase.score(self.trials, choice, cold=True)
        self.assertEqual(score["with_load_ms"], dict(baseline=1300, elastic=1440))
        self.assertEqual(score["saved_ms"], -140)
        self.assertEqual(score["regret_ms"], 140)
        self.assertEqual(score["worst_request_saved_ms"], -120)
        for run in self.trials.values():
            run["rows"][0]["reason"] = run["rows"][0]["metrics"]["reason"] = "stop"
        score = phase.score(self.trials, dict(choice, expected_output=50), cold=True)
        self.assertEqual((score["status"], score["request"]), ("truncated", 1))

    def test_replay_uses_saved_workload_and_checks_all_held_requests(self):
        parser = argparse.ArgumentParser()
        phase.workload_options(parser)
        args = parser.parse_args([])
        unseen = dict(baseline=arm("baseline", 400, 9, 10), elastic=arm("elastic", 350, 12, 20))
        for run in (self.trials["baseline"], unseen["baseline"]):
            for row in run["rows"]:
                row["metrics"]["prompt_ms"] = row["wall_ms"] - row["metrics"]["decode_ms"] - 20
        for run in unseen.values():
            for row in run["rows"]:
                row["prompt_sha256"] = "unseen"
                row["id"] = row["metrics"]["id"] = "new" + row["id"]
                row["reason"] = row["metrics"]["reason"] = "stop"
        data = dict(gpu=1, context=4096, common="-- --ram-mib 1 --vram-mib 1 --pinned-mib 1".split(),
                    trials=self.trials, holdout=unseen, advice=dict(task="review", expected_output=727, selected="elastic"))
        result = phase.replay(data, args)
        self.assertEqual(result["advice"]["expected_output"], 727)
        self.assertEqual(result["warm_score"]["regret_ms"], 20)
        self.assertEqual(result["recorded_score"]["regret_ms"], 0)
        self.assertEqual(result["warm_score"]["error_at_actual_lengths"]["baseline"][0],
                         dict(prefill_ms=-100, decode_ms=-10, wall_ms=-110))
        data.update(binary="build", driver="driver", weights="model", layout_revision=1)
        with self.assertRaisesRegex(ValueError, "different build"):
            phase.replay(data, args, dict(data, trials=unseen, binary="other"))
        data["workload"] = phase.workload(parser.parse_args(["--requests", "1024:11", "1024:11"]))
        self.assertEqual(phase.replay(data, args)["advice"]["selected"], "elastic")
        unseen["elastic"]["rows"][1]["metrics"]["cached_tokens"] = 1
        with self.assertRaisesRegex(ValueError, "ledger"):
            phase.replay(data, args)
        unseen["elastic"]["rows"][1]["id"] = "1"
        with self.assertRaisesRegex(ValueError, "independent"):
            phase.replay(data, args)

    def test_mapped_requires_a_real_device_directory(self):
        plan = arm("mapped", 2, 1, 7)["plan"]
        self.assertFalse(phase.layout_applied("mapped", plan))
        self.assertTrue(phase.layout_applied("mapped", dict(plan, mapped_expert_bytes=64)))

    def test_strict_caps_and_output(self):
        run = self.trials["elastic"]
        for key, value in (("matmul", "fast"), ("flash_fused_fp32", True), ("peak_pinned_bytes", 2 << 20),
                           ("elastic_slots", 0)):
            changed = dict(run, plan={**run["plan"], key: value})
            choice = phase.advice(dict(self.trials, elastic=changed), self.limits)
            self.assertNotIn("elastic", choice["forecast_ms"])
        run["rows"][0]["output_sha256"] = "changed"
        self.assertIn("elastic", phase.advice(self.trials, self.limits)["veto"])
