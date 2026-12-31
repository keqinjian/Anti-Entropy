"""Offline selection checks. No model files or hardware needed."""
import unittest
from unittest.mock import patch

from tools import bunny
from tools.bunny_model import rank
from tools.bunny_search import replay, select


def sample(name="base", ms=1000):
    return dict(profile=name, case=0, seconds=10, input="in", output="out",
                stats=dict(total_ms=ms, sampled_tokens=120, finish="stop", ttft_ms=200,
                           decode_tps=120000/ms, prefill_tps=8000))


def trial(base, **changes):
    plans = {k: dict(base, **v) for k, v in changes.items()}
    return dict(baseline=dict(profile="base"), goal="decode", plans=dict(base=base, **plans), runs=[sample()])


class ModelTest(unittest.TestCase):
    def test_flash_screening_prices_actual_tiles_before_buying_a_wider_window(self):
        # 5,874 fresh and 1,065 uncached follow-up rows from the dual-card RT run.
        # Start at 4096 to exercise the old, spurious gain for widening to 8192.
        base = dict(model_id="qwen3.8-flash-next-q8g", prefill_window=4096, flash_prefill_split=29,
                    flash_turn_cache=True, flash_checkpoint_bytes=1 << 30, prefix_cache=True,
                    resident_expert_layers=48, bunny_recipe=dict(codec="phase", mtp="auto"),
                    stages=[dict(gpu=0, end=37), dict(gpu=1, end=48)])
        wide = dict(prefill_window=8192, bunny_recipe=dict(base["bunny_recipe"], window=8192))
        r = trial(base, wide=wide, other=dict(lookup_max=15))
        r.update(search="active", goal="complete", max_runs=8, reuse=False,
                 selection=dict(profiles={"wide": {}, "other": {}}))
        first = dict(new_tokens=5874, cached_tokens=0, prefill_step=2048, prompt_ms=420,
                     prefill_chunks=[[2048, 2], [1536, 1], [242, 1]])
        follow = dict(new_tokens=1065, cached_tokens=5957, prefill_step=4096, prompt_ms=50,
                      prefill_chunks=[[1024, 1], [41, 1]])
        anchor = r["runs"][0]
        anchor.update(plan=base, turns=[first, follow])
        untraced = dict(r, runs=[dict(anchor, turns=[dict(first, prefill_chunks=[]), follow])])
        self.assertEqual(select(untraced, {}, 300), "wide")
        candidate = rank(r)["wide"]
        self.assertEqual(candidate["priority"], 0)
        self.assertFalse(candidate["stop"])
        self.assertEqual(select(r, {}, 300), "other")
        r["runs"].append(sample("other", 990))
        d = dict(screening=dict(other=dict(score=1.01, matched=True, regression=False)))
        untraced["runs"].append(r["runs"][-1])
        self.assertEqual(select(untraced, d, 300), "wide")
        self.assertIsNone(select(r, d, 300))
        self.assertEqual(r["stop_reason"], "diminishing_returns")

        r["runs"].pop()
        r["plans"]["split"] = dict(base, **wide, stages=[dict(gpu=0, end=36), dict(gpu=1, end=48)])
        r["plans"]["cache"] = dict(base, **wide, ple_cache_bytes=1 << 22)
        estimates = rank(r)
        self.assertEqual(estimates["split"]["reason"], "split")
        self.assertGreater(estimates["cache"]["optimistic_gain"], 0)
        # The cold cut stayed at 29. Only the serial continuation moved
        # from 37/11 to 36/12. The first device costs 1 ms/layer, the second 2.
        follow.update(prefill_stage_ms=[37, 22], prompt_ms=60)
        estimate = rank(r)["split"]
        self.assertEqual(estimate["flash_tiles"]["follow_saved_ms"], -1)
        self.assertAlmostEqual(estimate["predicted_ms"], 1001)
        self.assertEqual(rank(dict(r, goal="ttft"))["split"]["estimated_gain"], 0)
        self.assertLess(rank(dict(r, goal="prefill"))["split"]["estimated_gain"], 0)
        for change in (dict(flash_turn_cache=False), dict(resident_expert_layers=40),
                       dict(stages=list(reversed(base["stages"]))), dict(bunny_recipe=dict(mtp="off"))):
            r["plans"]["wide"] = base | wide | change
            self.assertGreater(rank(r)["wide"]["estimated_gain"], 0)
        r["plans"]["wide"] = base | wide
        for a, b in ((dict(first, prefill_step=4096), follow),
                     (first, dict(follow, new_tokens=4096, prefill_chunks=[[4096, 1]]))):
            anchor["turns"] = [a, b]
            self.assertGreater(rank(r)["wide"]["estimated_gain"], 0)

    def test_repeat_window_requires_the_same_local_screen(self):
        def window(width):
            return dict(prefill_window=width, bunny_recipe=dict(window=width))

        r = trial(window(8192), medium=window(4096), small=window(2048))
        r.update(search="active", scope={}, scenario="dialogue", goal="complete", max_runs=7, reuse=True)
        turn = dict(reason="stop", new_tokens=256, prefill_chunks=[[256, 1]], output_tokens=60,
                    prefill_expert_rows=dict(fp32=256), prefill_dense_rows=dict(fp32=256),
                    verified_rows=75, verified_batches=30, accepted=29, expert_h2d_bytes=0)

        def run(name, ms):
            row = sample(name, ms)
            row["stats"].update(fresh_prefill_tps=3100, follow_ms=310)
            return dict(row, plan=r["plans"][name], startup_s=7, seconds=13,
                        turns=[dict(turn, cached_tokens=0, input_tokens=256),
                               dict(turn, cached_tokens=315, input_tokens=571)])

        base = run("base", 1000)
        medium = run("medium", 1003)
        old = dict(r, runs=[base, medium, dict(case=1, profile="medium")])
        r["runs"] = [base]
        with patch.object(bunny, "evidence", return_value=old):
            bunny.history(r, None, "old")
        bunny.policy.schedule(r, 256, explicit=False, available=300)
        self.assertEqual(select(r, {}, 300), "small")
        self.assertEqual(rank(r)["medium"]["stop_reason"], "repeated_window")
        self.assertEqual(r["selection"]["profiles"]["medium"]["previous_trial"], "old")
        self.assertFalse(rank(dict(r, search="fixed"))["medium"]["stop"])
        for ms in (970, 1030):
            self.assertTrue(rank(dict(r, runs=[run("base", ms)]))["medium"]["stop"])
        # Changed timing, workload or incomplete telemetry reopens the trial.
        first, follow = base["turns"]
        for changed in (run("base", 1050), dict(base, output="other"),
                        dict(base, turns=[dict(first, prefill_chunks=[[128, 2]]), follow]),
                        dict(base, turns=[first, dict(follow, verified_rows=80)]),
                        dict(base, turns=[first, dict(follow, prefill_dense_rows={})])):
            self.assertFalse(rank(dict(r, runs=[changed]))["medium"]["stop"])

        # Studio can alternate two windows. Read the most recent direct
        # measurement of each one, with no propagation of previous skips.
        newer = dict(r, runs=[base, run("small", 1020)])
        fresh = {k: v for k, v in r.items() if k not in ("history", "window_history")}
        with patch.object(bunny, "evidence", side_effect=[newer, old]):
            bunny.recent_history(fresh, None, ["new", "old"])
        self.assertIsNone(select(fresh, {}, 300))
        self.assertEqual(fresh["stop_reason"], "repeated_window")
        self.assertEqual(bunny.review(fresh)["status"], "inconclusive")
        # Gains, outliers and output changes supersede an older tie.
        for candidate in (dict(medium, startup_s=6), run("medium", 980), dict(medium, output="changed"),
                          dict(medium, startup_s=9), run("medium", 1040)):
            fresh = {k: v for k, v in r.items() if k not in ("history", "window_history")}
            with patch.object(bunny, "evidence", side_effect=[dict(newer, runs=[base, candidate]), old]):
                bunny.recent_history(fresh, None, ["new", "old"])
            self.assertFalse(rank(fresh)["medium"]["stop"])

    def test_reprice_matched_screening_and_displaced_load(self):
        # M5ap 4070S first task, with a synthetic second choice and no holdout evidence.
        r = trial(dict(prefill_window=1024), mapped=dict(mapped_expert_bytes=1), other=dict(lookup_max=15),
                  slower=dict(prefill_window=512))
        r.update(scope={}, scenario="review", max_runs=8, reuse=False, search="active", horizon=100)
        base = r["runs"][0] = dict(sample(ms=11233.81), startup_s=8.786, seconds=21.109,
                                   plan=r["plans"]["base"], turns=[dict(input_tokens=1260)], failures={})
        mapped = dict(sample("mapped", 9990.85), startup_s=11.412, seconds=23.797, plan=r["plans"]["mapped"])
        for row in (base, mapped):
            row["stats"].update(fresh_prefill_tps=340, follow_ms=2898)
        slower = dict(mapped, profile="slower", plan=r["plans"]["slower"], startup_s=6,
                      stats=dict(mapped["stats"], decode_tps=1))
        old = dict(r, runs=[base, mapped, slower, dict(case=1, profile="mapped")])
        for span, first, extra in ((2, "other", None), (10, "mapped", "mapped")):
            report = dict(r, load_span=span)
            bunny.economy.begin(report, {})
            with patch.object(bunny, "evidence", return_value=old):
                bunny.history(report, None, "prior")
            order = bunny.policy.schedule(report, 1260, explicit=False, available=300)
            self.assertEqual(order[1], first)
            self.assertEqual(order[-1], "slower")
            self.assertEqual(select(report, {}, 300), first)
            prior = report["selection"]["profiles"]["mapped"]["prior_timing"]
            self.assertAlmostEqual(prior["net_ms"], 100*1242.96 - 100/span*2626)
            # The new leader already saves 400 ms hot but adds 800 ms on every load.
            leader = dict(sample("other", 10833.81), startup_s=9.586)
            report["runs"] = [base, leader]
            decision = dict(challenger="other", screening=dict(other=dict(score=1.04, matched=True, regression=False)))
            self.assertEqual(select(report, decision, 300), extra)
            step = report["experiments"][-1]["estimates"]["mapped"]
            self.assertAlmostEqual(step["net_ms"], 100*842.96 - 100/span*1826 - 23797)

    def test_placement_prices_the_stream_not_the_card_average(self):
        def chain(owner):
            return [dict(gpu=i, begin=20*i, end=20*(i+1), cold_bytes=10**9 if i == owner else 0)
                    for i in range(2)]
        r = trial(dict(expert_probe="q6", stages=chain(0)), swap=dict(stages=chain(1)))
        r.update(goal="prefill", calibration=[dict(copy_gbps=5), dict(copy_gbps=20)])
        r["runs"][0]["turns"] = [dict(prompt_ms=300, expert_prefill_bytes=10**9)]
        price = rank(r)["swap"]["placement"]
        self.assertAlmostEqual(price["saved_ms"], 150)
        r["calibration"].reverse()
        self.assertAlmostEqual(rank(r)["swap"]["placement"]["saved_ms"], -150)

    def test_expensive_link_cannot_win_by_inflating_its_uncertainty(self):
        cards = [dict(copy_gbps=5, expert_gbps=[20]*4), dict(copy_gbps=20, expert_gbps=[20]*4)]
        fast = dict(gpu=1, begin=0, end=20, cold_bytes=10**9)
        r = trial(dict(expert_probe="q6", stages=[fast]), assist=dict(cpu_gate_slots=4),
                  slow=dict(stages=[dict(fast, gpu=0)]))
        r.update(goal="prefill", calibration=cards)
        r["runs"][0]["turns"] = [dict(prompt_ms=100, expert_prefill_bytes=10**9,
                                      expert_demand_bytes=[10**9,0,0,0,0])]
        choices = rank(r)
        self.assertGreater(choices["assist"]["priority"], choices["slow"]["priority"])

    def test_new_host_tier_cannot_reuse_future_or_dense_rows(self):
        cold = dict(gpu=0, begin=0, end=48, cold_bytes=10**9)
        r = trial(dict(expert_probe="iq3", stages=[cold]),
                  assist=dict(stages=[dict(cold, host_cache_bytes=10**9)], cpu_gate_slots=4))
        r.update(goal="prefill", calibration=[dict(copy_gbps=5, expert_gbps=[5]*4)])
        turn = dict(prompt_ms=250, expert_prefill_bytes=10**9, expert_demand_bytes=[10**9,0,0,0,0])
        rows = r["runs"][0]["turns"] = [turn]
        self.assertEqual(rank(r)["assist"]["placement"]["cpu_ceiling_bytes"], 0)
        rows.append(turn)
        self.assertEqual(rank(r)["assist"]["placement"]["cpu_ceiling_bytes"], 500_000_000)
        rows[1] = dict(turn, expert_demand_bytes=[0,0,0,0,10**9])
        self.assertEqual(rank(r)["assist"]["placement"]["cpu_ceiling_bytes"], 0)

    def test_decode_prices_the_active_link_and_ignores_the_step_ceiling(self):
        def stages(owner):
            return [dict(gpu=i, begin=20*i, end=20*(i+1), cold_bytes=10**9 if i == owner else 0)
                    for i in range(2)]
        r = trial(dict(expert_probe="q6", stages=stages(0), max_expert_h2d_per_step=10**8),
                  moved=dict(stages=stages(1), mapped_expert_bytes=10**9, max_expert_h2d_per_step=2*10**8))
        r["calibration"] = [dict(sm=70, copy_gbps=5, mapped_gbps=5), dict(sm=89, copy_gbps=20, mapped_gbps=25)]
        r["runs"][0]["turns"] = [dict(decode_ms=400, expert_h2d_bytes=2*10**9, expert_prefill_bytes=10**9)]
        moved = rank(r)["moved"]
        self.assertEqual(moved["decode_transfer"]["observed_bytes"], 10**9)
        self.assertAlmostEqual(moved["decode_transfer"]["saved_ms"], 160)
        self.assertGreater(moved["estimated_gain"], 0)
        r["calibration"].reverse()
        self.assertLess(rank(r)["moved"]["estimated_gain"], 0)

    def test_context_growth_reclaims_loaned_experts(self):
        stage = dict(gpu=0, begin=0, end=40, cold_bytes=10**9, slots=100)
        r = trial(dict(expert_probe="q6", context_per_lane=10000, expert_full_bytes=2*10**9,
                       expert_cache_bytes=10**9, stages=[stage]),
                  loan=dict(stages=[dict(stage, kv_loan_slots=50)]))
        r["calibration"] = [dict(copy_gbps=5)]
        turn = dict(decode_ms=400, expert_h2d_bytes=10**9, expert_prefill_bytes=0)
        for used, saved in ((1000, 90), (9000, 10)):
            r["runs"][0]["turns"] = [dict(turn, input_tokens=used)]
            self.assertAlmostEqual(rank(r)["loan"]["decode_transfer"]["saved_ms"], saved)

    def test_fixed_two_probes_adaptation_without_promising_a_gain(self):
        base = dict(codec_policy="mapped", cpu_gate_workers=7, lookup_max=0, mtp_max=2, adaptive_mtp=False)
        r = trial(base, auto=dict(adaptive_mtp=True), gpu=dict(cpu_gate_workers=0))
        r["runs"][0]["verification"] = dict(batches=293, proposed=586, accepted=353, rejected=233, rows=879)
        ordinary = rank(r)
        r["search"] = "active"
        active = rank(r)
        self.assertGreater(active["auto"]["priority"], active["gpu"]["priority"])
        for k in ("estimated_gain", "optimistic_gain", "stop"):
            self.assertEqual(active["auto"][k], ordinary["auto"][k])
        r["runs"][0]["verification"].update(accepted=586, rejected=0)
        self.assertEqual(rank(r), rank(dict(r, search="fixed")))

    def test_pruned_drafts_are_charged_when_testing_fixed_depth(self):
        r = trial(dict(mtp_max=2, adaptive_mtp=True), fixed=dict(adaptive_mtp=False),
                  gate=dict(mtp_cost=True))
        widths = [dict(depth=1, batches=20, verified=20, accepted=5, elapsed_ms=100),
                  dict(depth=2, batches=80, verified=152, accepted=110, elapsed_ms=560)]
        bands = [dict(depth=1, accepted=75), dict(depth=2, accepted=40)]
        r["runs"][0].update(turns=[dict(decode_ms=750, draft_cost=widths, draft_confidence=bands)],
                             verification=dict(batches=100, proposed=172, accepted=115, confidence=bands))
        choices = rank(r)
        self.assertEqual(choices["fixed"]["verification"]["verified_rows"], 172)
        self.assertLess(choices["fixed"]["estimated_gain"], 0)
        bands[1]["accepted"] = 80
        self.assertLess(rank(r)["gate"]["optimistic_gain"], choices["gate"]["optimistic_gain"])

    def test_first_read_merges_only_measured_repeat_traffic(self):
        def stream(width, cold):
            return dict(prefill_window=width, cpu_gate_slots=4, sgemm=True, codec_policy="phase",
                        stages=[dict(gpu=0, begin=0, end=48, cold_bytes=cold, host_cache_bytes=80)])
        r = trial(stream(2048, 100), small=stream(4096, 105), medium=stream(6144, 108), large=stream(8192, 111))
        r.update(goal="prefill", search="active", max_runs=6, reuse=False,
                 selection=dict(profiles={k: {} for k in r["plans"]}))
        first = dict(input_tokens=7400, cached_tokens=2100, expert_prefill_bytes=80, expert_demand_bytes=[180])
        r["runs"][0]["turns"] = [first, dict(input_tokens=7800, cached_tokens=7600)]
        r["runs"].append(dict(sample("large"), case=1, turns=[dict(first, cached_tokens=0)]))
        self.assertEqual(select(r, {}, 300), "medium")
        self.assertEqual(rank(r)["medium"]["repeat_bytes"], 32)
        self.assertNotIn("repeat_bytes", rank(dict(r, search="fixed"))["medium"])
        self.assertNotIn("repeat_bytes", rank(dict(r, goal="decode"))["medium"])
        self.assertNotIn("repeat_bytes", rank(dict(r, history=dict(screening=dict(small=1.2))))["medium"])
        for changes in (dict(expert_prefill_bytes=0), dict(expert_demand_bytes=[107]), dict(input_tokens=3000)):
            r["runs"][0]["turns"][0] = first | changes
            self.assertFalse(any("repeat_bytes" in v for v in rank(r).values()))

    def test_protect_holdouts_and_displaced_warm_process(self):
        r = trial(dict(mtp_max=1), kept=dict(mtp_max=2), other=dict(lookup_max=15))
        r.update(max_runs=8, reuse=True, selection=dict(profiles={"kept": {}, "other": {}}))
        r["runs"][0]["startup_s"] = 8
        r["runs"].append(dict(sample("kept", 990), startup_s=8))
        d = dict(challenger="kept", screening={"kept": dict(score=1.01, matched=True, regression=False)})
        self.assertIsNone(select(r, d, 38))
        self.assertEqual(r["stop_reason"], "reserve_holdouts")
        r["horizon"] = 1
        self.assertIsNone(select(r, d, 120))
        step = r["experiments"][-1]["estimates"]["other"]
        self.assertEqual(step["additional_cost_ms"], step["cost_ms"] + 8000)
        self.assertEqual(r["stop_reason"], "payback")

    def test_replay_can_report_a_missed_winner(self):
        r = trial(dict(mtp_max=1), first=dict(mtp_max=2), second=dict(mtp_max=2))
        r["runs"] += [sample("first", 1200), sample("second", 800)]
        r["decision"] = dict(screening={p: dict(score=v, matched=True, regression=v<1)
                                        for p,v in (("first", .83), ("second", 1.25))})
        result = replay(r)
        self.assertEqual(result["screened"], ["first"])
        self.assertEqual(result["score_gap"], .25)
        r["runs"].append(dict(sample("second", 9999), case=1))
        self.assertEqual(replay(r), result)

    def test_preview_and_holdout_isolation(self):
        r = trial(dict(mtp_max=1), deeper=dict(mtp_max=2), plain=dict(mtp_max=0))
        preview = rank(dict(r, runs=[]))
        self.assertEqual(list(preview), ["deeper", "plain"])
        self.assertTrue(all(m["cost_ms"] is None and not m["stop"] for m in preview.values()))
        first = rank(r)
        r["runs"].extend([dict(sample("deeper", 1), case=1), dict(case=2)])
        self.assertEqual(first, rank(r))
        self.assertFalse(any(m["stop"] for m in first.values()))

    def test_cached_followup_and_cold_start(self):
        r = trial(dict(prefill_window=512), wide=dict(prefill_window=4096))
        r["runs"][0].update(startup_s=8, turns=[dict(input_tokens=8192, prompt_ms=800, decode_ms=80),
                                                 dict(input_tokens=8450, cached_tokens=8300, prompt_ms=40, decode_ms=80)])
        cold = rank(dict(r, goal="ttft"))["wide"]
        follow = rank(dict(r, goal="prefill"))["wide"]
        once = rank(dict(r, goal="ttft", policy=dict(tasks_per_load=1)))["wide"]
        self.assertEqual(follow["estimated_gain"], 0)
        self.assertGreater(cold["estimated_gain"], once["estimated_gain"])
        self.assertEqual(follow["predicted_ms"], cold["predicted_ms"])
        self.assertAlmostEqual(cold["cost_ms"] - cold["predicted_ms"], 9000)

    def test_bandwidth_and_compute_change_placement_value(self):
        def stages(cut):
            return [dict(begin=0, end=cut, gpu=0), dict(begin=cut, end=40, gpu=1)]
        r = trial(dict(stages=stages(20)), first=dict(stages=stages(32)), mapped=dict(mapped_expert_bytes=1))
        r["runs"][0]["activity"] = dict(expert_h2d_bytes=5_000_000_000, expert_prefill_bytes=1_000_000_000)
        def card(speed, link):
            return dict(device_gbps=speed, fp32_tflops=speed/10, copy_gbps=10, mapped_gbps=link)
        r["calibration"] = [card(900, 15), card(300, 15)]
        fast = rank(r)
        r["calibration"] = [card(300, 5), card(900, 5)]
        slow = rank(r)
        for name in ("first", "mapped"):
            self.assertGreater(fast[name]["estimated_gain"], 0)
            self.assertLess(slow[name]["estimated_gain"], 0)

    def test_information_per_second_and_foreign_prior(self):
        r = trial(dict(mtp_max=1), left=dict(mtp_max=2), right=dict(mtp_max=2))
        original = rank(r)
        with_hints = rank(r, hints={"right": dict(bias=1., support=10)})
        self.assertGreater(with_hints["right"]["priority"], with_hints["left"]["priority"])
        for field in ("estimated_gain", "predicted_ms", "stop", "confidence"):
            self.assertEqual(original["right"][field], with_hints["right"][field])
        r["history"] = dict(seconds=dict(left=6, right=12), screening=dict(left=1.08, right=1.08))
        scored = rank(r)
        self.assertGreater(scored["left"]["priority"], scored["right"]["priority"])

    def test_only_matched_screen_can_stop_neighbors(self):
        r = trial(dict(mtp_max=1), two=dict(mtp_max=2), three=dict(mtp_max=3), online=dict(mtp_cost=True))
        first = rank(r)
        self.assertGreater(first["online"]["optimistic_gain"], 0)
        other = sample("two", 1300)
        r["runs"].append(dict(other, output="different"))
        self.assertEqual(first["three"], rank(r)["three"])
        r["runs"][-1] = other
        updated = rank(r)
        self.assertTrue(updated["three"]["stop"])
        self.assertGreater(updated["three"]["confidence"], first["three"]["confidence"])
