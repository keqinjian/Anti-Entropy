import json
import tempfile
import unittest
from pathlib import Path

from tools import bunny_transfer as transfer, bunny_transfer_eval as evaluate


WIDE = "v2:cache=auto,window=4096"


def sample(sm, task, gain=1.10):
    scope = dict(format="bunny-service-v2", workload="http-followup-v2",
                 device=dict(sm=sm, pci="private-pci"), weights="private-path")
    base = dict(model_id="qwen4-35b-a3b", matmul="strict", parallel=1, prefill_window=1024, bunny_recipe={})
    plans = {"v2": base, WIDE: dict(base, bunny_recipe=dict(cache="auto", window=4096))}
    pair = dict(matched=True, regression=gain < .95, score=gain)
    return dict(baseline={"profile": "v2"}, scope=scope, plans=plans, goal="ttft", scenario=task,
                decision=dict(screening={WIDE: pair}), runs=[
                    dict(profile="v2", case=0, turns=[dict(input_tokens=4000, reason="stop")]),
                    dict(profile="v2", case=1, turns=[dict(input_tokens=1, reason="stop")])])


def calibrated(sm, task, gain=1.10):
    r = sample(sm, task, gain)
    r["calibration"] = [dict(device_gbps=900, fp32_tflops=54, copy_gbps=25, mapped_gbps=24)]
    r["runs"][0]["turns"][0].update(prompt_ms=770, decode_ms=230)
    r["runs"][0]["activity"] = dict(proposed=100, accepted=80, expert_h2d_bytes=0)
    return r


class TransferTest(unittest.TestCase):
    def test_same_screening_prompt_is_one_vote_even_after_rescoring(self):
        src = calibrated(89, "A")
        src["runs"][0]["input"] = "private-screening"
        src["decision"]["screening"][WIDE]["ratios"] = dict(ttft=1.10, decode=1., prefill=.96)
        other = dict(src, scenario="B", goal="prefill")
        doc = transfer.summarize([src, other])
        row, = doc["rows"]
        self.assertEqual(sum(row[k] for k in transfer.COUNTS), 1)
        self.assertNotIn("private", json.dumps(doc))
        self.assertGreater(transfer.hints(src, doc)[WIDE]["bias"], 0)
        self.assertLess(transfer.hints(other, doc)[WIDE]["bias"], 0)
        self.assertFalse(transfer.hints(dict(other, goal="decode"), doc))

    def test_opposite_draft_depth_abstains_even_with_equal_acceptance(self):
        src, target = calibrated(70, "A"), calibrated(89, "B")
        for r, count in ((src, 0), (target, 8)):
            r["plans"][WIDE]["bunny_recipe"] = dict(mtp="2")
            r["runs"][0]["turns"][0]["draft_cost"] = [
                dict(depth=1, batches=10-count), dict(depth=2, batches=count)]
            r["goal"] = "decode"
        prior = transfer.summarize([src], version=transfer.SECOND)
        self.assertGreater(transfer.hints(target, prior)[WIDE]["bias"], 0)
        self.assertFalse(transfer.hints(target, transfer.summarize([src])))

    def test_conflicting_devices_shrink_the_hint(self):
        a, b, c = [calibrated(89, name, gain) for name,gain in (("a", 1.1), ("b", 1.1), ("c", .9))]
        old = transfer.hints(a, transfer.summarize([a,b,c], version=transfer.SECOND))
        new = transfer.hints(a, transfer.summarize([a,b,c]))
        self.assertLess(0, new[WIDE]["bias"])
        self.assertLess(new[WIDE]["bias"], old[WIDE]["bias"])

    def test_v4_separates_native_draft_policies_and_recovers_old_batch_depth(self):
        source, target = calibrated(89, "a"), calibrated(70, "b")
        for r, drafted in ((source, 180), (target, 110)):
            r["goal"] = "decode"
            r["plans"]["v2"].update(mtp_max=2, adaptive_mtp=True)
            r["plans"][WIDE]["bunny_recipe"] = dict(mtp="2")
            r["runs"][0]["verification"] = dict(batches=100, drafted=drafted)
        old = transfer.summarize([source], version="bunny-prior-v3")
        self.assertGreater(transfer.hints(target, old)[WIDE]["bias"], 0)
        doc = transfer.summarize([source])
        self.assertEqual(doc["rows"][0]["deep_share"], "high")
        self.assertFalse(transfer.hints(target, doc))
        target["runs"][0]["verification"]["drafted"] = 185
        self.assertGreater(transfer.hints(target, doc)[WIDE]["bias"], 0)
        target["plans"]["v2"].update(mtp_max=1, adaptive_mtp=False)
        self.assertFalse(transfer.hints(target, doc))
        source["runs"][0]["verification"]["lookup_proposed"] = 10
        self.assertEqual(transfer.summarize([source])["rows"][0]["deep_share"], "unknown")

    def test_short_draft_measurement_cannot_export_marginal_timing_as_loss(self):
        source = calibrated(89, "a", .965)
        source["goal"] = "decode"
        source["plans"][WIDE]["bunny_recipe"] = dict(mtp="2")
        pair = source["decision"]["screening"][WIDE]
        pair["ratios"] = dict(decode=.965)
        for count, expected in ((45, "tie"), (400, "loss")):
            source["runs"][0]["verification"] = dict(batches=count)
            row, = transfer.summarize([source])["rows"]
            self.assertEqual((row["decode_effect"], row[expected]), (expected, 1))
        source["runs"][0]["verification"]["batches"] = 45
        pair["regression"] = True
        self.assertEqual(transfer.summarize([source])["rows"][0]["decode_effect"], "loss")

    def test_window_hints_use_allocated_projection_and_followup_shape(self):
        source, target = calibrated(89, "a"), calibrated(89, "b")
        for r in (source, target):
            r["scope"]["limits"] = dict(vram_mib=45056)
            r["plans"]["v2"].update(vram_bytes=30 << 30, projection_cache_bytes=0)
            r["plans"][WIDE]["projection_cache_bytes"] = 6 << 30
            r["runs"][0]["turns"].append(dict(input_tokens=5700, cached_tokens=4100, reason="stop"))
            r["decision"]["screening"][WIDE]["ratios"] = dict(ttft=1.1, prefill=1.1)
        doc = transfer.summarize([source])
        same = transfer.hints(target, doc)[WIDE]["bias"]
        target["scope"]["limits"]["vram_mib"] = 31744
        target["plans"][WIDE]["projection_cache_bytes"] = 220 << 20
        self.assertLess(transfer.hints(target, doc)[WIDE]["bias"], same)
        target["runs"][0]["turns"][1]["input_tokens"] = 4400
        self.assertFalse(transfer.hints(dict(target, goal="prefill"), doc))
        self.assertGreater(transfer.hints(target, doc)[WIDE]["bias"], 0)
        target["plans"][WIDE]["max_expert_h2d_per_step"] = 100
        self.assertFalse(transfer.hints(target, doc))

    def test_mapped_action_uses_cold_helper_link_and_tightest_budget(self):
        source, target = calibrated(89, "a"), calibrated(89, "b")
        for r, mapped in ((source, 20), (target, 3)):
            r["scope"].update(helper=dict(sm=70), limits=dict(vram_mib=40960, helper_vram_mib=16384))
            r["calibration"].append(dict(device_gbps=800, fp32_tflops=12, copy_gbps=10, mapped_gbps=mapped))
            r["plans"]["v2"].update(max_expert_h2d_per_step=100, stages=[
                dict(gpu=1, bytes=16200 << 20, cold_bytes=500), dict(gpu=0, bytes=20 << 30)])
            r["plans"][WIDE].update(mapped_expert_bytes=500, bunny_recipe=dict(codec="mapped"))
        doc = transfer.summarize([source])
        row, = doc["rows"]
        self.assertEqual((row["headroom"], row["map_ratio"], row["pressure_after"]), ("low", "high", "mapped"))
        self.assertFalse(transfer.hints(target, doc))
        target["calibration"][1]["mapped_gbps"] = 19
        self.assertGreater(transfer.hints(target, doc)[WIDE]["bias"], 0)

    def test_pci_scope_and_reused_screening_material(self):
        def contest(task, prompt):
            r = calibrated(89, task)
            anchor = r["runs"][0]
            stats = dict(total_ms=1000, ttft_ms=770, sampled_tokens=30, finish="stop",
                         decode_tps=120, prefill_tps=2000, fresh_prefill_tps=2050, follow_ms=100)
            anchor.update(input=prompt, output="same", seconds=2, stats=stats)
            r["runs"].append(dict(anchor, stats=dict(stats, ttft_ms=700), profile=WIDE))
            return evaluate._selection(r, [])
        src, target = contest("A", "aa"), contest("B", "bb")
        self.assertEqual(evaluate.evaluate(target, [src])["training_trials"], 0)
        separate = evaluate.evaluate(target, [src, contest("C", "bb")], separate_hosts=True)
        self.assertEqual(separate["training_trials"], 1)
        self.assertEqual(separate["transfer"]["correct_direction"], 1)
        self.assertEqual(separate["transfer"]["replay_screen_s"], 2)

    def test_only_export_distinct_local_screening_votes(self):
        src = sample(89, "private-task")
        src["decision"]["validation"] = [dict(score=.1)]
        doc = transfer.summarize([src, src, dict(src, aborted="time"), sample(89, "other", .91)])
        self.assertNotIn("private", json.dumps(doc))
        row, = doc["rows"]
        self.assertEqual((row["win"], row["tie"], row["loss"]), (1, 0, 1))
        self.assertEqual(transfer.hints(src, doc)[WIDE]["bias"], 0)

    def test_repeats_fold_before_measured_bands_and_ignore_validation(self):
        src = calibrated(89, "A")
        doc = transfer.summarize([src])
        src["runs"].insert(0, dict(case=2, profile="v2", turns=[dict(reason="length")]))
        self.assertEqual(transfer.summarize([src, sample(89, "A")]), doc)
        row, = transfer.summarize([src, calibrated(89, "A", .9)])["rows"]
        self.assertEqual((row["tie"], row["win"], row["loss"]), (1, 0, 0))
        self.assertEqual((row["flops_per_byte"], row["prefill_share"]), ("high", "high"))
        self.assertFalse(any(isinstance(v, (int, float)) for k, v in row.items() if k not in transfer.COUNTS))

    def test_similar_balance_across_architectures_can_outweigh_same_arch(self):
        doc = transfer.summarize([calibrated(89, "source")])
        near, far = calibrated(70, "target"), calibrated(89, "target")
        near["calibration"][0].update(device_gbps=450, fp32_tflops=27)
        far["calibration"][0].update(fp32_tflops=13)
        bias = transfer.hints(near, doc)[WIDE]["bias"]
        self.assertGreater(bias, transfer.hints(far, doc)[WIDE]["bias"])
        near["runs"][0]["turns"][0].update(prompt_ms=150, decode_ms=850)
        self.assertLess(transfer.hints(near, doc)[WIDE]["bias"], bias)
        for change in (dict(helper={"sm": 89}), dict(flash_draft="private")):
            self.assertFalse(transfer.hints(dict(near, scope=near["scope"] | change), doc))
        self.assertFalse(transfer.hints(dict(near, policy=dict(tasks_per_load=8)), doc))

    def test_mapped_read_and_draft_signals_are_action_specific(self):
        source, target = calibrated(89, "A"), calibrated(89, "B")
        for report in (source, target):
            for name, recipe in (("mapped", dict(codec="mapped")), ("draft", dict(mtp="cost"))):
                report["plans"][name] = dict(report["plans"]["v2"], bunny_recipe=recipe)
                report["decision"]["screening"][name] = report["decision"]["screening"][WIDE]
        doc = transfer.summarize([source])
        target["calibration"][0]["mapped_gbps"] = 5
        target["runs"][0]["activity"]["accepted"] = 10
        hints = transfer.hints(target, doc)
        self.assertEqual(hints[WIDE]["match"], "exact")
        for name in ("mapped", "draft"):
            self.assertLess(hints[name]["bias"], hints[WIDE]["bias"])

    def test_read_v1_document_with_original_architecture_discount(self):
        row = dict(family="qwen4", math="strict", goal="ttft", workload="http-followup-v2",
                   pressure="resident", lanes="one", gpu="sm89", helper="none", panels="many",
                   action=dict(cache="auto", window="wider"), win=1, tie=0, loss=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"old.json"
            path.write_text(json.dumps(dict(format="bunny-prior-v1", rows=[row])))
            hint = transfer.hints(calibrated(70, "B"), transfer.load(path))[WIDE]
            self.assertEqual(hint, dict(bias=.1, support=1, match="cross_arch"))

    def test_foreign_evidence_attenuated_and_never_adds_candidates(self):
        source, target = sample(89, "A"), sample(70, "B")
        doc = transfer.summarize([source])
        local = transfer.hints(source, doc)[WIDE]
        remote = transfer.hints(target, doc)[WIDE]
        self.assertEqual(remote["match"], "cross_arch")
        self.assertLess(0, remote["bias"])
        self.assertLess(remote["bias"], local["bias"])
        target["runs"] = target["runs"][:1]
        self.assertEqual(transfer.hints(target, doc)[WIDE], remote)
        for changes in (dict(matmul="guarded"), dict(max_expert_h2d_per_step=1000), dict(parallel=4)):
            plans = target["plans"] | {"v2": dict(target["plans"]["v2"], **changes)}
            self.assertFalse(transfer.hints(dict(target, plans=plans), doc))
        self.assertFalse(transfer.hints(dict(target, goal="complete"), doc))
        del target["plans"][WIDE]
        self.assertFalse(transfer.hints(target, doc))

    def test_import_carries_no_extra_fields_or_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"prior.json"
            doc = transfer.summarize([sample(70, "A", .91)])
            path.write_text(json.dumps(doc))
            self.assertLess(transfer.hints(sample(89, "B"), transfer.load(path))[WIDE]["bias"], 0)
            for edit in (dict(device_id="pci"), dict(win=True), dict(action={"run": "x"})):
                path.write_text(json.dumps(dict(doc, rows=[doc["rows"][0] | edit])))
                with self.assertRaises(ValueError):
                    transfer.load(path)
