"""Exercise portable policies, selection-only history and split learning without a GPU."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import bunny, bunny_policy as policy


def plan(name):
    item = dict(bunny_profile=name, prefill_window=1024, stages=[{"end": 40}], mtp_max=2,
                prefill_slice=64, projection_cache_bytes=0, matmul="strict", sgemm=True,
                lookup_max=7, adaptive_mtp=True, batch_decode=False, batch_verify=False,
                max_expert_h2d_per_step=0, resident_expert_layers=40, ssd_backing_bytes=0)
    if name == "compact":
        item.update(prefill_window=512, max_expert_h2d_per_step=1024, resident_expert_layers=36)
    if name.startswith("prefill-helper"):
        calibrated = name != "prefill-helper"
        item.update(prefill_window=2048 if calibrated else 4096,
                    prefill_helper=dict(layers=int(name.split("-")[-1]) if calibrated else 16,
                                        minimum_tokens=8192 if calibrated else 16384))
    if name.startswith("prefill-aligned"):
        layers = int(name.split("-")[-1]) if "-split-" in name else 16
        item.update(prefill_helper=dict(layers=layers, minimum_tokens=4096))
    return item


def measure(name, source):
    gain = 1 if name == "default" else 1.2
    stats = dict(sampled_tokens=300, finish="stop", prefill_tps=3200*gain,
                 fresh_prefill_tps=3500*gain, decode_tps=150*gain, ttft_ms=8400/gain,
                 text_ms=9000/gain, follow_ms=1200/gain, total_ms=12000/gain)
    first = dict(new_tokens=28000, prefix_stage_ms=5276, suffix_stage_ms=4395, handoff_bytes=500000)
    return dict(profile=name, plan=plan(name), seconds=15., startup_s=2. if name == "default" else 5.,
                input=bunny.digest(source), output="same", stats=stats, failures={},
                session=dict(steps=dict(inspect=first)))


def mixed_plan(name):
    item = plan(name)
    if name == "default":
        item["stages"] = [{"end": 10}, {"end": 40}]
    if name == "prefill-helper":
        item.update(prefill_window=2048, prefill_helper=dict(layers=7, minimum_tokens=8192))
    return item


def mixed_measure(name, source):
    native = mixed_plan(name)
    archive = {"default": 4600, "primary": 3800, "prefill-helper": 4400, "prefill-aligned": 3100}[name]
    inspect = 1700 if name == "prefill-aligned" else 1900
    steps = {}
    for key, count, first in zip(bunny.service.workflow.LIMIT, (8334, 1078, 56, 7818, 46, 53),
                                 (inspect, 260, 58, archive, 75, 64)):
        cached = 8300 if key in ("review", "patch") else 0
        step = steps[key] = dict(first_ms=first, cached_tokens=cached, new_tokens=count)
        if not cached and count >= native.get("prefill_helper", {}).get("minimum_tokens", 99999):
            step["handoff_bytes"] = 10000
    steps["archive"].update(review_overlap_ms=2500, scheduler_ms=1700)
    flow = dict(steps=steps, inspect_ms=2000, task_ms=6400, archive_first_ms=archive, slowest_short_ms=75)
    stats = dict(sampled_tokens=790, finish="stop", decode_tps=185, prefill_tps=4200,
                 ttft_ms=260, total_ms=7000, throughput=110)
    return dict(profile=name, plan=native, seconds=11, input=bunny.digest(source), output="same",
                workflow=flow, stats=stats, failures={})


class PolicyTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.file = self.folder / "policy.json"
        self.file.write_text(json.dumps(dict(format=policy.FORMAT, goal="complete",
                                             profiles=["compact", "prefill-helper"],
                                             tasks_per_load=32, resident_experts=True)), encoding="utf-8-sig")
        self.args = ["--session", "--ae", "ae", "--weights", "model", "--state", str(self.folder),
                     "--gpu", "0", "--vram-mib", "44032", "--helper-gpu", "1", "--helper-vram-mib", "8192",
                     "--ram-mib", "24576", "--cores", "4", "--seconds", "180", "--policy", str(self.file)]
        for i in range(3):
            path = self.folder / f"source{i}.txt"
            path.write_text(f"private source {i}", encoding="utf-8")
            self.args.extend(["--case", str(path)])

    def execute(self, *flags, action="trial", sampler=measure, planner=plan):
        args = bunny.arguments([action, *self.args, *flags])
        start = bunny.clock()
        session = SimpleNamespace(a=args, plan=planner, measure=sampler, started=start, end=start+170,
                                  scope=dict(device="GPU-A", driver="A", limits=dict(context=args.context)))
        with patch.object(bunny, "Session", return_value=session), redirect_stderr(io.StringIO()):
            return bunny.execute(args)

    def test_policy_is_data_only(self):
        with redirect_stderr(io.StringIO()):
            for flags in (["--candidate", "wide"], ["--goal", "ttft"], ["--history", "../trial"],
                          ["--learn-split", "--max-runs", "6"]):
                with self.assertRaises(SystemExit):
                    bunny.arguments(["plan", *self.args, *flags])
            with self.assertRaises(SystemExit):
                bunny.arguments(["activate", *self.args, "--trial", "0"*64, "--expect", "0"])
        for field in ('"gpu":1', '"goal":"complete","goal":"ttft"', '"goal":"throughput"',
                      '"profiles":["--matmul fast"]', '"tasks_per_load":true', '"tasks_per_load":1e2',
                      '"resident_experts":1', '"profiles":["primary","primary"]',
                      '"workflow_first_ms":{"inspect":100}'):
            self.file.write_text('{"format":"bunny-policy-v1",' + field + '}', encoding="utf-8")
            with self.assertRaises(ValueError):
                policy.read(self.file, bunny.service.REGISTERED, ("complete", "ttft"))

    def test_workflow_placement_and_first_limits(self):
        self.args[0] = "--workflow"
        prefs = dict(format=policy.FORMAT, goal="ttft", profiles=["prefill-helper", "prefill-aligned", "primary"])

        def run(limits, *flags, action="trial"):
            self.file.write_text(json.dumps(dict(prefs, workflow_first_ms=limits)), encoding="utf-8")
            return self.execute(*flags, action=action, sampler=mixed_measure, planner=mixed_plan)

        with redirect_stderr(io.StringIO()):
            for invalid in ({}, {"other": 100}, {"archive": True}, {"review": -1}):
                with self.assertRaises(SystemExit):
                    run(invalid, action="plan")

        result = run({"inspect": 1800, "archive": 4000, "config": 100}, "--max-runs", "7")
        self.assertEqual(result["screening_order"], ["default", "prefill-aligned", "primary"])
        self.assertEqual(result["decision"]["status"], "eligible")
        profiles = result["selection"]["profiles"]
        self.assertEqual(profiles["prefill-helper"]["workflow_eligible"], ["inspect"])
        self.assertEqual(profiles["prefill-aligned"]["workflow_targeted"], ["archive", "inspect"])
        rated = result["decision"]["screening"]["prefill-aligned"]
        self.assertEqual(rated["ratios"]["ttft"], 1)
        self.assertAlmostEqual(rated["score"], (4600/4000)/(1700/1800))
        self.assertEqual(rated["workflow_first_ms"]["baseline"]["missed"], ["archive", "inspect"])

        data = bunny.evidence(self.folder, result["trial"])
        self.assertEqual(data["decision"], bunny.review(data))
        last = data["runs"][-1]["workflow"]
        last["steps"]["archive"]["first_ms"] = last["archive_first_ms"] = 4050
        self.assertEqual(bunny.review(data)["status"], "workflow_first_missed")
        historical = bunny.digest(data)
        bunny.write(self.folder / (historical+".json"), data)
        preview = run({"archive": 3200}, "--history", historical, action="plan")
        prior = preview["history"]["workflow"]
        self.assertEqual(prior["primary"]["missed"], ["archive"])
        self.assertEqual(prior["prefill-aligned"]["missed"], [])
        self.assertEqual(prior["prefill-aligned"]["handoff_bytes"]["archive"], 10000)
        self.assertEqual(preview["screening_order"], ["default", "prefill-aligned"])
        self.assertEqual(run({"archive": 3000})["decision"]["status"], "workflow_first_missed")
        self.assertEqual(run({"review": 300})["screening_order"], ["default", "primary"])

    def test_startup_is_an_additional_gate(self):
        default, helper = measure("default", 0), measure("prefill-helper", 0)
        hot = bunny.compare(default, helper, "complete")
        cold = bunny.compare(default, helper, "complete", 1)
        self.assertEqual(hot["load"]["break_even_tasks"], 2)
        self.assertAlmostEqual(hot["score"], 1.2)
        self.assertLess(cold["score"], 1.)
        self.assertTrue(cold["regression"])
        self.assertGreater(bunny.compare(default, helper, "complete", 32)["score"], 1.03)

    def test_native_capacity_limits_the_proposal(self):
        def capped(name):
            entry = plan(name)
            if entry["prefill_helper"]["layers"] > 18:
                raise RuntimeError("prefill helper cannot fit the requested prefix")
            return entry

        session = SimpleNamespace(a=SimpleNamespace(service=True), plan=capped)
        report = dict(plans={"prefill-helper": plan("prefill-helper")}, rejected={}, split_source="prefill-helper")
        proposal = dict(profile="prefill-helper-24", layers=24, original=16)
        self.assertEqual(bunny.propose(session, report, proposal), "prefill-helper-18")
        self.assertEqual(proposal["requested_layers"], 24)
        self.assertEqual(len(report["plans"]), 2)

    def test_aligned_split_keeps_the_original_tile_and_cache(self):
        self.file.write_text(json.dumps(dict(format=policy.FORMAT, profiles=["prefill-aligned"])), encoding="utf-8")
        original = self.execute()
        replay = self.execute("--learn-split", "--history", original["trial"])
        self.assertEqual(replay["screening_order"], ["default", "prefill-aligned-split-14"])
        self.assertEqual(replay["proposal"]["window"], 1024)

        def cached(name):
            return dict(plan(name), prefill_window=2048, projection_cache_bytes=1024)

        preview = self.execute(action="plan", planner=cached)
        recipe = "prefill-aligned-2048-cache"
        self.assertEqual(preview["screening_order"], ["default", recipe])
        changed = self.execute(action="plan", planner=lambda n: dict(cached(n), mtp_max=0 if n == recipe else 2))
        self.assertIn(recipe, changed["rejected"])

    def test_order_obeys_length_and_explicit_selection(self):
        report = dict(plans={p: plan(p) for p in ("default", "compact", "prefill-helper")},
                      baseline=bunny.START, goal="complete", scope={}, runs=[], max_runs=3,
                      history=dict(seconds={"default": 10}, screening={"prefill-helper": 1.2}))
        self.assertEqual(policy.order(report, 1200), ["compact"])
        self.assertEqual(policy.order(report, 20000, explicit=True), ["compact", "prefill-helper"])
        chosen = policy.schedule(report, 20000, explicit=False, available=25)
        self.assertEqual(chosen, ["default", "prefill-helper"])
        self.assertEqual(report["selection"]["profiles"]["compact"]["skip"], "time_budget")

    def test_replay_never_reuses_holdouts_or_authorizes_a_profile(self):
        original = self.execute("--max-runs", "6")
        self.assertEqual(original["decision"]["status"], "eligible")
        path = self.folder / (original["trial"] + ".json")
        data = json.loads(path.read_bytes())
        self.assertNotIn("private source", path.read_text(encoding="utf-8"))
        self.assertIn("compact", data["rejected"])
        # Impossible holdout measurements must not affect scheduling or calibration.
        for row in data["runs"]:
            if row["case"] > 0:
                row["seconds"] = 9999
                row["session"]["steps"]["inspect"]["prefix_stage_ms"] = 1
        key = bunny.digest(data)
        bunny.write(self.folder / (key + ".json"), data)
        opts = ["--learn-split", "--history", key]
        preview = self.execute(*opts, action="plan")
        self.assertEqual(preview["screening_order"], ["default", "prefill-helper-14"])
        self.assertEqual(preview["selection"]["estimated_seconds"], 33)
        short = self.execute(*opts)
        self.assertEqual((short["runs"], short["decision"]["status"]), (2, "inconclusive"))
        full = self.execute(*opts, "--max-runs", "6")
        self.assertEqual((full["runs"], full["decision"]["status"]), (6, "eligible"))
        self.assertFalse((self.folder / "active.json").exists())
        self.assertEqual(self.execute("--learn-split", "--max-runs", "7")["runs"], 7)

    def test_history_needs_matching_selection_and_native_plan(self):
        prior = self.execute()
        flags = ["--history", prior["trial"]]
        context = self.execute(action="plan")
        context["scope"]["driver"] = "B"
        with self.assertRaisesRegex(ValueError, "STALE_HISTORY"):
            bunny.history(context, self.folder, prior["trial"])
        with self.assertRaisesRegex(ValueError, "native plan"):
            self.execute(*flags, action="plan", planner=lambda p: dict(plan(p), changed=True))
        # Replacing only a holdout is allowed. The first source binds scheduling history.
        (self.folder / "source1.txt").write_text("other holdout", encoding="utf-8")
        self.assertEqual(self.execute(*flags, action="plan")["history"]["trial"], prior["trial"])
        (self.folder / "source0.txt").write_text("other selection", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "STALE_HISTORY"):
            self.execute(*flags, action="plan")

    def test_failed_baseline_stops_early(self):
        def incomplete(name, source):
            self.assertEqual(name, "default")
            return dict(measure(name, source), failures={"review": "truncated"})

        result = self.execute("--max-runs", "6", sampler=incomplete)
        self.assertEqual(result["runs"], 1)
        self.assertEqual(result["decision"]["baseline_failures"], {"review": "truncated"})
