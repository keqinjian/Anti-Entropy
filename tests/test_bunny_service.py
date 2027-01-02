"""Check warm-service trial accounting and controller handoff without a GPU."""
from contextlib import redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import bunny, bunny_service, session_bench, studio_bunny


def trial_row(profile, path):
    gain = 1 if profile == "default" else 1.2
    turn = dict(output_tokens=21, first_ms=120/gain, total_ms=200/gain, decode_ms=80/gain)
    turns = [dict(turn, input_tokens=8192, cached_tokens=0, prefill_tps=4000*gain, reason="stop"),
             dict(turn, input_tokens=9311, cached_tokens=8212, prefill_tps=3000*gain, reason="stop")]
    return dict(profile=profile, plan=plan(profile), input=path.name, output="same",
                stats=bunny_service.summarize(turns), turns=turns, seconds=.1)


def plan(name):
    return dict(bunny_profile=name, prefill_window=1024 if name == "default" else 4096)


class ServiceTest(unittest.TestCase):
    def test_mapped_adaptive_requires_engine_support_before_planning(self):
        session = object.__new__(bunny.Session)
        session.command = ["ae", "serve"]
        session.features = None
        profile = "v2:codec=mapped,cpu_experts=4,lookup=0,mtp=auto"
        with patch.object(session, "invoke", return_value=SimpleNamespace(stdout=b"old engine")) as run:
            with self.assertRaisesRegex(RuntimeError, "qwen-stream-boost"):
                session.plan(profile)
            self.assertFalse(session.stream_boost)
            run.assert_called_once_with(["ae", "--help"])

    def test_studio_keeps_usage_separate_across_approval_and_rollback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ae = root / "ae"
            ae.touch()
            shards = [root / f"model-{i:05}-of-00002.gguf" for i in (1, 2)]
            for path in shards:
                path.touch()
            cfg = dict(weights=str(shards[0]), port=0, gpus=[dict(gpu=0)])
            cards = [dict(gpu=0, pci="03:00.0")]
            w = studio_bunny.Workspace(root, ae, cfg, cards)
            w.folder.mkdir()
            fresh = dict(cold_short=dict(dict.fromkeys(bunny.usage.COUNTERS, 0), requests=1,
                                         fresh_tokens=30, prompt_ms=40, decode_steps=20, decode_ms=90))
            bunny.write(w.usage_path, dict(enabled=True, profile="default", requests=1, buckets=fresh))
            candidate = "v2:window=2048"
            bunny.write(w.pointer, dict(profile=candidate, revision=1, trial="approved", previous="v2"))
            self.assertEqual(w.read()["demand"]["requests"], 0)
            w.observe(candidate, fresh)
            w.learning(True)
            bunny.write(w.pointer, dict(profile="v2", revision=2, previous=candidate, trial=None))
            self.assertEqual(w.read()["demand"]["requests"], 1)
            w.observe("v2", fresh)
            self.assertEqual(w.demand("default")["requests"], 2)
            self.assertEqual(w.demand(candidate)["requests"], 1)
            w.learning(False)
            self.assertEqual(w.demand(candidate), dict(enabled=False, requests=0))
            self.assertEqual(w.read()["demand"], dict(enabled=False, requests=0))
            shards[1].write_bytes(b"replacement")
            self.assertNotEqual(studio_bunny.Workspace(root, ae, cfg, cards).scope, w.scope)

    def test_studio_does_not_offer_approval_when_holdouts_disagree(self):
        rows = [dict(case=i, **trial_row(p, Path(str(i)))) for i in range(3)
                for p in (("wide", "default") if i == 1 else ("default", "wide"))]
        report = dict(baseline=bunny.START, runs=rows, goal="complete", screening_order=["default", "wide"])
        report["decision"] = bunny.review(report)
        self.assertEqual(studio_bunny.summary("test", report)["decision"]["status"], "eligible")
        rows[-1]["output"] = "different"
        self.assertEqual(studio_bunny.summary("test", report)["decision"]["status"], "output_changed")

    def test_dialogue_checks_the_actual_budget_and_timing(self):
        ledger = dict(id="id", input_tokens=6, cached_tokens=0, output_tokens=3, reason="stop",
                      max_tokens=32, reasoning_effort="low", model_first_ms=10, prompt_ms=9,
                      decode_ms=12, prefill_tps=500)
        usage = dict(prompt_tokens=6, prompt_tokens_details=dict(cached_tokens=0), completion_tokens=3)
        result = dict(id="id", usage=usage, finish="stop", first_ms=11, total_ms=24,
                      max_gap_ms=6, output_sha256="ok")

        def call(path, body=None):
            if path == "chat/completions":
                self.assertEqual(body["max_tokens"], 4)
            return dict(recent=[ledger])

        client = SimpleNamespace(call=call)
        with patch.object(bunny_service.workflow, "capture", return_value=(result, {"content": "ok"})):
            with self.assertRaisesRegex(bunny_service.Incomplete, "ledger_mismatch") as failure:
                bunny_service.dialogue(client, ["one", "two"], 4)
            self.assertEqual(failure.exception.evidence["turns"][0]["mismatch"], ["max_tokens", "reasoning_effort"])
            ledger.update(max_tokens=4, reasoning_effort="off")
            result["first_ms"] = 0
            with self.assertRaisesRegex(bunny_service.Incomplete, "incomplete_timing"):
                bunny_service.dialogue(client, ["one", "two"], 4)

    def test_v2_native_contract_and_tool_support(self):
        args = SimpleNamespace(matmul="boost", session=False, workflow=False)
        binding = dict(format="bunny-service-v2", model_id="qwen4-35b-a3b", matmul="guarded",
                       requested_matmul="boost")
        native = dict(bunny=binding, model_id=binding["model_id"], matmul="guarded", boost_matmul="guarded",
                      bunny_recipe={"mtp": "auto"}, bunny_capabilities={"mtp": ["1", "auto"]},
                      bunny_profile="v2:mtp=auto")
        self.assertEqual(bunny_service.check_recipe(native, args), "guarded")
        with patch.dict(native, bunny_profile="v2:mtp=1"), self.assertRaisesRegex(RuntimeError, "recipe"):
            bunny_service.check_recipe(native, args)
        args.matmul = "strict"
        with self.assertRaisesRegex(RuntimeError, "contract"):
            bunny_service.check_recipe(native, args)
        args.session = True
        native.update(model_id="ternary-bonsai-2-2b", matmul="strict")
        binding.update(model_id=native["model_id"], matmul="strict", requested_matmul="strict")
        with self.assertRaisesRegex(RuntimeError, "tool tasks"):
            bunny_service.check_recipe(native, args)

    def test_v2_proposal_trial_report_and_rollback(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(bunny, "Session") as ctor:
            state = Path(temp)
            cli = ["--v2", "--state", temp, "--weights", temp, "--ae", "unused",
                   "--gpu", "0", "--vram-mib", "16", "--ram-mib", "32", "--cores", "2",
                   "--seconds", "60", "--goal", "complete"]
            session = ctor.return_value
            session.started = bunny.clock()
            session.end = session.started + 60
            session.scope = dict(format="bunny-service-v2", weights=["not_public.gguf"],
                                 limits=dict(gpu=3, helper_gpu=1, vram_mib=28000, helper_vram_mib=21000),
                                 device=dict(gpu=0, pci="not_public", sm=89, name="front", vram_bytes=32 << 30),
                                 helper=dict(gpu=1, pci="not_public", sm=70, name="rear", vram_bytes=24 << 30))

            def native(name):
                actions = {} if name == "v2" else {"window": int(name.split("=")[1])}
                return dict(model_id="test", bunny_profile=name, bunny_recipe=actions, matmul="strict",
                            bunny={"pci": "not_public"}, bunny_capabilities={"window": [1024, 2048]},
                            parallel=1, prefill_window=actions.get("window", 1024), stages=[])

            def measure(name, path):
                row = trial_row("default" if name == "v2" else "wide", path)
                return dict(row, profile=name, plan=native(name), seconds=.8, startup_s=.1 if name == "v2" else .3)

            session.plan.side_effect = native
            session.measure.side_effect = measure

            def call(action, *args):
                session.a = bunny.arguments([action, *cli, *args])
                with redirect_stderr(io.StringIO()):
                    return bunny.execute(session.a)

            desc = call("describe")
            proposal = state / "local.json"
            bunny.write(proposal, dict(format="bunny-proposal-v2", context=desc["context"],
                                       candidates=[{"window": 1024}, {"window": 2048}]))
            options = ["--proposal", str(proposal)]
            preview = call("plan", *options)
            self.assertEqual(preview["screening_order"], ["v2", "v2:window=2048"])
            self.assertIn("duplicate", preview["rejected"]["v2:window=1024"])
            self.assertNotIn("not_public", bunny.encode([desc, preview]))
            self.assertFalse(session.measure.called)
            result = call("trial", *options)
            self.assertEqual(desc["devices"], preview["devices"])
            self.assertEqual(preview["devices"], result["devices"])
            self.assertEqual([d["budget_mib"] for d in result["devices"]], [28000, 21000])
            self.assertEqual([(d["requested_gpu"], d["gpu"], d["name"]) for d in result["devices"]],
                             [(3, 0, "front"), (1, 1, "rear")])
            self.assertEqual(result["decision"]["status"], "eligible")
            self.assertIn("holdouts", result["cost"])
            self.assertFalse((state / "active.json").exists())
            offline = bunny.arguments(["report", "--v2", "--state", temp, "--trial", result["trial"]])
            ctor.reset_mock()
            priced = call("report", "--trial", result["trial"], "--horizon", "10", "--load-span", "1")
            self.assertEqual(priced["cost"]["holdouts"]["adoption"]["advice"], "keep_baseline")
            self.assertEqual(priced["decision"], result["decision"])
            self.assertEqual(bunny.execute(offline), result)
            ctor.assert_not_called()
            active = call("activate", "--trial", result["trial"], "--expect", "0")
            self.assertEqual(active["profile"], "v2:window=2048")
            with self.assertRaisesRegex(ValueError, "STALE_CONTEXT"):
                call("plan", *options)
            self.assertEqual(call("plan")["screening_order"], ["v2:window=2048", "v2"])
            self.assertEqual(call("rollback", "--expect", "1")["profile"], "v2")

    def test_initial_layout_is_the_measured_rollback_target(self):
        phase = "v2:codec=phase,window=4096"
        cache = "v2:cache=auto,codec=phase,window=4096"
        with tempfile.TemporaryDirectory() as temp, patch.object(bunny, "Session") as ctor:
            session = ctor.return_value
            session.scope = dict(format="bunny-service-v2", limits=dict(gpu=0, vram_mib=30000),
                                 device=dict(gpu=0, pci="local", sm=70, name="test", vram_bytes=32 << 30))
            session.started = bunny.clock()
            session.end = session.started + 60

            def native(profile):
                if profile == cache:
                    raise RuntimeError('Bunny action not applied: cache resolved to "off"')
                self.assertIn(profile, ("v2", phase))
                return dict(model_id="qwen4-35b-a3b", bunny_profile=profile, matmul="staged", parallel=1,
                            bunny_recipe={} if profile == "v2" else dict(codec="phase", window=4096),
                            bunny_capabilities=dict(codec=["phase"], window=[4096]), stages=[],
                            prefill_window=1024 if profile == "v2" else 4096)

            def call(action, *options):
                session.a = bunny.arguments([action, "--v2", "--initial-layout", cache, "--matmul", "boost",
                                             "--state", temp, "--weights", temp, "--ae", "unused", "--gpu", "0",
                                             "--vram-mib", "30000", "--ram-mib", "32768", "--cores", "4",
                                             "--seconds", "60", "--goal", "complete", *options])
                with redirect_stderr(io.StringIO()):
                    return bunny.execute(session.a)

            session.plan.side_effect = native
            session.measure.side_effect = lambda name, path: dict(
                trial_row("default" if name == phase else "wide", path), profile=name, plan=native(name))
            self.assertEqual(call("describe")["profile"], phase)
            result = call("trial", "--search", "fixed")
            self.assertEqual(result["screening_order"], [phase, "v2"])
            active = call("activate", "--trial", result["trial"], "--expect", "0")
            self.assertEqual(active["profile"], "v2")
            self.assertEqual(call("rollback", "--expect", "1")["profile"], phase)

    def test_verification_counts_work_not_only_accepted_drafts(self):
        # A final standalone Flash proposal is not a verification row.
        first = dict(output_tokens=4, verified_batches=1, verified_rows=2, drafted=2, proposed=2, accepted=1)
        # Qwen may trim proposals before verification, or use a lookup without a draft.
        second = dict(output_tokens=3, verified_batches=1, verified_rows=2, drafted=2, proposed=1, accepted=0)
        work = bunny_service.verification_work([first, second])
        self.assertEqual((work["rows"], work["batches"], work["rejected"]), (4, 2, 2))
        self.assertEqual(work["drafted_per_decode_token"], 4 / 5)
        first["flash_ahead"] = dict(drafted=3, attempts=1, reused=0, layers=14, wasted_layers=14)
        work = bunny_service.verification_work([first, second])
        self.assertEqual((work["drafted"], work["all_drafted_per_decode_token"]), (4, 7 / 5))
        self.assertEqual(work["flash_ahead"]["wasted_layers"], 14)
        first["draft_confidence"] = [dict(depth=1, decile=7, issued=1, verified=1, accepted=1)]
        second["draft_confidence"] = [dict(depth=1, decile=7, issued=1, verified=1, accepted=0),
                                      dict(depth=2, decile=1, issued=1, verified=0, accepted=0)]
        bins = bunny_service.verification_work([first, second])["confidence"]
        self.assertEqual([b["hit_rate"] for b in bins], [.5, None])
        del second["verified_rows"]
        self.assertNotIn("rows", bunny_service.verification_work([first, second]))

    def test_calibration_uses_only_first_read(self):
        first = dict(prefix_stage_ms=5276, suffix_stage_ms=4395, handoff_bytes=566067200)
        row = dict(profile="prefill-helper", failures={}, session=dict(steps=dict(inspect=first)),
                   plan=dict(stages=[dict(end=40)], mtp_max=2, prefill_helper=dict(layers=16)))
        self.assertEqual(bunny_service.balanced_prefix(row)["profile"], "prefill-helper-14")
        first["handoff_bytes"] = 0
        self.assertIsNone(bunny_service.balanced_prefix(row))

    @patch.dict("os.environ", CUDA_VISIBLE_DEVICES="0,1,2,3")
    def test_subset_binds_both_gpu_caps_by_id(self):
        devices = [{"gpu": 0, "pci": "03:00.0"}, {"gpu": 1, "pci": "01:00.0"}]
        with tempfile.TemporaryDirectory() as temp, patch.object(bunny.Session, "invoke") as invoke, \
                patch.object(bunny.shutil, "which", return_value=None):
            model = Path(temp) / "sample.gguf"
            model.write_bytes(b"model")
            a = SimpleNamespace(ae=model, weights=model, service=True, session=True, workflow=False,
                                extra=False, seconds=30, gpu=3, helper_gpu=0, vram_mib=32, helper_vram_mib=8,
                                ram_mib=64, cores=2, pinned_mib=4, reserve_mib=1, context=49152,
                                max_tokens=1792, parallel=1, kv_pool_tokens=0)
            invoke.side_effect = [SimpleNamespace(stdout=b"stub"),
                                  SimpleNamespace(stdout=json.dumps({"devices": devices, "features": ["qwen-stream-boost"]}).encode())]
            session = bunny.Session(a)
            self.assertTrue(session.stream_boost)
            self.assertEqual(invoke.call_count, 2)
        self.assertEqual(session.env["CUDA_VISIBLE_DEVICES"], "3,0")
        self.assertEqual(session.options[-4:], ["--gpu", "1", "--vram-mib", "8"])
        self.assertEqual(session.scope["limits"]["helper_gpu"], 0)
        self.assertIn("primary", bunny_service.profiles(a))
        self.assertNotIn("primary", bunny_service.profiles(SimpleNamespace(helper_gpu=None)))
        grant = dict(pci="03:00.0", vram=32 << 20, helper=dict(pci="01:00.0", vram=8 << 20),
                     cores=2, max_tokens=1792, ram=64 << 20, pinned=4 << 20, reserve=1 << 20)
        native = dict(bunny_profile="default", bunny=grant, matmul="strict", vram_bytes=38 << 20,
                      stages=[dict(gpu=1, bytes=8 << 20), dict(gpu=0, bytes=30 << 20)],
                      parallel=1, context_per_lane=49152, prefix_cache=True, kv_pool_tokens=0,
                      host_weights=0, ple_mapping_bytes=0, pinned_bytes=0)
        session.check_plan(native)
        with patch.dict(grant, cores=3), self.assertRaisesRegex(RuntimeError, "resource grant"):
            session.check_plan(native)
        native["stages"].reverse()
        session.check_plan(native)
        native["stages"][0]["bytes"] -= 1
        native["stages"][1]["bytes"] += 1
        with self.assertRaisesRegex(RuntimeError, "per-GPU"):
            session.check_plan(native)
        native.update(bunny_profile="primary", vram_bytes=31 << 20, stages=[dict(gpu=0, bytes=31 << 20)])
        session.check_plan(native)
        native.update(bunny_profile="prefill-helper", vram_bytes=39 << 20,
                      prefill_window=4096, prefill_helper=dict(gpu=1, bytes=8 << 20, layers=16,
                                                               minimum_tokens=16384))
        session.check_plan(native)
        a.parallel = native["parallel"] = 4
        native["prefill_window"] = 2048
        self.assertIn("prefill-helper", bunny_service.profiles(a))
        with self.assertRaisesRegex(RuntimeError, "helper window"):
            session.check_plan(native)
        native["prefill_helper"]["minimum_tokens"] = 8192
        session.check_plan(native)
        with patch.dict(native, projection_cache_bytes=2048, bunny_profile="prefill-aligned-2048-cache-split-16"):
            session.check_plan(native)
            native["projection_cache_bytes"] = 0
            with self.assertRaisesRegex(RuntimeError, "recipe changed"):
                session.check_plan(native)
        native["prefill_helper"]["bytes"] += 1
        with self.assertRaisesRegex(RuntimeError, "per-GPU"):
            session.check_plan(native)
        grant["helper"]["vram"] += 1
        with self.assertRaisesRegex(RuntimeError, "VRAM cap"):
            session.check_plan(native)

    def test_real_delta_and_slow_followup(self):
        a, b = (trial_row(name, Path("case")) for name in ("default", "wide"))
        self.assertEqual(a["stats"]["prefill_tps"], 3000)
        self.assertEqual(a["stats"]["decode_tps"], 250)
        self.assertAlmostEqual(bunny.compare(a, b, "balanced")["score"], 1.2)
        self.assertAlmostEqual(bunny.compare(a, b, "complete")["score"], 1.2)
        b["stats"]["follow_ms"] = 140
        self.assertTrue(bunny.compare(a, b, "prefill")["regression"])
        a["turns"][1]["cached_tokens"] = 0
        with self.assertRaisesRegex(RuntimeError, "cached"):
            bunny_service.summarize(a["turns"])

    def test_incomplete_answers_are_not_wins(self):
        runs = [dict(case=0, **trial_row(p, Path("case"))) for p in ("default", "wide")]
        for r in runs:
            r["turns"][0]["reason"] = "length"
            r["stats"] = bunny_service.summarize(r["turns"])
        decision = bunny.review(dict(baseline=bunny.START, goal="decode", runs=runs))
        self.assertEqual(decision["status"], "incomplete")
        self.assertEqual(decision["screening"]["wide"]["failures"]["wide"]["fresh"], "truncated")
        no_text = dict(first_ms=None, finish="length", usage={"completion_tokens": 64})
        with patch.object(bunny_service.workflow, "capture", return_value=(no_text, {})):
            with self.assertRaisesRegex(RuntimeError, "follow: no_visible_output"):
                bunny_service.read_turn(None, [], 64, "follow")

    def test_workflow_throughput_requires_overlap_and_grades(self):
        summary = dict(drained=True, balanced=True, peak_inflight=3, complete=True, workflow_ms=500,
                       output_tokens=120, cached_tokens=19057, evaluated_tokens=15452,
                       total_tps=240, review_first_ms=20, review_decode=200,
                       review_pp=3400, inspect_ms=80, archive_first_ms=60, slowest_short_ms=32, task_ms=470)
        request = dict(input_sha256="in", output_sha256="out", ok=True, finish="stop",
                       first_ms=20, total_ms=80)
        rows = {}
        for name, start, hit, new in zip(bunny_service.workflow.LIMIT, (0, 180, 390, 220, 240, 250),
                                         (0, 9019, 10038, 0, 0, 0), (9000, 1000, 64, 5300, 64, 24)):
            eng = dict(id=name, max_tokens=bunny_service.workflow.LIMIT[name],
                       cached_tokens=hit, input_tokens=hit+new, output_tokens=20,
                       prompt_ms=16, decode_ms=64, expert_h2d_bytes=120, handoff_bytes=0)
            rows[name] = dict(request, id=name, start_ms=start, end_ms=start+80, engine=eng)
        rows["inspect"]["finish"] = "tool_calls"
        report = dict(summary=summary, requests=rows, plan=dict(prefill_helper={"minimum_tokens": 8192}))
        a = dict(profile="default", **bunny_service.workflow_row("case", report))
        self.assertEqual(a["workflow"]["helper"], dict(eligible=["inspect"], relayed=[]))
        self.assertEqual(a["workflow"]["steps"]["archive"]["review_overlap_ms"], 40)
        self.assertEqual(bunny_service.fresh_tokens(a), 9000)
        counters = bunny_service.activity([r["engine"] for r in rows.values()])
        self.assertEqual(counters, dict(expert_h2d_bytes=720, handoff_bytes=0))
        b = deepcopy(a)
        b.update(profile="wide")
        b["stats"]["throughput"] *= 1.25
        b["workflow"]["slowest_short_ms"] *= 2
        pair = bunny.compare(a, b, "throughput")
        self.assertEqual(pair["score"], 1.25)
        self.assertTrue(pair["regression"])
        with patch.dict(rows["review"]["engine"], cached_tokens=2048), patch.dict(rows["patch"], id="review"):
            failures = bunny_service.workflow_row("case", report)["failures"]
            self.assertEqual(failures["review_cache"], "missing_history")
            self.assertEqual(failures["patch"], "ledger_mismatch")
            self.assertEqual(failures["ledger"], "not_reconciled")
        rows["config"].update(ok=False, mismatch="wrong_number")
        rows["review"].update(start_ms=100, end_ms=180)
        summary.update(complete=False, skipped=[])
        broken = bunny_service.workflow_row("case", report)
        self.assertEqual(broken["failures"], {"config": "wrong_number", "overlap": "missing"})
        self.assertIsNone(broken["stats"]["throughput"])

    def test_long_session_charges_real_followups_and_detects_replay(self):
        data = {}
        history = 0
        for i, name in enumerate(("inspect", "review", "patch", "small", "medium")):
            fresh = (32000, 1024, 64, 400, 4300)[i]
            engine = dict(cached_tokens=history, input_tokens=history+fresh, output_tokens=21,
                          prompt_ms=(8000, 240, 40, 120, 1000)[i], decode_ms=100)
            data[name] = dict(input_sha256="input", output_sha256="output",
                              finish="stop" if i else "tool_calls", ok=True, engine=engine,
                              first_ms=engine["prompt_ms"]+5, total_ms=engine["prompt_ms"]+105,
                              start_ms=8500 if i else 0, cache_shortfall=int(i > 0))
            history += fresh + 20
        summary = dict(drained=True, balanced=True, elapsed_ms=10500)
        result = session_bench.score("case", data, summary)
        self.assertFalse(result["failures"])
        self.assertEqual(result["stats"]["ttft_ms"], 8005)
        self.assertEqual(result["stats"]["text_ms"], 8745)
        self.assertEqual(result["stats"]["decode_tps"], 200)
        self.assertEqual(result["stats"]["prefill_tps"], 1000*5788/1400)
        data["patch"].update(cache_shortfall=21)
        stale = session_bench.score("case", data, summary)
        self.assertEqual(stale["failures"], {"patch_cache": "missing_history"})
        self.assertNotIn("prefill_tps", stale["stats"])

    def test_service_handoff(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(bunny, "Session") as sessions:
            a = SimpleNamespace(action="trial", state=Path(temp), service=True, goal="ttft", case=None,
                                candidate=["wide"], seconds=60, max_runs=6, context=16384, max_tokens=128,
                                expect=0)
            session = sessions.return_value
            session.started, session.a, session.scope = bunny.clock(), a, {"service": True}
            session.end = session.started + a.seconds
            session.plan.side_effect = plan
            session.measure.side_effect = trial_row
            with redirect_stderr(io.StringIO()):
                result = bunny.execute(a)
            self.assertEqual(result["decision"]["status"], "eligible")
            path = a.state / "active.json"
            self.assertFalse(path.exists())
            a.action, a.trial = "activate", result["trial"]
            session.plan.side_effect = lambda name: dict(bunny_profile=name, changed=True)
            with self.assertRaisesRegex(ValueError, "baseline service plan"):
                bunny.execute(a)
            session.plan.side_effect = plan
            live = bunny.execute(a)
            self.assertEqual(live["service_plan"]["bunny_profile"], "wide")
            a.action, a.trial, a.expect = "rollback", None, live["revision"]
            with patch.dict(session.scope, limits={"ram_mib": 4096}):
                with self.assertRaisesRegex(ValueError, "STALE_CONTEXT"):
                    bunny.execute(a)
            drift = deepcopy(live)
            drift["previous_plan"]["window"] = 1234
            bunny.write(path, drift)
            with self.assertRaisesRegex(ValueError, "prior service plan"):
                bunny.execute(a)
            bunny.write(path, live)
            restored = bunny.execute(a)
            self.assertEqual(restored["service_plan"]["bunny_profile"], "default")
            self.assertEqual(restored["previous_trial"], result["trial"])
