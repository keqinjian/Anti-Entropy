"""Offline checks for the three-way upgrade replay."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import bunny_upgrade as upgrade, studio_bunny, studio_runtime


def fixture(old, native, personal):
    runs = []
    for i in range(3):
        for role, speed in zip(upgrade.ROLES, (old, native, personal)):
            runs.append(dict(case=i, role=role, input=str(i), output="same",
                             stats=dict(decode_tps=speed, prefill_tps=1000, ttft_ms=100,
                                        sampled_tokens=64, finish="length")))
    return runs


def service_args(root):
    return upgrade.arguments(["--service", "--candidate", "wide-cache", "--old-ae", "old",
                              "--new-ae", "new", "--weights", "model", "--out", str(root/"out"),
                              "--gpu", "0", "--cores", "1", "--vram-mib", "4096",
                              "--ram-mib", "8192", "--seconds", "45"])


class Service:
    """Synthetic timings. Use the real comparison, case and evidence formats."""
    def __init__(self, args):
        self.end = upgrade.bunny.clock() + 30
        self.command = [str(args.ae)]
        self.scope = dict(version="test", executable={"sha256": str(args.ae)}, workload="http-followup-v2")

    @staticmethod
    def plan(name):
        return dict(bunny={}, bunny_profile=name, stages=[{"gpu": 0}], projection_cache_bytes=0,
                    prefill_window=4096 if name == "wide-cache" else 1024)

    def invoke(self, command):
        native = {k: v for k, v in self.plan("default").items() if not k.startswith("bunny")}
        return SimpleNamespace(stderr=json.dumps(native).encode())

    def measure(self, name, path):
        speed = 1.1 if name == "wide-cache" else 1.
        stats = dict(finish=["stop", "stop"], sampled_tokens=4, total_ms=1000/speed,
                     decode_tps=100*speed, prefill_tps=1200*speed, ttft_ms=50/speed,
                     fresh_prefill_tps=1300*speed, follow_ms=20/speed)
        return dict(profile=name, plan=self.plan(name), seconds=.1, startup_s=.01, stats=stats,
                    turns=[{"reason": "stop"}, {"reason": "stop"}],
                    input=upgrade.bunny.service.workflow.digest(json.loads(path.read_bytes())), output="same")


class DeploymentIdentityTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ae = self.root / "ae"
        self.shards = [self.root / f"model-{n:05d}-of-00002.gguf" for n in (1, 2)]
        for path in [self.ae, *self.shards]:
            path.write_bytes(b"old")
        self.cards = [dict(gpu=i, pci=f"0{i+1}:00.0", name=f"card {i}", sm=89, vram_bytes=8 << 30)
                      for i in range(2)]
        self.cfg = studio_runtime.defaults({}, self.cards, str(self.shards[0]))
        self.cfg["gpus"] = [dict(gpu=i, vram_mib=4096) for i in (1, 0)]

    def workspace(self, cards=None, **changes):
        return studio_bunny.Workspace(self.root, self.ae, dict(self.cfg, **changes), cards or self.cards)

    def test_replacement_and_renumbering_isolate_approvals_but_not_free_memory(self):
        original = self.workspace()
        original.folder.mkdir()
        upgrade.bunny.write(original.pointer, dict(profile="wide", revision=1, trial="approved", previous="default"))
        polled = [dict(d, free_bytes=123) for d in reversed(self.cards)]
        self.assertTrue(original.matches_devices(polled))
        self.assertEqual(self.workspace(polled, port=12345).read()["trial"], "approved")
        self.assertTrue(original.matches_devices([dict(gpu=d["gpu"], pci=d["pci"]) for d in self.cards]))
        for changes in (dict(name="other"), dict(sm=70), dict(vram_bytes=16 << 30)):
            cards = [dict(self.cards[0], **changes), self.cards[1]]
            self.assertFalse(original.matches_devices(cards))
            fresh = self.workspace(cards)
            self.assertIsNone(fresh.read()["trial"])
            with self.assertRaisesRegex(studio_runtime.Error, "预算"):
                fresh.arguments("rollback", dict(scope=original.scope, expect=1))
        cards = [dict(d, gpu=1-d["gpu"]) for d in self.cards]
        remapped = self.workspace(cards, gpus=list(reversed(self.cfg["gpus"])))
        self.assertEqual(remapped.pci, original.pci)
        self.assertIsNone(remapped.read()["trial"])

    def test_match_fresh_inventory_requires_previous_uuid(self):
        known = [dict(card, uuid=f"known-{i}") for i, card in enumerate(self.cards)]
        original = self.workspace(known)
        self.assertTrue(original.matches_devices(list(reversed(known))))
        self.assertTrue(self.workspace().matches_devices(known))  # older inventory can gain identity
        for observed in (self.cards[0], dict(known[0], uuid=""), dict(known[0], uuid="replacement")):
            self.assertFalse(original.matches_devices([observed, known[1]]))

    def test_ambiguous_device_ordinals_never_bind_approvals(self):
        known = [dict(card, uuid=f"known-{i}") for i, card in enumerate(self.cards)]
        original = self.workspace(known)
        replacement = dict(known[0], uuid="replacement")
        for cards in ([replacement, *known], [*known, replacement]):
            self.assertFalse(original.matches_devices(cards))
            with self.assertRaisesRegex(studio_runtime.Error, "设备"):
                self.workspace(cards)

    def test_masked_tuning_inventory_cannot_lose_a_known_uuid(self):
        known = [dict(card, uuid=f"known-{i}") for i, card in enumerate(self.cards)]
        workspace = self.workspace(known)
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,1"):
            args = workspace.arguments("plan", {}, v2=True)
        child = [dict(d, gpu=i) for i, d in enumerate(reversed(known))]
        child[0].pop("uuid")
        responses = [SimpleNamespace(stdout=b"fixture"), SimpleNamespace(stdout=json.dumps(dict(devices=child)).encode())]
        with patch.object(upgrade.bunny.Session, "invoke", side_effect=responses) as invoke:
            with self.assertRaisesRegex(ValueError, "GPU identity changed"):
                upgrade.bunny.Session(args)
            self.assertEqual(invoke.call_count, 2)

    def test_studio_detects_overwrites_even_when_the_file_stamp_is_preserved(self):
        rt = self.root / "draft"
        rt.mkdir()
        dense = rt / "dense.bin"
        dense.write_bytes(b"old")
        self.cfg["inference"] = dict(draft_dir=str(rt))
        old = self.workspace().scope
        (rt / "unrelated.log").touch()
        (self.root / "other.gguf").touch()
        self.assertEqual(self.workspace().scope, old)
        for path in [self.ae, self.shards[1], dense]:
            before = path.stat()
            path.write_bytes(b"new")
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            new = self.workspace().scope
            self.assertNotEqual(old, new, path.name)
            old = new

    def test_child_rechecks_the_masked_card_identity_before_tuning(self):
        workspace = self.workspace()
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,1"):
            args = workspace.arguments("plan", {}, v2=True)
        self.assertEqual(args.visible_devices, ["1", "3"])
        child = [dict(d, gpu=i) for i, d in enumerate(reversed(self.cards))]
        child[0]["sm"] = 70
        responses = [SimpleNamespace(stdout=b"fixture"), SimpleNamespace(stdout=json.dumps(dict(devices=child)).encode())]
        with patch.object(upgrade.bunny.Session, "invoke", side_effect=responses):
            with self.assertRaisesRegex(ValueError, "GPU identity changed"):
                upgrade.bunny.Session(args)
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3"):
            with self.assertRaisesRegex(studio_runtime.Error, "CUDA"):
                workspace.arguments("plan", {}, v2=True)


class UpgradeTest(unittest.TestCase):
    def test_flash_boost_checks_the_packed_native_control(self):
        class Flash(Service):
            def plan(self, name):
                return dict(super().plan(name), matmul="flash-iq", codec_policy="phase")

            def invoke(self, command):
                self.control = command
                return super().invoke(command)

        args = SimpleNamespace(old_ae=Path("old"), new_ae=Path("new"), v2=True, service=True,
                               flash_draft=Path("draft"), matmul="boost")
        with patch.object(upgrade.bunny, "Session", Flash):
            arms = upgrade.prepare(args, None, None, upgrade.bunny.clock()+30, {})
        command = arms["native"][0].control
        self.assertEqual(command[command.index("--codec-policy")+1], "phase")
        self.assertEqual(command[command.index("--mtp")+1], "1")

    def test_fixed_upgrade_controls_match_the_deployment_without_bunny_flags(self):
        class Fixed(Service):
            def __init__(self, args):
                super().__init__(args)
                if args.flash_ahead:
                    self.command.append("--flash-ahead")

            def plan(self, name):
                return dict(super().plan(name), matmul="strict")

            def invoke(self, command):
                self.control = command
                return super().invoke(command)

        common = ["--v2", "--compare-builds", "--old-ae", "old", "--new-ae", "new", "--out", "unused",
                  "--weights", "model", "--gpu", "0", "--cores", "2", "--vram-mib", "4096",
                  "--ram-mib", "8192", "--seconds", "45"]
        for options, base, controls in (
            (["--wide-cache"], "v2:cache=auto,window=4096", ["--sgemm", "--window", "4096", "--projection-cache-mib", "auto"]),
            (["--flash-ahead", "--flash-draft", "draft", "--flash-checkpoint-mib", "640",
              "--helper-gpu", "1", "--helper-vram-mib", "4096"], "v2:codec=phase,mtp=auto",
             ["--flash-ahead", "--graph", "--flash-turn-cache", "--mtp", "auto", "--codec-policy", "phase"]),
        ):
            with self.subTest(base=base), patch.object(upgrade.bunny, "Session", Fixed):
                args = upgrade.arguments(common + options)
                arms = upgrade.prepare(args, None, None, upgrade.bunny.clock()+30, {})
                self.assertEqual(arms["old"][1], base)
                session, key = arms["native"]
                self.assertEqual(key, base)
                self.assertEqual(session.control[1:], controls + ["--goal", "balanced", "--plan"])

    def test_v2_replays_the_intent_and_skips_absorbed_or_unsupported_recipes(self):
        class Build(Service):
            def __init__(self, args):
                super().__init__(args)
                self.build = args.ae.name
                self.scope.update(format="bunny-service-v2", controller="current", strategy="strategy",
                                  workflow={}, limits={"gpu": 0}, executable=upgrade.bunny.identity(args.ae, True))

            def plan(self, name):
                widths = [1024] if self.build == "removed" else [1024, 4096]
                intent = {} if name == "v2" else {"window": 4096}
                return dict(bunny={}, bunny_profile=name, matmul="strict", stages=[{"gpu": 0}],
                            bunny_recipe=intent, bunny_capabilities={"window": widths},
                            prefill_window=4096 if intent or self.build == "absorbed" else 1024)

            def invoke(self, command):
                native = {k: v for k, v in self.plan("v2").items() if not k.startswith("bunny")}
                return SimpleNamespace(stderr=json.dumps(native).encode())

        with tempfile.TemporaryDirectory() as folder, patch.object(upgrade.bunny, "Session", Build):
            root = Path(folder)
            old = root/"old"
            old.write_bytes(b"old")
            service = Build(SimpleNamespace(ae=old))
            plans = {key: service.plan(key) for key in ("v2", "v2:window=4096")}
            rows = [dict(case=i, profile=key, plan=plan, input=str(i), output="same",
                         stats=dict(finish="stop", sampled_tokens=40, decode_tps=100 if key == "v2" else 130,
                                    ttft_ms=40, prefill_tps=1000))
                    for i in range(3) for key, plan in plans.items()]
            trial = dict(scope=service.scope | {"controller": "prior"}, baseline={"profile": "v2"},
                         goal="decode", plans=plans, runs=rows)
            trial["decision"] = upgrade.bunny.review(trial)
            path = root/(upgrade.bunny.digest(trial) + ".json")
            upgrade.bunny.write(path, trial)
            for build, count, verdict in (("changed", 9, "consider_native"), ("absorbed", 6, "consider_native"),
                                          ("removed", 0, "incompatible")):
                new = root/build
                new.write_bytes(build.encode())
                args = upgrade.arguments(["--v2", "--old-trial", str(path), "--old-ae", str(old),
                                          "--new-ae", str(new), "--weights", "model", "--out", str(root/(build+"-out")),
                                          "--gpu", "0", "--cores", "1", "--vram-mib", "4096",
                                          "--ram-mib", "8192", "--seconds", "45"])
                result = upgrade.run(args)
                self.assertEqual((result["runs"], result["status"]), (count, verdict), result)
                self.assertEqual(result["migration"]["changed_tools"], ["controller"])
                if build == "removed":
                    self.assertIn("window", result["reason"])
                else:
                    self.assertEqual(result["migration"]["resolution"],
                                     "equivalent" if build == "absorbed" else "requires_replay")
                self.assertFalse(json.loads(Path(result["report"]).read_bytes())["activation_eligible"])
                self.assertFalse((args.out/"proposal.json").exists())
                if build == "changed":
                    args.plan, args.out = True, root/"preflight"
                    preflight = upgrade.run(args)
                    self.assertEqual((preflight["status"], preflight["runs"]), ("planned", 0))
                    current = Build(SimpleNamespace(ae=new))
                    context = upgrade.bunny.context_id(current.scope, upgrade.bunny.V2_START)
                    proposal = args.out/preflight["migration"]["proposal"]
                    self.assertEqual(upgrade.recipe.propose(current.plan("v2"), "decode", proposal, context),
                                     ["v2:window=4096"])
                    args = upgrade.arguments(["--v2", "--compare-builds", "--old-ae", str(old),
                                              "--new-ae", str(new), "--weights", "model", "--out", str(root/"core"),
                                              "--gpu", "0", "--cores", "1", "--vram-mib", "4096",
                                              "--ram-mib", "8192", "--seconds", "45"])
                    core = upgrade.run(args)
                    self.assertEqual((core["status"], core["runs"]), ("inconclusive", 6))
                    self.assertFalse((args.out/"proposal.json").exists())

    def test_service_preserves_cache_and_partial_turn_failures_without_scoring(self):
        service = upgrade.bunny.service

        class Replay(Service):
            def __init__(self, args):
                super().__init__(args)
                self.a, self.options, self.env = args, [], {}

            def check_plan(self, plan):
                pass

            measure = service.measure

        launches = iter(range(9))

        def launch(args, **kwargs):
            plan = Service.plan(args.options[-1])
            client = SimpleNamespace(plan=plan, startup=.01, index=next(launches))
            client.call = lambda path, *args: {"recent": [client.row]} if path == "requests" else {}
            return nullcontext(client)

        def capture(client, origin, name, body):
            fresh = name == "fresh"
            if not fresh and client.index == 1:
                return {"error": "private-error"}, {}
            if not fresh and client.index == 3:
                return {"error": "context_length_exceeded"}, {}
            size = 8192 if fresh else 9311
            hit = 0 if fresh else 8212
            if client.index == 0:
                hit = 4 if fresh else 8100
            if client.index == 2 and not fresh:
                hit = size
            common = 0 if fresh else 8195 if client.index == 0 else 8212
            client.row = dict(id="private-id", input_tokens=size, output_tokens=21, cached_tokens=hit,
                              history_common_tokens=common, history_gap_tokens=max(0, common-hit),
                              reason="stop", decode_ms=80, prefill_tps=4000, model_first_ms=50, prompt_ms=40)
            usage = dict(prompt_tokens=size, prompt_tokens_details={"cached_tokens": hit}, completion_tokens=21)
            return (dict(id="private-id", usage=usage, finish="stop", first_ms=60, total_ms=140,
                         max_gap_ms=10, output_sha256=service.workflow.digest("private-answer")),
                    {"role": "assistant", "content": "private-answer"})

        cases = [["private-prompt", str(i)] for i in range(3)]
        with (tempfile.TemporaryDirectory() as folder, patch.object(upgrade.bunny, "Session", Replay),
              patch.object(upgrade, "fresh_dialogues", return_value=cases), patch.object(service, "launch", launch),
              patch.object(service.workflow, "capture", capture)):
            result = upgrade.run(service_args(Path(folder)))
            raw = Path(result["report"]).read_bytes()
        self.assertNotIn(b"private-", raw)
        self.assertEqual((result["status"], result["runs"]), ("incomplete", 9))
        old, native, personal = json.loads(raw)["runs"][:3]
        self.assertEqual(old["failures"], {"fresh_cache": "unexpected_hit", "follow_cache": "missing_history"})
        self.assertEqual(old["history"], dict(previous_tokens=8212, common_tokens=8195, cached_tokens=8100,
                                              outside_common_tokens=17, gap_tokens=95, shortfall_tokens=112,
                                              reusable_missed_tokens=95))
        self.assertEqual(old["stats"]["sampled_tokens"], 42)
        self.assertEqual(old["turns"][0]["input_tokens"], 8192)
        self.assertEqual(native["failures"], {"follow": "stream_error"})
        self.assertEqual(json.loads(raw)["runs"][3]["failures"], {"follow": "context_length_exceeded"})
        self.assertEqual(native["turns"][0]["output_tokens"], 21)
        self.assertEqual(personal["failures"], {"follow_cache": "no_uncached_input"})

    def test_service_benchmark_and_approved_evidence_stay_separate(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(upgrade.bunny, "Session", Service):
            root = Path(folder)
            args = service_args(root)
            result = upgrade.run(args)
            self.assertEqual(result["status"], "candidate_for_trial")
            report = json.loads(Path(result["report"]).read_bytes())
            self.assertEqual(report["kind"], "bunny_service_benchmark")
            self.assertFalse(report["activation_eligible"])
            rows = report["runs"]
            self.assertEqual([r["role"] for r in rows[::3]], list(upgrade.ROLES))
            self.assertEqual(len({r["input"] for r in rows}), 3)
            trial = dict(scope=report["new"], baseline={"profile": "default"}, goal="complete",
                         plans={r["profile"]: r["plan"] for r in rows},
                         runs=[r for r in rows if r["role"] != "old"])
            trial["decision"] = upgrade.bunny.review(trial)
            path = root / (upgrade.bunny.digest(trial) + ".json")
            upgrade.bunny.write(path, trial)
            self.assertEqual(upgrade.approved(path, True)[1], "wide-cache")
            with self.assertRaisesRegex(ValueError, "fresh cases"):
                upgrade.service_paths(args, trial, {}, root)
            rows[0]["turns"][0]["reason"] = "length"
            self.assertEqual(upgrade.compare_runs(rows, "complete")["status"], "incomplete")

    def test_replay_distinguishes_personal_gain_from_upstream_gain(self):
        for speeds, status in [((100, 75, 102), "revalidate_personal"),
                               ((100, 110, 110), "consider_native"),
                               ((100, 75, 90), "personal_regressed")]:
            with self.subTest(speeds=speeds):
                self.assertEqual(upgrade.compare_runs(fixture(*speeds), "decode")["status"], status)

    def test_one_holdout_counterexample_blocks_recommendation(self):
        runs = fixture(100, 75, 102)
        runs[-1]["stats"]["ttft_ms"] = 125
        self.assertEqual(upgrade.compare_runs(runs, "decode")["status"], "personal_regressed")
        runs[-1]["output"] = "other"
        self.assertEqual(upgrade.compare_runs(runs, "decode")["status"], "output_changed")

    def test_changed_budget_rejected_before_engine_probe(self):
        trial = {"scope": {"limits": {"gpu": 3, "vram_mib": 8192}}}
        args = SimpleNamespace(gpu=3, vram_mib=4096, v2=True, flash_ahead=False)
        with patch.object(upgrade.bunny, "Session") as engine:
            with self.assertRaisesRegex(ValueError, "vram_mib"):
                upgrade.prepare(args, trial, "large", 0, {})
            engine.assert_not_called()
