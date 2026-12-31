import json
import tempfile
import unittest
from pathlib import Path

from tools import bunny, bunny_recipe as recipe


class RecipeTest(unittest.TestCase):
    def test_local_proposal_has_no_control_over_owner_settings(self):
        plan = {"bunny_capabilities": dict(lookup=[0, 7], mtp=["auto"], window=[512, 4096])}
        data = dict(context="here", format=recipe.FORMAT,
                    candidates=[dict(window=4096, lookup=0), dict(lookup=0, window=4096)])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"proposal.json"

            def read(**changes):
                path.write_text(json.dumps(data | changes))
                return recipe.propose(plan, "decode", path, "here")

            self.assertEqual(read(), ["v2:lookup=0,window=4096"])
            with self.assertRaisesRegex(ValueError, "STALE_CONTEXT"):
                read(context="earlier")
            for bad in [dict(lookup=False), dict(mtp=2), dict(window=1024), dict(matmul="boost"),
                        dict(gpu=2), dict(command="run"), {}]:
                with self.assertRaises(ValueError):
                    read(candidates=[bad])
            path.write_text('{"lookup":0,"lookup":7}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                recipe.propose(plan, "decode", path, "here")

    def test_flash_host_tier_needs_streamed_experts(self):
        plan = dict(model_id="qwen3.8-flash-next-q8g", prefill_window=2048, parallel=1,
                    codec_policy="baseline", bunny_capabilities=dict(codec=["baseline", "phase"]))
        self.assertEqual(recipe.propose(plan, "ttft", None, ""), [])
        plan.update(max_expert_h2d_per_step=4096)
        self.assertEqual(recipe.propose(plan, "ttft", None, ""), ["v2:codec=phase"])

    def test_first_dual_trial_pairs_fixed_draft_on_each_link(self):
        actions = dict(codec=["baseline", "mapped", "adaptive"], lookup=[0, 7], mtp=["0", "2"],
                       cpu_experts=[1, 4], stream_owner=[1, 2], window=[512, 1024, 4096], split=range(1, 40))
        stages = [dict(gpu=0, begin=0, end=18, bytes=8, cold_bytes=4),
                  dict(gpu=1, begin=18, end=40, bytes=16)]
        plan = dict(bunny_capabilities=actions, parallel=1, matmul="strict", stages=stages, prefill_window=1024,
                    lookup_max=0, max_expert_h2d_per_step=1, codec_policy="baseline", mapped_expert_bytes=0)
        names = recipe.propose(plan, "complete", None, "")
        pair = ["v2:codec=mapped,cpu_experts=4,lookup=0,mtp=2,stream_owner=",
                "v2:codec=mapped,lookup=0,mtp=2,stream_owner="]
        self.assertEqual(names[:4], [prefix + owner for owner in ("2", "1") for prefix in pair])
        self.assertLessEqual(len(names), recipe.MAX_CANDIDATES)
        self.assertIn("mtp=0", recipe.propose(plan, "prefill", None, "")[0])
        for changes in (dict(parallel=2), dict(matmul="boost"), dict(stages=stages[:1]),
                        dict(bunny_capabilities=dict(actions, mtp=["0", "1"])),
                        dict(stages=[dict(s, cold_bytes=0) for s in stages])):
            self.assertFalse(any("mtp=2" in n for n in recipe.propose(plan | changes, "decode", None, "")))

    def test_phase_keeps_smaller_cpu_control_and_respects_new_limits(self):
        actions = dict(codec=["baseline", "phase"], cpu_experts=[1, 2, 4, 8], sgemm=["on"],
                       window=[1024, 2048, 3072, 4096, 6144, 8192])
        plan = dict(prefill_window=1024, parallel=1, codec_policy="baseline", max_expert_h2d_per_step=1,
                    stages=[dict(gpu=0, cold_bytes=1)], bunny_capabilities=actions)
        names = recipe.propose(plan, "complete", None, "")
        self.assertIn("v2:codec=phase,cpu_experts=4,sgemm=on,window=2048", names)
        self.assertIn("v2:codec=phase,cpu_experts=8,sgemm=on,window=3072", names)
        for width in (4096, 6144, 8192):
            self.assertIn(f"v2:codec=phase,cpu_experts=4,sgemm=on,window={width}", names)
        self.assertLessEqual(len(names), recipe.MAX_CANDIDATES)
        self.assertEqual(sum("cpu_experts=8" in n for n in names), 1)
        for limits in (dict(window=[1024, 2048]), dict(cpu_experts=[1, 4]), dict(mtp=["1"])):
            older = dict(plan, bunny_capabilities=actions | limits)
            self.assertFalse(any("cpu_experts=8" in n for n in recipe.propose(older, "complete", None, "")))

    def test_tune_the_bottleneck_and_check_the_resolved_plan(self):
        plan = dict(prefill_window=1024, parallel=1, codec_policy="baseline", matmul="strict",
                    bunny_capabilities=dict(codec=["mapped"], window=[512, 4096], cache=["auto"]))
        self.assertEqual(recipe.propose(plan, "ttft", None, "")[0], "v2:cache=auto,window=4096")
        plan.update(max_expert_h2d_per_step=4096, lookup_max=0)
        self.assertEqual(recipe.propose(plan, "decode", None, "")[0], "v2:codec=mapped")
        plan["bunny_capabilities"].update(cpu_experts=[1, 2, 4], lookup=[0, 7], mtp=["0", "1"])
        self.assertEqual(recipe.propose(plan, "ttft", None, "")[:2],
                         ["v2:codec=mapped,cpu_experts=4,lookup=0,mtp=0", "v2:codec=mapped"])
        self.assertEqual(recipe.equivalence(plan), recipe.equivalence(dict(plan, bunny_recipe={"window": 1024})))
        self.assertNotEqual(recipe.equivalence(plan), recipe.equivalence(dict(plan, matmul="guarded")))

    def test_half_finished_trial_has_no_claim_to_the_output(self):
        ref = dict(profile="v2", input="same", output="answer", stats=dict(sampled_tokens=20, finish="stop"))
        failure = dict(profile="v2:window=512", input="same", stats={}, failures={"fresh": "stream_error"})
        result = bunny.compare(ref, failure, "complete")
        self.assertFalse(result["matched"])
        self.assertEqual(result["score"], 0)
        self.assertEqual(result["failures"][failure["profile"]], failure["failures"])
