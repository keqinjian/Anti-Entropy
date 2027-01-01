"""Offline round trip through the public payload and local tuning prior."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import bunny_transfer, community_advice, observation, share_experiment as share, studio_community


def trial(factor=0.8):
    base = dict(model_id="qwen4-35b-a3b", parallel=1, matmul="guarded", prefill_window=1024)
    plans = {"v2": base, "private-plan": dict(base, bunny_recipe={"window": 2048})}
    scope = dict(format="bunny-service-v2", workload="http-followup-v2", device=dict(sm=89, pci="private-pci"))
    runs = []
    for name, scale in (("v2", 1), ("private-plan", factor)):
        turns = [dict(input_tokens=n, cached_tokens=c, output_tokens=20, reason="stop", answer="private-text",
                      prompt_ms=200*scale, first_ms=202*scale, decode_ms=90*scale, total_ms=300*scale)
                 for n, c in [(2048, 0), (2560, 2067)]]
        runs.append(dict(profile=name, case=0, plan=plans[name], turns=turns, input="private-in", output="private-out"))
    return dict(scope=scope, baseline=dict(profile="v2"), plans=plans, goal="complete", runs=runs,
                decision=dict(screening={"private-plan": dict(matched=True, score=12345)}))


class Experiments(unittest.TestCase):
    def test_initial_layout_transfers_only_the_measured_change(self):
        local = trial()
        name = "v2:cache=auto,codec=phase,window=4096"
        start = dict(cache="auto", codec="phase", window=4096)
        local["baseline"]["profile"] = local["runs"][0]["profile"] = name
        plans = local["plans"]
        plans[name] = plans.pop("v2")
        plans[name].update(bunny_recipe=start, prefill_window=4096, mtp_max=2, adaptive_mtp=True, lookup_max=7)
        plans["private-plan"].update(bunny_recipe=dict(start, lookup=7, mtp="2"), prefill_window=4096, mtp_max=2)
        report, = share.paired(local)
        self.assertEqual(report["action"], {"mtp": "2"})
        doc = community_advice.prior([report])
        self.assertEqual(set(bunny_transfer.hints(local, doc)), {"private-plan"})
        self.assertFalse(bunny_transfer._context(local, bunny_transfer.PREVIOUS))
        with patch.dict(local["baseline"], revision=1):
            self.assertFalse(list(share.paired(local)))
        del plans["private-plan"]["bunny_recipe"]["codec"]
        self.assertFalse(list(share.paired(local)))

    def test_pair_is_one_vote_and_never_a_recipe(self):
        local = trial()
        report, = share.paired(local)
        self.assertNotIn("private", share.issue(report))
        self.assertEqual(observation.metrics(report), dict(base_ms=600, candidate_ms=480, saved_pct=20))
        doc = community_advice.prior([report, report])
        hint = bunny_transfer.hints(local, doc)["private-plan"]
        self.assertEqual(hint["support"], 1)
        self.assertGreater(hint["bias"], 0)
        local["plans"]["v2"]["matmul"] = "strict"
        local["plans"]["private-plan"]["matmul"] = "strict"
        self.assertFalse(bunny_transfer.hints(local, doc))
        loss, = share.paired(trial(1.2))
        self.assertEqual(community_advice.prior([loss, report])["rows"][0]["tie"], 1)
        for field in ("input", "output"):
            bad = trial()
            bad["runs"][1][field] = "other"
            self.assertEqual(list(share.paired(bad)), [])
        bad = trial()
        bad["runs"][1]["turns"][1]["cached_tokens"] += 1
        self.assertEqual(list(share.paired(bad)), [])

    def test_opt_in_cache_only(self):
        report, = share.paired(trial())
        row = dict(id=observation.digest(report), report=report, metrics=observation.metrics(report))
        data = json.dumps(dict(format=studio_community.FORMAT, records=[row])).encode()
        with tempfile.TemporaryDirectory() as folder, patch.object(studio_community, "_download", return_value=data):
            store = studio_community.Community(Path(folder))
            self.assertIsNone(store.prior())
            store.update(True)
            modified = store.path.stat().st_mtime
            prior = community_advice.prior([report])
            for age, expected in [(-0.001, prior), (-2, None), (30*86400, prior), (30*86400 + 1, None)]:
                with self.subTest(age=age), patch.object(studio_community, "time", return_value=modified + age):
                    self.assertEqual(store.prior(), expected)
            store.update(False)
            self.assertIsNone(store.prior())

    def test_operator_requires_same_shape_exact_samples(self):
        records = [dict(layer=3, op="q8", m=8192, n=2048, k=2048, graph=0, retained=1, scratch=128,
                        candidate=i, exact=1, us_1=i, us_2=i + .1, us_3=i - .1) for i in (1, 5)]
        d = dict(schema="ae.opbench.bunny/1", binding="bunny-ops-v1/sm89/private", rounds=3, layers=[3, 6],
                 capture="weight-slice-v1", contracts=observation.OP_CONTRACTS,
                 runs=[dict(records=[*records, dict(records[1], layer=6, m=12288),
                                     dict(op="iq-q5", candidate=1)])])
        report, = share.operators(d)
        self.assertEqual(observation.metrics(report)["saved_pct"], 80)
        self.assertNotIn("private", share.issue(report))
        self.assertIsNone(community_advice.prior([report]))
        with self.assertRaises(ValueError):
            observation.validate(dict(report, graph=0))
        records[0]["exact"] = 0
        self.assertFalse(list(share.operators(d)))
