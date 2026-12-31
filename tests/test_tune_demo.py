import json
import unittest
from pathlib import Path

from tools import tune_demo as demo

ROOT = Path(__file__).resolve().parents[1]


def example(name):
    return json.loads((ROOT / "examples" / (name + ".json")).read_bytes())


class ProposalTest(unittest.TestCase):
    def test_autonomous_suggestion_needs_no_agent(self):
        proposal = demo.suggest()
        winner = demo.plan(proposal)["ranked"][0]
        self.assertEqual((winner["format"], winner["borrow_mib"]), ("bf16-index", 512))
        self.assertEqual(set(demo.FORMATS), set(
            demo.SPACE["items"]["properties"]["format"]["enum"]))

    def test_residency_changes_the_winner(self):
        result = demo.plan(example("borrow"))
        self.assertEqual(result["decision"], "PROPOSE_ONLY")
        rows = result["ranked"]
        self.assertEqual([r["estimated_us"] for r in rows], [38400, 45000, 165000, 165000])
        self.assertEqual(rows[0]["format"], "bf16-index")
        self.assertEqual(rows[0]["misses"], 5)
        self.assertEqual(rows[-1]["misses"], 20)

    def test_lease_cannot_consume_reserved_scratch(self):
        with self.assertRaisesRegex(demo.Rejected, "PREFILL_RESERVE"):
            demo.plan(example("too-large"))

    def test_proposal_cannot_change_authority(self):
        for field, value in [("snapshot", "old-host"), ("base_revision", 6),
                             ("may_activate", True), ("trial_seconds", 91),
                             ("numeric_contract", "lossy"), ("trial_seconds", True)]:
            with self.subTest(field=field), self.assertRaises(demo.Rejected):
                demo.plan({**example("borrow"), field: value})

    def test_reject_ambiguous_input(self):
        with self.assertRaisesRegex(demo.Rejected, "DUPLICATE_FIELD"):
            json.loads('{"borrow_mib":64,"borrow_mib":0}', object_pairs_hook=demo.unique_fields)
        item = {"format": "raw", "borrow_mib": 64}
        for items in [[item, item], [dict(item, command="test")], [dict(item, borrow_mib=1)]]:
            with self.assertRaises(demo.Rejected):
                demo.plan({**example("borrow"), "candidates": items})
