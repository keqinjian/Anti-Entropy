"""Offline grading and timing checks, no engine required."""
import unittest

from tools import free_text


class FreeTextTests(unittest.TestCase):
    def test_expression_variants(self):
        for expr in ("(items + capacity - 1) // capacity + 1", "-(-items // capacity) + 1",
                     "items // capacity + (items % capacity != 0) + 1",
                     "items // capacity + (2 if items % capacity else 1)"):
            self.assertTrue(all(free_text.code_checks(expr).values()), expr)
        wrapped = free_text.code_checks("\x60(items - 1) // capacity + 1\x60\n\nExplanation")
        self.assertFalse(wrapped["expression_only"])
        self.assertFalse(wrapped["9/3"])
        self.assertFalse(all(free_text.code_checks("round(items / capacity) + 1").values()))

    def test_full_group_requires_sustained_prose(self):
        a = dict(natural=True, prose=True, checks={"anchor": True}, repeated=False,
                 usage={"completion_tokens": 601}, first=1, last=7, decode_tps=100)
        b = dict(a, last=4, decode_tps=200)
        self.assertAlmostEqual(free_text.summarize([a, b], True)["weighted_decode"], 1200 / 9)
        for change in (dict(natural=False), dict(usage={"completion_tokens": 599}),
                       dict(prose=False), dict(repeated=True), dict(decode_tps=None)):
            summary = free_text.summarize([a, dict(b, **change)], True)
            self.assertIsNone(summary["weighted_decode"])
            self.assertEqual(summary["partial_decode"], 100)
