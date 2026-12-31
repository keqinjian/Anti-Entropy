from unittest import TestCase

from tools.review_facts import aggregate, audit


CI = """FAIL test_00 input_tokens=10 cached_tokens=4 prompt_ms=200 got=50 expected=30
PASS test_01 input_tokens=10 cached_tokens=0 prompt_ms=200 got=50 expected=50
FAIL test_02 input_tokens=20 cached_tokens=4 prompt_ms=200 got=100 expected=80"""


class ReviewFacts(TestCase):
    def test_explicit_counts_and_missing_claim(self):
        variants = ['共三条，1 个 PASS、2 个 FAIL。', '**1 条失败、2 条通过**',
                    'FAIL test_00 的正确速度是 30 tok/s。']
        cases = {i: audit(CI, answer) for i, answer in enumerate(variants)}
        self.assertEqual(cases[0]['verdict'], 'match')
        self.assertEqual(cases[1]['verdict'], 'mismatch')
        self.assertEqual(aggregate(cases)['counts'], dict(match=1, mismatch=1, omitted=1))

    def test_label_first_counts(self):
        self.assertEqual(audit(CI, '共 3 条用例，通过 1 条，失败 2 条。')['verdict'], 'match')
        self.assertEqual(audit(CI, 'FAIL: 1 / PASS: 2')['verdict'], 'mismatch')
        self.assertEqual(audit(CI, 'BYPASS 1，FAIL 2')['verdict'], 'omitted')
        self.assertEqual(audit(CI, '通过 1.5，失败 2.5')['verdict'], 'omitted')

    def test_conflicting_counts(self):
        claim = '2 条失败、1 条通过。1 条失败、2 条通过。'
        self.assertEqual(audit(CI, claim)['verdict'], 'mismatch')

    def test_embedded_latin_and_markdown(self):
        self.assertEqual(audit(CI, '2个`FAIL`和1个`PASS`。')['verdict'], 'match')
        self.assertEqual(audit(CI, '2 FAIL、1 PASSING')['verdict'], 'omitted')
