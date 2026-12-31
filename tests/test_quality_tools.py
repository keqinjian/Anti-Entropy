"""Tool calls must be addressable in a subsequent turn."""
import json
import unittest

from tools import quality_gate as gate


class QualityTools(unittest.TestCase):
    def test_refill_requires_a_new_string_id(self):
        prompt, expected = gate.refill_case()
        name, args = expected[0]
        fn = dict(name=name, arguments=json.dumps(args))
        old = prompt['messages'][1]['tool_calls'][0]['id']
        for key, verdict in [('fresh', 'pass'), (old, 'duplicate_call'),
                             ('', 'invalid_call_id'), (None, 'invalid_call_id'), (4, 'invalid_call_id')]:
            with self.subTest(key=key):
                msg = dict(content='', tool_calls=[dict(id=key, function=fn)])
                self.assertEqual(gate.assess(dict(finish='tool_calls'), msg, prompt, expected), verdict)

    def test_parallel_calls_can_be_reordered_but_cannot_share_an_id(self):
        expected = [['read', dict(n=i)] for i in (1, 2)]
        calls = [dict(id=str(i), function=dict(name=name, arguments=json.dumps(args)))
                 for i, (name, args) in enumerate(reversed(expected))]
        msg = dict(content='', tool_calls=calls)
        for key, verdict in [('1', 'pass'), ('0', 'duplicate_call')]:
            calls[1]['id'] = key
            self.assertEqual(gate.assess(dict(finish='tool_calls'), msg, dict(tools=[]), expected), verdict)

    def test_new_truncation_is_visible_even_when_a_wrong_answer_is_unchanged(self):
        row = dict(input_sha256='prompt', output_sha256='same', ok=False, finish='tool_calls')
        base = dict(requests={'tool/refill': row}, matmul='strict', ae={}, summary=dict(passed=0))
        other = dict(base, requests={'tool/refill': dict(row, finish='length')})
        diff = gate.compare(other, base)
        self.assertEqual(diff['new_truncations'], ['tool/refill'])
        self.assertEqual(diff['lost'], [])
        self.assertEqual(diff['changed'], [])
