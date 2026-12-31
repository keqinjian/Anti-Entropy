"""Frozen engineering requests and strict answer accounting, without a model."""
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

from tools import quality_gate as gate


class QualityGate(unittest.TestCase):
    def test_single_shard_argument_tracks_the_whole_model_only(self):
        with TemporaryDirectory() as folder:
            parts = [Path(folder)/f'weights-{i:05}-of-00002.gguf' for i in (1, 2)]
            for i, part in enumerate(parts):
                part.write_bytes(bytes([i]))
            (Path(folder)/'other.gguf').write_bytes(b'x')
            weights = gate.weight_identities(parts[1])
            self.assertEqual([w['name'] for w in weights], [p.name for p in parts])
            parts[0].write_bytes(b'y')
            self.assertNotEqual(gate.weight_identities(parts[1]), weights)

    def test_engineering_material_includes_order_and_answers(self):
        tasks = gate.load_tasks(Namespace(suite='engineering', cases=None))
        self.assertEqual(len(tasks), 12)
        self.assertEqual(gate.digest(list(tasks.items())),
                         '8f64a91e5934dc23b8e01f1053ed24df9af2ed5443265846d3b94b1d07ec5b3f')

    def test_format_is_not_credit_and_partial_outputs_are_not_values(self):
        def answer(content, **fields):
            row = {'finish': 'stop', **fields}
            gate.grade(row, dict(content=content), {}, dict(n=0))
            return row

        value = '{"n":0}'
        fence = '```json\n' + value + '\n```'
        rows = {
            'code/pass': answer(value),
            'code/type': answer('{"n":false}'),
            'code/extra': answer('{"n":0,"x":1}'),
            'code/duplicate': answer('{"n":0,"n":0}'),
            'code/fence': answer(fence),
            'code/comment': answer('Result:\n' + fence),
            'code/limit': answer(value, finish='length'),
            'code/error': answer(value, error='stream_error'),
        }
        result = gate.outcomes(rows)
        self.assertEqual([name for name, row in rows.items() if row['ok']], ['code/pass'])
        self.assertEqual(result['groups']['code'], dict(
            passed=1, wrong_value=1, format=4, truncated=1, error=1, total=8))
        self.assertEqual(result['final_value'], dict(match=2, different=2, unavailable=4))
        self.assertEqual(result['correct_inside_fence'], ['code/fence'])
        self.assertNotIn('actual', rows['code/fence'])

    def test_mixed_precision_includes_prefix_protection(self):
        plan = dict(kv_format='mixed', kv_fp16_layers=2, kv_i8_layers=10, kv_prefix_tokens=2048)
        base = dict(plan=plan, matmul='strict', requests={}, ae={}, summary=dict(passed=0))
        other = dict(base, plan=dict(plan, kv_prefix_tokens=0))
        self.assertFalse(gate.compare(other, base)['same_numeric_contract'])
