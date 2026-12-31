"""Build public benchmark inputs without a checkout, weights or an inference server."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1]/'tools'), *sys.path]):
    import context_run
    import flash_service
    import kv_workflow
    import prefill_workloads
    import qwen_holdout as holdout
    import workload_source


class PortableWorkloads(unittest.TestCase):
    @patch('subprocess.check_output', side_effect=AssertionError('unexpected Git call'))
    def test_local_sources(self, _):
        self.assertIn('const unsigned id=1234+i*997;', flash_service.prompt())
        self.assertIn('471922', flash_service.preemption_prompt())
        self.assertGreater(sum(map(len, context_run.repository())), 1_000_000)
        self.assertEqual(len(kv_workflow.tasks(long=True)), 3)
        self.assertEqual(tuple(k for k, _, _ in prefill_workloads.fixtures()), prefill_workloads.TASKS)
        self.assertEqual(len(list(holdout.questions())), 14)

    def test_no_history_does_not_search_parent_checkout(self):
        with TemporaryDirectory() as path, patch.object(workload_source, 'ROOT', Path(path)):
            with self.assertRaisesRegex(argparse.ArgumentTypeError, 'Git checkout'):
                workload_source.revision('f690ce3')

    def test_kv_diagnostics_do_not_change_credit_or_store_generated_fields(self):
        row = {'finish': 'stop'}
        kv_workflow.grade(row, {'content': '{"a":false,"b":1,"private":3}'}, {}, dict(a=0, b=2, c=3))
        self.assertEqual(row['field_errors'], dict(a='type', b='value', c='missing'))
        self.assertEqual(row['extra_field_count'], 1)
        self.assertNotIn('private', str(row))
        self.assertEqual((row['grade'], row['fields_correct']), ('wrong_answer', 0))

    def test_old_baseline_with_changed_prompt_stops_before_launch(self):
        with TemporaryDirectory() as root, patch.object(prefill_workloads, 'launch') as launch:
            baseline = Path(root)/'baseline.json'
            baseline.write_text(json.dumps({'requests': {'cold': {'input_sha256': 'old'}}}))
            args = argparse.Namespace(ae=baseline, weights=baseline, baseline=baseline, source_rev=None,
                                      holdout_rev=None, window=4096, matmul='strict', mtp='2', sample_top_k=None)
            with self.assertRaisesRegex(ValueError, 'baseline input differs'):
                prefill_workloads.run(args)
            launch.assert_not_called()

    def test_new_material_cannot_reuse_old_replays(self):
        def tokenize(command, check):
            # Supply lengths only, without invoking the native tokenizer.
            for line in command[-2].read_text().splitlines():
                name, limit = line.split()
                size = 15000 if limit == '1' or name.endswith('manual') else 1024
                (command[-1] / (name + '.ids')).write_bytes(b'1 ' * size)

        def freeze(path):
            holdout.prepare(argparse.Namespace(data=path, source_rev=None, tokenizer=None, weights=None))
            manifest = holdout.read_json(path/'manifest.json')
            self.assertEqual(manifest['source'], 'local')
            self.assertEqual(len(manifest['documents']), 15)
            return set(holdout.read_json(path/'tasks.json')), set(holdout.read_json(path/'targets.json'))

        with TemporaryDirectory() as root, patch('subprocess.run', tokenize), patch('builtins.print'):
            tasks, probes = freeze(Path(root)/'first')
            self.assertEqual((len(tasks), len(probes)), (14, 93))
            read = holdout.source
            with patch.object(holdout, 'source', lambda path, rev: read(path, rev) + '\n'):
                other, changed = freeze(Path(root)/'second')
            self.assertTrue(tasks.isdisjoint(other))
            self.assertTrue(probes.isdisjoint(changed))
