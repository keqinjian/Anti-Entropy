"""Token identity across local profiling and engine comparisons."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import compare_engines, local_service, prefill_profile


class PrefillProfile(unittest.TestCase):
    def test_comparison_keeps_the_parent_gpu_filter_and_omits_uuid(self):
        args = SimpleNamespace(gpu=1, cores=4, ae='ae')
        inventory = dict(devices=[dict(name='test', pci='01:00', uuid='private')])
        with (patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '3,0'}, clear=True),
              patch.object(compare_engines, 'check_benchmark_host'),
              patch.object(compare_engines.shutil, 'which', return_value=None),
              patch.object(compare_engines.subprocess, 'check_output', return_value=json.dumps(inventory))):
            env, host, pci = compare_engines.comparison_device(args)
            self.assertEqual((env['CUDA_DEVICE_ORDER'], env['CUDA_VISIBLE_DEVICES']), ('FASTEST_FIRST', '0'))
            self.assertIsNone(pci)
            self.assertNotIn('uuid', host['devices'][0])
            os.environ['CUDA_VISIBLE_DEVICES'] = '3'
            with self.assertRaises(ValueError):
                compare_engines.comparison_device(args)

    def test_reports_keep_only_numeric_device_filters(self):
        env = {"CUDA_VISIBLE_DEVICES": "3,0,GPU-example,MIG-example/1/0"}
        self.assertEqual(local_service.report_mask(env), "3,0,<device>,<device>")
        with patch.dict(os.environ, env):
            self.assertEqual(local_service.visible_ids([2]), ["GPU-example"])

    def test_trace_ids_match_engine_protocol_and_keep_legacy_digest(self):
        ids = [101, 0, 248046, 7]*8
        events = ''.join(f'ae.layer.us,0,0,32,{i}' + ',1'*10 + '\n' for i in range(40))
        with TemporaryDirectory() as tmp:
            trace = Path(tmp)/'case.stats'
            trace.write_text(json.dumps(dict(input_ids=ids))+'\n'+events, encoding='utf8')
            row = prefill_profile.profile(trace, window=32)
            self.assertEqual(row['input_ids_sha256'], compare_engines.sha(b'101,0,248046,7,'*7 + b'101,0,248046,7'))
            self.assertEqual(row['input_sha256'], compare_engines.sha(json.dumps(ids).encode()))
            self.assertNotIn('input_ids', row)
            other = Path(tmp)/'other.stats'
            other.write_text(json.dumps(dict(input_ids=ids[::-1]))+'\n'+events, encoding='utf8')
            result = prefill_profile.profile(trace, other, window=32)
            self.assertFalse(result['baseline']['same_input'])
            self.assertNotIn('delta_ms', result['first']['devices']['0'])
            self.assertNotIn('layer_delta_us', result)
            paired = prefill_profile.profile(trace, trace, window=32)['layer_delta_us']
            self.assertEqual([r['layer'] for r in paired], list(range(40)))
            self.assertTrue(all(r['gate_up'] == 0 for r in paired))
