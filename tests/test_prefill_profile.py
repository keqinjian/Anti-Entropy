"""Token identity across local profiling and engine comparisons."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import compare_engines, prefill_profile


class PrefillProfile(unittest.TestCase):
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
