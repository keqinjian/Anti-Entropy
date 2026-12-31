"""Offline checks for concurrent session accounting."""
from copy import deepcopy
import unittest

from tools import session_overlap as overlap


class SessionOverlap(unittest.TestCase):
    def setUp(self):
        rows = {}
        for name, start, end, count, hit in (
            ('inspect', 0, 1000, 32000, 0), ('review', 1350, 4000, 33000, 32019),
            ('patch', 4220, 4400, 33100, 33019), ('archive', 1490, 3900, 9000, 0),
            ('lookup', 4120, 4500, 9100, 9019), ('config', 1610, 1730, 50, 0),
            ('budget', 1760, 1880, 60, 0), ('isolation', 4510, 4900, 60, 0)
        ):
            engine = dict(input_tokens=count, cached_tokens=hit, output_tokens=20, prompt_ms=90, decode_ms=10)
            rows[name] = dict(id=name, ok=True, input_sha256='budget' if name == 'isolation' else name,
                              output_sha256='answer', finish='tool_calls' if name == 'inspect' else 'stop',
                              start_ms=start, end_ms=end, first_ms=100, last_ms=end-start-10, engine=engine)
        plan = dict(matmul='strict', parallel=4, context_per_lane=40960, kv_pool_tokens=65536)
        ledgers = {key: dict(drained=True, balanced=True) for key in ('reviewer', 'release')}
        self.base = dict(plan=plan, requests=rows, options=[], ledgers=ledgers, startup_s=1)
        self.candidate = deepcopy(self.base)
        self.candidate['plan']['prefill_helper'] = dict(minimum_tokens=8192)
        for name in ('inspect', 'archive'):
            self.candidate['requests'][name]['engine']['handoff_bytes'] = 512

    def test_probe_excluded_and_transcript_required(self):
        result = overlap.analyze(self.candidate, self.base)
        self.assertEqual(result['speedup'], 1)
        self.assertEqual(result['total_ms'], 4500)
        self.assertEqual(result['review_overlap_ms']['archive'], 2410)
        self.candidate['requests']['review']['output_sha256'] = 'other'
        changed = overlap.analyze(self.candidate, self.base)
        self.assertIsNone(changed['speedup'])
        self.assertEqual(changed['transcript_mismatch'], ['review'])

    def test_require_both_histories_cold_probe_and_actual_overlap(self):
        rows = self.candidate['requests']
        rows['lookup']['engine']['cached_tokens'] -= 1
        rows['isolation']['engine']['cached_tokens'] = 59
        rows['archive']['engine']['handoff_bytes'] = 0
        rows['config'].update(start_ms=3995, end_ms=4105)
        failed = overlap.analyze(self.candidate, self.base)
        self.assertFalse(failed['comparable'])
        self.assertEqual(set(failed['failures']), {'lookup_cache', 'isolation_cache', 'archive_relay', 'config_overlap'})

    def test_history_boundary_and_checkpoint_gap_do_not_relax_scoring(self):
        rows = self.candidate['requests']
        rows['review']['engine'].update(input_tokens=33004, output_tokens=614)
        rows['patch']['engine'].update(input_tokens=33680, cached_tokens=33516,
                                       history_common_tokens=33600, history_gap_tokens=84)
        rows['lookup']['engine'].update(history_common_tokens=0, history_gap_tokens=0)
        result = overlap.analyze(self.candidate)
        self.assertEqual(result['failures'], {'patch_cache': 'missing_history'})
        self.assertEqual(result['history']['patch'], dict(previous_tokens=33617, common_tokens=33600,
                                                        cached_tokens=33516, gap_tokens=84, outside_common_tokens=17))
        for name in ('review', 'lookup'):  # Legacy ledger or no selected history.
            for field in ('common_tokens', 'gap_tokens', 'outside_common_tokens'):
                self.assertIsNone(result['history'][name][field])
