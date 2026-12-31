"""Offline checks for the two clocks in the Flash retrieval comparison."""
import hashlib
import unittest

from tools import flash_strata as audit


def sample():
    n, fingerprint = audit.FROZEN['8k']
    answer = '683421、953036、471922。依显存预算分卡。'
    metrics = dict(finish='stop', sampled_tokens=11, prompt_tokens=n, ttft_ms=1100,
                   prefill_tps=n, decode_tps=100)
    row = dict(grade=dict(natural_stop=True, tickets_in_order=True), output_ids_sha256='same',
               visible_sha256=hashlib.sha256(answer.encode()).hexdigest())
    plan = dict(stages=[dict(end=25), dict(end=48)], context_per_lane=65536,
                prefill_window=4096, kv_format='f16', matmul='strict', mtp_max=2)
    ae = dict(row, metrics=metrics, engine='AE', timing_source='CLI first sample', plan=plan)
    st = dict(row, engine='r40', timing_source='GEN to first T',
              metrics=dict(metrics, done=f'DONE 11 {n} 900 200 stop 5 10 0', decode_tps=50))
    flags = '--layer-split 25 --max-context 65536 --prefill 4096 --kv fp16 --mtp-max-t 3'
    return dict(case='8k', input_ids_sha256=fingerprint, runs=[ae, st], seed=1, temperature=0,
                commands=[[], flags.split()], protocol='First requests, AE then Strata',
                gpu_uuids=['a', 'b'], answers=[answer, answer], same_visible_output=True,
                comparison=dict(counts=[11, 11], identical=True, shared_prefix_tokens=11),
                status='measured-different-contract')


class FlashStrata(unittest.TestCase):
    def test_legacy_first_request_clocks(self):
        pair = sample()
        del pair['answers']
        result = audit.audit(pair)
        self.assertIsNone(result['answer_checks'])
        self.assertEqual([t['prompt_ms'] for t in result['timings']], [1000, 900])
        self.assertEqual([t['to_last_ms'] for t in result['timings']], [1200, 1300])
        self.assertEqual(result['ae_over_strata_time']['per_decode_token'], 0.5)

    def test_body_and_digest_checked_separately(self):
        pair = sample()
        self.assertFalse(audit.audit(pair)['failures'])
        pair['answers'][0] += '补充说明'
        pair['answers'][1] = '0' + pair['answers'][1]
        result = audit.audit(pair)
        self.assertFalse(result['answer_checks'][0]['digest_ok'])
        self.assertFalse(result['answer_checks'][1]['exact_tickets'])
        self.assertNotIn('ae_over_strata_time', result)

    def test_reject_unmatched_pair(self):
        pair = sample()
        pair.update(protocol='warm request', input_ids_sha256='changed')
        pair['runs'][1]['metrics']['done'] = 'DONE 11 8689 900 200 stop 5 10 200'
        result = audit.audit(pair)
        self.assertEqual(set(result['failures']), {'first_request', 'input', 'uncached'})
        self.assertNotIn('ae_over_strata_time', result)
