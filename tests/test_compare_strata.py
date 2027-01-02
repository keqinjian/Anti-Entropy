"""Offline first-request GEN protocol and wire clock checks."""
import hashlib
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import compare_strata


class CompareStrata(unittest.TestCase):
    def request(self, stream, *, timestamps=None, ids=(40, 41), limit=8):
        pipe = SimpleNamespace(stdin=StringIO(), stdout=StringIO(stream))
        with patch.object(compare_strata, 'clock', side_effect=iter(
                timestamps if timestamps is not None else range(100))):
            result = compare_strata.single_request(pipe, ids, limit)
        self.assertEqual(pipe.stdin.getvalue(),
                         f'GEN {limit} temperature=0 seed=1 ' + ','.join(map(str, ids)) + '\n')
        return result

    def test_wire_clocks_exclude_done_and_internal_timings(self):
        done = 'DONE 3 2 42.125 90.2 stop 1 2 0\n'
        ids, row = self.request('INFO warmed\nT 7\nT 8\nT 9\n' + done,
                                timestamps=[10, 10.0625, 10.125, 10.25, 10.5, 10.75])
        self.assertEqual(ids, [7, 8, 9])
        self.assertEqual(row, dict(prompt_tokens=2, sampled_tokens=3, finish='stop',
                                   ttft_ms=125, prefill_tps=16, decode_tps=2000/375,
                                   accepted=1, proposed=2, request_ms=750,
                                   output_ids_sha256=hashlib.sha256(b'7,8,9').hexdigest(),
                                   done=done.strip()))

    def test_one_token_and_unresolved_clock_interval(self):
        _, row = self.request('T 7\r\nDONE 1 2 10 0 stop 0 0 0\r\n',
                              timestamps=[0, .25, 1])
        self.assertEqual((row['ttft_ms'], row['prefill_tps'], row['request_ms']), (250, 8, 1000))
        self.assertIsNone(row['decode_tps'])
        _, row = self.request('T 7\nT 8\nDONE 2 2 10 0 stop 0 0 0\n',
                              timestamps=[0, 0, 0, .25])
        self.assertEqual(row['ttft_ms'], 0)
        self.assertIsNone(row['prefill_tps'])
        self.assertIsNone(row['decode_tps'])

    def test_known_finish_aliases_keep_the_actual_sampling_count(self):
        # Length/limit may end early (e.g. the context limit). Do not pad the
        # sampled count to GEN's upper bound or relabel it as natural stop.
        for finish, limit in [('stop', 2), ('eos', 3), ('eog', 3), ('length', 2), ('limit', 4)]:
            with self.subTest(finish=finish):
                done = f'DONE 2 2 10 20 {finish} 0 0 0 extension\n'
                tokens, row = self.request('T 7\nT 8\n' + done, limit=limit)
                self.assertEqual((tokens, row['sampled_tokens'], row['finish']), ([7, 8], 2, finish))
                self.assertEqual(row['done'], done.strip())

    def test_reject_invalid_done(self):
        cases = [
            'DONE',                         # missing known fields
            'DONE 2 2 10 20 stop 0 0',       # omitted reuse count
            'DONE 2.0 2 10 20 stop 0 0 0',
            'DONE -2 2 10 20 stop 0 0 0',
            'DONE 2 -2 10 20 stop 0 0 0',
            'DONE 1 2 10 20 stop 0 0 0',     # output count contradicts T events
            'DONE 2 1 10 20 stop 0 0 0',     # prompt count contradicts GEN
            'DONE 2 2 10 20 stop 0 0 1',     # not a fresh prompt
            'DONE 2 2 10 20 stop 0 0 -1',
            'DONE 2 2 10 20 stop -1 2 0',
            'DONE 2 2 10 20 stop 0 -1 0',
            'DONE 2 2 10 20 stop 2 1 0',     # accepted > proposed
            'DONE 2 2 -10 20 stop 0 0 0',
            'DONE 2 2 0 20 stop 0 0 0',
            'DONE 2 2 1e-320 20 stop 0 0 0',  # derived rate would overflow
            'DONE 2 2 10 -20 stop 0 0 0',
            'DONE 2 2 nan 20 stop 0 0 0',
            'DONE 2 2 10 inf stop 0 0 0',
            'DONE 2 2 bad 20 stop 0 0 0',
            'DONE 2 2 10 20 error 0 0 0',
        ]
        for done in cases:
            with self.subTest(done=done), self.assertRaises(RuntimeError):
                self.request('T 7\nT 8\n' + done + '\n')
        with self.assertRaisesRegex(RuntimeError, 'sampling limit'):
            self.request('T 7\nT 8\nDONE 2 2 10 20 length 0 0 0\n', limit=1)
        with self.assertRaisesRegex(RuntimeError, 'count'):
            self.request('DONE 0 2 10 0 stop 0 0 0\n')

    def test_invalid_or_incomplete_stream(self):
        for stream in ('T\nDONE 1 2 10 20 stop 0 0 0\n',
                       'T not_an_id\nDONE 1 2 10 20 stop 0 0 0\n',
                       'T -1\nDONE 1 2 10 20 stop 0 0 0\n',
                       'T 7\nERR generation interrupted\n',
                       'T 7\n ERR generation interrupted\nDONE 1 2 10 0 stop 0 0 0\n',
                       'T 7\n',
                       'T 7',
                       'T 7\nDONE 1 2 10 20 stop 0 0 0'):
            with self.subTest(stream=stream), self.assertRaises(RuntimeError):
                self.request(stream)


if __name__ == '__main__':
    unittest.main()
