"""Synthetic token accounting only: no model, service, or device."""
from itertools import product
import unittest

from tools.history_edit_score import score_history


class HistoryEditScore(unittest.TestCase):
    def test_truncation_requires_last_row_without_logits(self):
        result = score_history([10, 20, 30, 40], [10, 20, 30], 2, 1)
        self.assertEqual((result['common_tokens'], result['new_suffix_tokens'],
                          result['required_last_row_tokens'], result['min_recomputed_tokens']), (3, 0, 1, 1))
        self.assertEqual((result['extra_replay_tokens'], result['history_cache_gap_tokens'],
                          result['reuse_rate'], result['input_cache_fraction']), (0, 0, 1, 2/3))

    def test_end_insertion_and_repeated_fragment(self):
        result = score_history([1, 2, 3], [1, 2, 3, 2, 3], 3, 2)
        self.assertEqual((result['common_tokens'], result['min_recomputed_tokens'],
                          result['extra_replay_tokens'], result['reuse_rate']), (3, 2, 0, 1))
        repeated = score_history([1, 2, 1, 2, 8], [1, 2, 9, 1, 2, 8], 1, 6)
        self.assertEqual((repeated['common_tokens'], repeated['new_suffix_tokens'],
                          repeated['min_recomputed_tokens'], repeated['extra_replay_tokens'],
                          repeated['history_cache_gap_tokens'], repeated['reuse_rate']), (2, 4, 4, 2, 1, .5))

    def test_exact_input_with_and_without_saved_first_logits(self):
        ids = [7, 8, 9]
        row = score_history(ids, ids, 2, 1)
        self.assertEqual((row['common_tokens'], row['required_last_row_tokens'],
                          row['min_recomputed_tokens'], row['extra_replay_tokens']), (3, 1, 1, 0))
        hit = score_history(ids, ids, 3, 0, cached_logits_available=True)
        self.assertEqual((hit['required_last_row_tokens'], hit['min_recomputed_tokens'],
                          hit['reuse_rate'], hit['input_cache_fraction']), (0, 0, 1, 1))
        with self.assertRaises(ValueError):
            score_history(ids, ids, 3, 0)

    def test_no_matching_prefix_and_undefined_reuse_rate(self):
        # A different template may prepend a different ID even for the same text.
        result = score_history([10, 1, 2], [11, 1, 2], 0, 3)
        self.assertEqual((result['common_tokens'], result['min_recomputed_tokens'],
                          result['extra_replay_tokens'], result['reuse_rate'], result['input_cache_fraction']),
                         (0, 3, 0, None, 0))
        single = score_history([5], [5], 0, 1)
        self.assertEqual((single['required_last_row_tokens'], single['reusable_tokens'], single['reuse_rate']),
                         (1, 0, None))
        cold = score_history([], [5], 0, 1)
        self.assertEqual((cold['common_tokens'], cold['min_recomputed_tokens']), (0, 1))

    def test_missing_and_cancelled_are_not_completed_measurements(self):
        old, new = [1, 2, 3], [1, 2, 4]
        for cache, recompute, cancelled, status in (
                (None, 2, False, 'missing'), (1, None, False, 'missing'), (None, None, False, 'missing'),
                (5, None, False, 'missing'),
                (0, 0, True, 'cancelled'), (2, 1, True, 'cancelled'), (5, None, True, 'cancelled')):
            with self.subTest(cache=cache, recompute=recompute, cancelled=cancelled):
                row = score_history(old, new, cache, recompute, cancelled=cancelled)
                self.assertEqual((row['status'], row['common_tokens'], row['min_recomputed_tokens'],
                                  row['cached_tokens'], row['recomputed_tokens']), (status, 2, 1, cache, recompute))
                for key in ('extra_replay_tokens', 'history_cache_gap_tokens', 'reuse_rate', 'input_cache_fraction'):
                    self.assertIsNone(row[key])

    def test_complete_telemetry_must_be_consistent(self):
        for cache, recompute in ((3, 1), (1, 1), (False, 2), (1, -1), (1, 1.5)):
            with self.subTest(cache=cache, recompute=recompute), self.assertRaises(ValueError):
                score_history([1, 2, 3], [1, 2, 4], cache, recompute)
        for old, new in (([1, -2], [1]), ([True], [1]), ([1], []), ([1], [1.0]),
                         ({1: 2}, [1]), ([1], b"1"), (iter([1]), [1])):
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                score_history(old, new, 0, 0)

    def test_exhaustive_small_prefixes_against_slice_oracle(self):
        sequences = [ids for size in range(4) for ids in product(range(2), repeat=size)]
        for old, new in product(sequences, sequences[1:]):
            common = max(i for i in range(min(len(old), len(new))+1) if old[:i] == new[:i])
            for logits in (False, True):
                reusable = min(common, len(new) if logits else len(new)-1)
                for cached in range(reusable+1):
                    row = score_history(old, new, cached, len(new)-cached,
                                        cached_logits_available=logits)
                    self.assertEqual((row['common_tokens'], row['min_recomputed_tokens'],
                                      row['extra_replay_tokens'], row['history_cache_gap_tokens']),
                                     (common, len(new)-reusable, reusable-cached, reusable-cached))

    def test_long_history_middle_edit_uses_only_shared_prefix(self):
        old = list(range(65536))
        new = old.copy()
        new[32768] = 0
        row = score_history(old, new, 32000, 34000)
        self.assertEqual((row['common_tokens'], row['min_recomputed_tokens'], row['extra_replay_tokens'],
                          row['history_cache_gap_tokens']), (32768, 32768, 1232, 768))
        self.assertEqual(old[32768], 32768)
        self.assertEqual(new[32768], 0)


if __name__ == '__main__':
    unittest.main()
