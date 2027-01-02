"""Offline scoring for a long-history edit, using the actual input token IDs.

``previous_ids`` is the prior materialized token sequence, not merely the
committed transcript. For example, after prompt [1, 2] and sampled reply [3, 4],
if 4 never entered KV, use [1, 2, 3]. ``current_ids`` is the new fully encoded
prompt before its first generated token. Supply the actual IDs produced under
each round's template, never re-encode assumed equivalent message text. Both
sequences must belong to the same model, tokenizer and cache identity. Their
longest common prefix is a theoretical upper bound on reuse, not proof that
KV is still available. Concurrent sharing and other histories are out of scope.

``recomputed_tokens`` is the measured number of prompt rows evaluated to obtain
first-output logits, including new suffix rows and any repeated evaluation.
It is NOT the engine's ``history_recomputed`` counter (which measures a separate
history repair), decode work, or a value inferred from input_tokens-cached_tokens.
``cached_tokens`` counts prompt rows served by the specified previous history.
``cached_logits_available`` declares that the saved first-output distribution
for this exact current prompt length is available (e.g. a Qwen prompt hit).
It matters only for a full matching prompt. Do not infer this from the model
family, a token match, or a truncation alone. Without these logits, the final
row of a fully matching prompt must be evaluated again; that mandatory row is
not avoidable history replay.

Only completed comparisons with both counters present get measured scores.
Missing values and cancellations keep the raw observations and ID-derived
bounds, without interpreting partial execution as a completed prefill.
"""
from collections.abc import Sequence


def score_history(previous_ids: Sequence[int], current_ids: Sequence[int],
                  cached_tokens: int | None = None, recomputed_tokens: int | None = None, *,
                  cancelled: bool = False, cached_logits_available: bool = False) -> dict:
    """Return token accounting; reuse rates are fractions in [0, 1] or None.

    ``reuse_rate`` is cached rows / theoretically reusable rows; when that
    denominator is zero the rate is undefined. ``input_cache_fraction`` is
    cached rows / total input rows. ``extra_replay_tokens`` is measured prefill
    rows above the theoretical minimum, not a count of distinct old rows.
    ``history_cache_gap_tokens`` counts theoretically reusable rows not hit.
    ``required_last_row_tokens`` is the minimum evaluation of a matching
    history row to get first-output logits; it is separate from the new suffix.
    Counters must refer to a single completed request under the stated contract.
    Impossible completed counters raise ValueError; missing or cancelled records
    are not scored, even if one or both observed counters are present.
    """
    for name, ids in (('previous_ids', previous_ids), ('current_ids', current_ids)):
        if (not isinstance(ids, Sequence) or isinstance(ids, (str, bytes, bytearray)) or
                any(type(token) is not int or token < 0 for token in ids)):
            raise ValueError(f'{name} must contain nonnegative integer token IDs')
    if not current_ids:
        raise ValueError('current_ids must contain an encoded prompt')
    for name, count in (('cached_tokens', cached_tokens), ('recomputed_tokens', recomputed_tokens)):
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError(f'{name} must be a nonnegative integer or None')
    if type(cancelled) is not bool or type(cached_logits_available) is not bool:
        raise ValueError('cancelled and cached_logits_available must be booleans')

    common = 0
    for previous, current in zip(previous_ids, current_ids):
        if previous != current:
            break
        common += 1
    total = len(current_ids)
    new_suffix = total-common
    last_row = int(common == total and not cached_logits_available)
    minimum = new_suffix+last_row
    reusable = total-minimum
    if cancelled:
        status = 'cancelled'
    elif cached_tokens is None or recomputed_tokens is None:
        status = 'missing'
    else:
        status = 'complete'
    result = dict(status=status, previous_tokens=len(previous_ids), input_tokens=total,
                  common_tokens=common, new_suffix_tokens=new_suffix, required_last_row_tokens=last_row,
                  min_recomputed_tokens=minimum, reusable_tokens=reusable,
                  cached_logits_available=cached_logits_available,
                  cached_tokens=cached_tokens, recomputed_tokens=recomputed_tokens,
                  extra_replay_tokens=None, history_cache_gap_tokens=None,
                  reuse_rate=None, input_cache_fraction=None)
    if status != 'complete':
        return result
    if cached_tokens > reusable:
        raise ValueError('cached_tokens exceed the reusable prefix under the stated logits contract')
    if recomputed_tokens < total-cached_tokens:
        raise ValueError('recomputed_tokens omit uncached prompt rows')
    result.update(extra_replay_tokens=recomputed_tokens-minimum,
                  history_cache_gap_tokens=reusable-cached_tokens,
                  reuse_rate=cached_tokens/reusable if reusable else None,
                  input_cache_fraction=cached_tokens/total)
    return result
