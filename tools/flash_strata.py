"""Audit first-request Flash 8k/37k pair.json files offline.

python tools/flash_strata.py out/m5bd/strata
Rates describe each natural answer, including any stop token in the trace.
AE times prefill start to first sample, Strata times GEN to first T. Neither
measures client-visible text. Null answer_checks means legacy grades only.
Read the local answers to judge the explanation. A zero exit status means
the records passed the checks, irrespective of which engine was faster.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re


# Token ID digests of the frozen tests/flash_prompts.py retrieval fixtures.
FROZEN = {
    '8k': (8689, '16b9106dd40f098f3fe3ded5c65af77de7628026bf26a7c2f4937c481afa5f4e'),
    '37k': (37538, 'e8a7b7bf97b3151c4c615c209c784f6f551b81873e0d481240e564673db6f1d8'),
}
TICKETS = ['683421', '953036', '471922']


def answer_check(text, row):
    tail = text.partition(TICKETS[-1])[2]
    return dict(digest_ok=hashlib.sha256(text.encode()).hexdigest() == row['visible_sha256'],
                exact_tickets=re.findall(r'\d{6,}', text) == TICKETS,
                explanation_han=len(re.findall(r'[\u3400-\u9fff]', tail)))


def timing(m, prompt_ms):
    first, count, rate = m['ttft_ms'], m['sampled_tokens'], m['decode_tps']
    if count < 2 or not all(x and math.isfinite(x) and x > 0 for x in (first, prompt_ms, rate)):
        raise ValueError('unmeasurable prompt or decode')
    decode_ms = (count - 1) * 1000 / rate
    return dict(sampled_tokens=count, prompt_ms=prompt_ms, first_ms=first,
                prompt_tps=1000 * m['prompt_tokens'] / prompt_ms,
                input_to_first_tps=1000 * m['prompt_tokens'] / first,
                decode_tps=rate, decode_ms=decode_ms, to_last_ms=first + decode_ms)


def audit(report):
    if report['status'] != 'measured-different-contract':
        return dict(failures=[report.get('error', report['status'])])
    ae, st = rows = report['runs']
    plan, comp = ae['plan'], report['comparison']
    a, b = ae['metrics'], st['metrics']
    done = b['done'].split()
    count, digest = FROZEN[report['case']]
    cmd = report['commands'][1]

    def flag(name, default=None):
        return cmd[cmd.index(name)+1] if name in cmd else default

    # Strata's stored prefill_tps divides by GEN-to-first-T. DONE fields
    # 3 and 8 give its internal prompt milliseconds and reused tokens.
    times = [timing(a, 1000 * a['prompt_tokens'] / a['prefill_tps']), timing(b, float(done[3]))]
    visible = ae['visible_sha256'] == st['visible_sha256']
    identical = ae['output_ids_sha256'] == st['output_ids_sha256']
    checks = {
        'first_request': report['protocol'].startswith('First requests,') and
                         [r['timing_source'] for r in rows] == ['CLI first sample', 'GEN to first T'],
        'input': digest == report['input_ids_sha256'] and count == a['prompt_tokens'] == b['prompt_tokens'],
        'uncached': not a.get('cached_tokens') and done[8] == '0',
        'done': done[:3] == ['DONE', str(b['sampled_tokens']), str(count)] and done[5] == b['finish'],
        'sampling': report['temperature'] == 0 and report['seed'] == 1,
        'layout': [s['end'] for s in plan['stages']] == [int(flag('--layer-split')), 48] and
                  plan['prefill_window'] == int(flag('--prefill')) and plan['context_per_lane'] == int(flag('--max-context')),
        'kv': plan['kv_format'] == flag('--kv', '').replace('fp', 'f'),
        'draft_depth': plan['mtp_max'] == int(flag('--mtp-max-t', 1)) - 1,
        'completion': all(r['metrics']['finish'] == 'stop' and r['grade']['natural_stop']
                          and r['grade']['tickets_in_order'] for r in rows),
        'output': comp['counts'] == [a['sampled_tokens'], b['sampled_tokens']] and
                  identical == comp['identical'] and visible == report['same_visible_output'] and
                  0 <= comp['shared_prefix_tokens'] <= min(comp['counts']) and
                  identical == (comp['shared_prefix_tokens'] == max(comp['counts'])),
    }
    answers = None
    if 'answers' in report:
        answers = [answer_check(text, row) for text, row in zip(report['answers'], rows, strict=True)]
        checks['answers'] = all(c['digest_ok'] and c['exact_tickets'] and c['explanation_han'] for c in answers)
    failures = [name for name, ok in checks.items() if not ok]
    result = dict(case=report['case'], protocol=report['protocol'], gpu_uuids=report['gpu_uuids'],
                  engines=[r['engine'] for r in rows], prompt_tokens=count,
                  split=plan['stages'][0]['end'], matmul=plan['matmul'], mtp=plan['mtp_max'],
                  same_text=visible, same_ids=identical, shared_prefix=comp['shared_prefix_tokens'],
                  answer_checks=answers, failures=failures,
                  timings=[{k: round(v, 3) for k, v in row.items()} for row in times])
    if not failures:
        # Lower is better for all ratios. Preserve separate axes for different-length answers.
        left, right = times
        result['ae_over_strata_time'] = {k: round(left[k] / right[k], 5)
                                         for k in ('prompt_ms', 'first_ms', 'to_last_ms')}
        result['ae_over_strata_time']['per_decode_token'] = round(right['decode_tps'] / left['decode_tps'], 5)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path, help='pair.json or a directory of saved pairs')
    args = parser.parse_args()
    files = sorted({p for src in args.paths for p in (src.rglob('pair.json') if src.is_dir() else [src])})
    if not files:
        parser.error('no pair.json found')
    pairs = {}
    for path in files:
        try:
            pairs[str(path)] = audit(json.loads(path.read_bytes()))
        except (ValueError, TypeError, IndexError, KeyError, ZeroDivisionError) as exc:
            pairs[str(path)] = dict(failures=[f'invalid pair: {exc}'])
    print(json.dumps(pairs, indent=2, allow_nan=False))
    return 2 if any(p['failures'] for p in pairs.values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
