"""Compare causal draft policies on several different generation workloads."""
import argparse
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from .local_service import launch
    from .throughput_service import prompt as story
else:
    from local_service import launch
    from throughput_service import prompt as story


def workloads():
    yield 'code', 0, (
        "Write a working Python event scheduler with cancellation, deadlines and priorities. "
        "Explain the invariants, then provide a complete implementation and tests with a fake clock.")
    yield 'zh', 0, story(0)
    yield 'analysis', 0.7, (
        '从读者的角度，写一篇关于编译器如何消除冗余计算的技术长文。'
        '用三段具体的代码逐步解释原理，最后对照各自约束。')
    yield 'data', 0, (
        "Give me a JSON array with exactly 100 distinct imaginary train stations. "
        'Use objects like {"id":1,"name":"Maple","lines":["A","B"]}. Output only valid JSON.')
    yield 'math', 0.7, (
        '请给出至少三种方法求计算机图形中的相交线段，逐一分析边界情况和数值误差，'
        '用具体数字展示浮点运算可能出现的问题。')
    yield 'language', 0.85, (
        "Write a long Japanese folk tale about foxes and a clock with a broken hand. Answer in Japanese.")


def draft_rounds(row):
    """Summarize observed native draft buckets, not inferred verification widths.

    DraftCost times include the recorded draft/target/settle loop. Trimmed
    candidates are unverified, not rejected. Rejected counts include the
    remaining suffix after the first mismatch, not individual verdicts.
    Fixed, terminal, and alternate paths may lack bucket observations even
    when drafted is nonzero.
    """
    buckets = row.get("draft_cost")
    if buckets is None or buckets == []:
        return None
    if not isinstance(buckets, list):
        raise ValueError("native draft-cost buckets must be a list")
    observed = []
    depths = set()
    for bucket in buckets:
        keys = ("depth", "batches", "verified", "accepted", "skipped")
        depth, batches, verified, accepted, skipped = (bucket[k] for k in keys)
        elapsed = bucket["elapsed_ms"]
        if (any(type(bucket[k]) is not int or bucket[k] < 0 for k in keys)
                or not depth or depth in depths or not 0 <= accepted <= verified <= depth * batches
                or isinstance(elapsed, bool) or not isinstance(elapsed, (int, float))
                or not math.isfinite(elapsed) or elapsed < 0 or (not batches and elapsed)):
            raise ValueError("inconsistent native draft-cost bucket")
        depths.add(depth)
        issued = depth * batches
        observed.append(dict(depth=depth, batches=batches, issued=issued, verified=verified,
                             accepted=accepted, unverified=issued-verified,
                             rejected=verified-accepted, skipped=skipped, elapsed_ms=elapsed))
    totals = {k: sum(b[k] for b in observed) for k in
              ("batches", "issued", "verified", "accepted", "unverified", "rejected", "skipped", "elapsed_ms")}
    if "drafted" in row:
        if type(row["drafted"]) is not int or row["drafted"] < totals["issued"]:
            raise ValueError("native draft buckets exceed request draft counter")
        totals["outside_recorded_issued"] = row["drafted"] - totals["issued"]
    return dict(widths=sorted(observed, key=lambda b: b["depth"]), totals=totals)


def summarize(rows, reference=None):
    # Prompt completion provides the first output token. A one-token reply
    # has no decode interval; a missing interval with real decode work does.
    def validate_counts(rows):
        if any(type(r["output_tokens"]) is not int or r["output_tokens"] < 0 for r in rows):
            raise ValueError("output_tokens must be a nonnegative integer")

    def elapsed(rows):
        values = [r.get("decode_ms") for r in rows if r["output_tokens"] > 1]
        if any(type(v) not in (int, float) or not 0 < v < math.inf for v in values):
            return None
        total = sum(values)
        return total if total < math.inf else None

    validate_counts(rows)
    if reference is not None:
        validate_counts(reference)
    generated = sum(max(0, r["output_tokens"] - 1) for r in rows)
    ms = elapsed(rows)
    summary = dict(decode_tokens=generated, decode_ms=ms,
                   decode_tps=1000*generated/ms if ms else None)
    if reference is not None:
        keys = ('case', 'prompt_sha256', 'temperature', 'input_tokens', 'output_tokens', 'reason')
        if [[r[k] for k in keys] for r in reference] != [[r[k] for k in keys] for r in rows]:
            raise ValueError('reference inputs or output lengths differ')
        different = [r['case'] for r, old in zip(rows, reference)
                     if r['output_sha256'] != old['output_sha256']]
        summary['different_outputs'] = different
        budget_verified = True
        for r, old in zip(rows, reference):
            budgets = (r.get("max_tokens"), old.get("max_tokens"))
            if any(v is not None and (type(v) is not int or v <= 0) for v in budgets):
                raise ValueError("max_tokens must be a positive integer")
            if None in budgets:
                budget_verified = False  # Older reports may lack the admitted limit.
            elif budgets[0] != budgets[1]:
                raise ValueError("reference output budgets differ")
        summary["output_budget_verified"] = budget_verified
        ref_ms = elapsed(reference)
        if ms and ref_ms:
            # Equal length alone cannot prove equivalent generation. Retain
            # timing data without labelling a different answer a speedup.
            summary['speedup' if budget_verified and not different else 'timing_ratio'] = ref_ms / ms
    return summary


def run(args, api):
    cases = list(workloads())
    for path in args.prompt_file:
        cases.append((path.stem, 0.7, path.read_text(encoding='utf-8')))
    results = []
    for name, temperature, text in cases:
        body = dict(messages=[dict(role='user', content=text)], reasoning_effort='off',
                    max_tokens=args.output, seed=42, temperature=temperature, top_p=0.9)
        reply = api.call('chat/completions', body)
        row = api.call('requests')['recent'][0]
        if reply['id'] != row['id'] or row['cached_tokens']:
            raise RuntimeError('mismatched request or unexpected cache hit')
        content = reply['choices'][0]['message']['content']
        row.update(case=name, temperature=temperature,
                   prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                   output_sha256=hashlib.sha256(content.encode()).hexdigest())
        row["draft_rounds"] = draft_rounds(row)
        rate = row['decode_tps'] or 0
        print(f"{name:12} {row['input_tokens']:5} -> {row['output_tokens']:4}  "
              f"{rate:6.2f} tok/s  draft {row['accepted']}/{row['proposed']}  "
              f"{row['output_sha256'][:10]}", flush=True)
        results.append(row)
    reference = json.loads(args.reference.read_text(encoding='utf-8'))['cases'] if args.reference else None
    summary = summarize(results, reference)
    print(json.dumps(summary))
    return dict(plan=api.plan, startup_s=api.startup, options=args.options,
                summary=summary, cases=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--ae', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=16384)
    parser.add_argument('--output', type=int, default=320)
    parser.add_argument('--prompt-file', type=Path, action='append', default=[])
    parser.add_argument('--reference', type=Path, help='compare a prior run with identical workloads')
    parser.add_argument('--out', type=Path, required=True)
    args, extra = parser.parse_known_args()
    args.options = ['--no-prefix-cache', *extra]
    with launch(args) as service:
        report = run(args, service)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
