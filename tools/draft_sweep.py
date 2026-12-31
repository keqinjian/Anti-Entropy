"""Compare causal draft policies on several different generation workloads."""
import argparse
import hashlib
import json
from pathlib import Path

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
        if api.plan.get('adaptive_mtp'):
            batches = row['verified_batches'] - row.get('lookup_batches', 0)
            proposed = row['proposed'] - row.get('lookup_proposed', 0)
            row.update(one_draft_steps=2*batches-proposed, two_draft_steps=proposed-batches)
        rate = row['decode_tps'] or 0
        print(f"{name:12} {row['input_tokens']:5} -> {row['output_tokens']:4}  "
              f"{rate:6.2f} tok/s  draft {row['accepted']}/{row['proposed']}  "
              f"{row['output_sha256'][:10]}", flush=True)
        results.append(row)
    generated = sum(r['output_tokens'] - 1 for r in results)
    elapsed = sum(r['decode_ms'] for r in results)
    summary = dict(decode_tokens=generated, decode_ms=elapsed,
                   decode_tps=1000*generated/elapsed if elapsed else None)
    if args.reference:
        old = json.loads(args.reference.read_text(encoding='utf-8'))['cases']
        keys = ('case', 'prompt_sha256', 'temperature', 'input_tokens', 'output_tokens', 'reason')
        if [[r[k] for k in keys] for r in old] != [[r[k] for k in keys] for r in results]:
            raise ValueError('reference inputs or output lengths differ')
        summary['different_outputs'] = [r['case'] for r, o in zip(results, old)
                                        if r['output_sha256'] != o['output_sha256']]
        if elapsed:
            summary['speedup'] = sum(r['decode_ms'] for r in old) / elapsed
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
