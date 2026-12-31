"""Qwen4 and Flash: one 21K code review plus twelve cached increments. Offline: compare BASE.json RUN.json"""
import argparse
import json
from pathlib import Path
import sys
import time

import flash_history as fh
import workflow_bench as wf
from compare_engines import identity
from flash_pair import weights_id
from local_service import launch, report_devices
from prefill_workloads import check_context, check_records, offline, pair_reports


# First line, exclusive end, masked symbol, Flash and Qwen4 new token counts.
BLOCKS = (
    (136, 184, 'retain_projections', 821, 819), (184, 194, 'reserve_slots', 181, 179),
    (194, 203, 'promote_experts', 114, 113), (203, 291, 'select_codec', 1540, 1539),
    (358, 387, 'stage_input', 426, 425), (337, 358, 'map_input', 320, 318), (118, 136, 'panel_cost', 466, 465),
    (387, 441, 'layout', 739, 738), (448, 461, 'read_input', 217, 216), (66, 118, 'tiled_q8', 726, 724),
    (57, 64, 'needed', 144, 142), (461, 467, 'read', 128, 127),
)


def tasks():
    lines = wf.source('src/execution/qwen_weights.cpp', '6f2647d').splitlines()
    prefix = fh.tasks()[0][1].split('请用中文写一份')[0]
    yield 'base', prefix + '这几份文件中，哪个 C++ 源文件同时涉及权重选装和输入暂存？只返回不带路径的 cpp 文件名。', 'qwen_weights.cpp'
    for a, b, name, *_ in BLOCKS:
        block = '\n'.join(lines[a-1:b-1]).replace(name+'(', '<NAME>(', 1)
        yield name, '请结合之前的代码补齐下列定义的 <NAME>。只输出缺失的函数名，不带类名或括号。\n' + block, name


def timings(rows):
    tokens = sum(r['new_tokens'] for r in rows)
    prompt = sum(r['engine']['prompt_ms'] for r in rows)
    return dict(new_tokens=tokens, prompt_ms=round(prompt, 3), prefill_tps=round(tokens*1000/prompt, 2),
                first_sum_ms=round(sum(r['first_ms'] for r in rows), 2),
                wall_ms=round(sum(r['total_ms'] for r in rows), 2))


def summary(report):
    records, plan = report['records'], report['plan']
    if plan['model_id'] not in ('qwen4-35b-a3b', 'qwen3.8-flash-next-q8g'):
        raise ValueError('Expected Qwen4 or Flash Next')
    qwen = plan['model_id'] == 'qwen4-35b-a3b'
    sizes = {'base': 20950 if qwen else 20939}
    sizes.update({name: q if qwen else f for _, _, name, f, q in BLOCKS})
    check_records(records, tuple(sizes), cached=tuple(sizes)[1:])
    prefix = 0
    for name, size in sizes.items():
        row, e = records[name], records[name]['engine']
        if not row['ok'] or row['finish'] != 'stop' or e['max_tokens'] != 56:
            raise ValueError(f'{name}: incorrect or unfinished answer')
        if row['new_tokens'] != size or e['cached_tokens'] != prefix or e.get('history_recomputed'):
            raise ValueError(f'{name}: expected {prefix} cached and {size} new tokens')
        rows = sum(e['prefill_expert_rows'].values())
        # Before the final window Qwen4 can append the last layer's K/V
        # without computing its unused feed-forward output.
        full = (40 if qwen else 48) * size
        chunks = e['prefill_chunks']
        if sum(n*c for n, c in chunks) != size:
            raise ValueError(f'{name}: physical prefill spans do not cover the prompt')
        keys_only = size - chunks[-1][0] if qwen else 0
        if rows not in (full, full - keys_only):
            raise ValueError(f'{name}: inconsistent expert-layer accounting')
        prefix = e['input_tokens'] + e['output_tokens'] - 1  # The stop token has no KV entry.
    rows = list(records.values())
    return dict(passed=len(rows), base_first_ms=rows[0]['first_ms'], increments=timings(rows[1:]), total=timings(rows))


def compare(new, old):
    a, b = new['records'], old['records']
    context = check_context(new, old, ('material', 'config'))
    context.update(baseline_summary=summary(old), candidate_summary=summary(new))
    context['changed_prefix'] = [k for k in a if a[k]['engine'].get('flash_prefix') != b[k]['engine'].get('flash_prefix')]
    return pair_reports(a, b, context)


def run(args):
    cases, history, records = list(tasks()), [], {}
    report = dict(records=records, material=wf.digest(cases), config=wf.digest([args.gpu, args.context, args.options]),
                  exe=identity(args.ae, True), weights=weights_id(args))
    with launch(args) as server:
        start = time.perf_counter()
        for i, (name, question, expected) in enumerate(cases):
            body, _ = fh.payload((name, question, 0, 1, 0, 56), i, history)
            row, reply = wf.capture(server, start, name, body)
            if row.get('error'):
                raise RuntimeError(row['error'])
            row['ok'] = row['finish'] == 'stop' and reply['content'].strip(' \x60\r\n') == expected
            records[name] = row
            history = [*body['messages'], reply]
        _, drained, balanced = wf.ledger_check(server, records)
    if not drained or not balanced:
        raise ValueError('Request ledger did not reconcile')
    report.update(startup_s=server.startup, plan=server.plan, devices=report_devices(args.ae, server.plan))
    try:
        report['summary'] = summary(report)
        print(json.dumps(report['summary']))
        if args.baseline:
            report['comparison'] = compare(report, json.loads(args.baseline.read_bytes()))
            print(json.dumps(report['comparison']['pairing']))
    finally:
        args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    if sys.argv[1:2] == ['compare']:
        sys.exit(offline(compare))
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('ae', 'weights', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=65536)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('options', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new --out path')
    run(args)
