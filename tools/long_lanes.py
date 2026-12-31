"""Compare serial and coalesced decode on distinct sparse Qwen4 histories."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from context_run import fit, repository
from local_service import launch


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


TICKETS = ('7416', '3829', '9651', '6248', '9375', '8165', '4063', '5237')


def prompt(i):
    tasks = ('build', 'test', 'check', 'deploy')
    states = ('ready', 'running', 'done', 'failed')
    lines = [f'工单号：{TICKETS[i]}。下面是流水线运行日志。\n']
    for n in range((225, 252, 280, 308, 238, 265, 293, 316)[i]):
        stage = tasks[(n+i) % len(tasks)]
        state = states[(n//4 + i + n//17) % len(states)]
        lines.append(f'{n:04} task {stage} is {state}.\n')
    lines.append('请写完整的 Python 3 程序解析这些日志，按任务名统计状态变化，重点分析 ' +
                 tasks[i % 4] + ' 阶段的异常。给出源码、测试和详细说明。无需复述工单号。')
    return [{'role': 'user', 'content': ''.join(lines)}]


def review(server, source, lane, target):
    offset = lane * len(source) // 8
    excerpt = source[offset:] + source[:offset]

    def count(text):
        body = dict(model=server.model, messages=[dict(role='user', content=text)], reasoning_effort='off')
        return server.call('chat/completions/input_tokens', body)['input_tokens']

    def task(length):
        return (f'工单号：{TICKETS[lane]}。以下是软件仓库的文件节选。\n' + excerpt[:length]
                + '\n逐项审查上文，按优先级列出实际问题、证据和对应的改进方案。正文不少于一千字，不要复述工单号。')

    return [dict(role='user', content=fit(count, task, len(excerpt), target))]


def phase(server, histories, tokens, order, serial=False):
    workers = 1 if serial else len(histories)
    gate = Barrier(workers)

    def request(i):
        gate.wait(timeout=10)
        start = time.perf_counter()
        reply = server.call('chat/completions', dict(messages=histories[i], reasoning_effort='off',
                                                     temperature=0, max_tokens=tokens))
        elapsed = 1000*(time.perf_counter()-start)
        return i, reply, elapsed

    with ThreadPoolExecutor(workers) as pool:
        jobs = sorted(pool.map(request, order))
    ledger = server.call('requests')
    check(not ledger['requests'], 'request left in queue')
    records = {r['id']: r for r in ledger['recent']}
    texts, rows = [], []
    for i, reply, elapsed in jobs:
        choice, usage = reply['choices'][0], reply['usage']
        text = choice['message']['content']
        row = records[reply['id']]
        check(row['input_tokens'] == usage['prompt_tokens'] and row['output_tokens'] == usage['completion_tokens']
              and row['cached_tokens'] == usage['prompt_tokens_details']['cached_tokens']
              and row['reason'] == choice['finish_reason'], f'lane {i}: usage mismatch')
        rows.append(dict(row, http_total_ms=round(elapsed, 2), output_sha256=digest(text),
                         prompt_sha256=digest(json.dumps(histories[i], ensure_ascii=False))))
        texts.append(text)
    return texts, rows


def run(server, args):
    lanes = range(args.lanes)
    if args.review_tokens:
        source = args.source.read_text(encoding='utf-8') if args.source else ''.join(repository())
        targets = [args.review_tokens - i * 53 for i in lanes]
        histories = [review(server, source, i, targets[i]) for i in lanes]
    else:
        histories = [prompt(i) for i in lanes]
    # Prime each prompt, preserving its actual KV and recurrence. This isolates
    # decode overlap from the different prefill completion times of unequal prompts.
    _, cold = phase(server, histories, 1, lanes)
    lengths = [r['input_tokens'] for r in cold]
    print('Cold prompt lengths:', lengths, flush=True)
    check(len(set(lengths)) == args.lanes and all(n > 2048 for n in lengths), 'unexpected prompt lengths')
    if args.review_tokens:
        check(lengths == targets, 'unexpected wire token counts')
    check(not any(r['cached_tokens'] for r in cold), 'unexpected warm state')
    singles, control = [], []
    if args.same_process:
        # With no peers entering the scheduler, each step takes its normal
        # one-row path. Restore the same model and exact prompt snapshot twice.
        singles, control = phase(server, histories, args.max_tokens, lanes, serial=True)
        check(all(r['cached_tokens'] == lengths[i] and not r['coalesced_tokens']
                  for i, r in enumerate(control)), 'single-row reference not isolated')
        print('Serial control hashes:', [r['output_sha256'][:12] for r in control], flush=True)
    order = [2, 0, 3, 1] if args.lanes == 4 else [6, 1, 4, 0, 7, 3, 2, 5]
    answers, rows = phase(server, histories, args.max_tokens, order)
    followup = ('上轮' if args.review_tokens else '上轮日志') + '开头写的工单号是什么？只回答四位阿拉伯数字。'
    for i, row in enumerate(rows):
        check(lengths[i] == row['input_tokens'] == row['cached_tokens'], f'lane {i}: prefix lost')
        check(row['output_tokens'] >= 64, f'lane {i}: output too short')
        histories[i] += [{'role': 'assistant', 'content': answers[i]},
                         {'role': 'user', 'content': followup}]
    last = max(rows, key=lambda r: r['first_at_ms'])
    first = min(rows, key=lambda r: r['end_at_ms'])
    elapsed = first['end_at_ms'] - last['first_at_ms']
    check(elapsed > 0, 'no simultaneous decode interval')
    merged = sum(r['coalesced_tokens'] for r in rows)
    check(bool(merged) == args.batch_decode, 'unexpected batch dispatch')

    follow, reused = phase(server, histories, 16, reversed(lanes))
    for i, row in enumerate(reused):
        check(lengths[i] <= row['cached_tokens'] < row['input_tokens'], f'lane {i}: history not reused')
    # Keep the strict four-digit check, but record all mismatches before failing.
    mismatches = [dict(lane=i, expected=TICKETS[i], actual=text.strip())
                  for i, text in enumerate(follow) if text.strip() != TICKETS[i]]
    stats = server.call('stats')
    check(stats['completed'] == 3 * args.lanes + len(control) and not any(stats[k] for k in ('failed', 'cancelled', 'active', 'queued')),
          'unexpected request counts')
    for key in ('input_tokens', 'output_tokens', 'cached_tokens'):
        check(stats[key] == sum(r[key] for r in cold + control + rows + reused), f'unbalanced {key}')
    summary = dict(ticket_mismatches=mismatches, cold_http_ms=max(r['http_total_ms'] for r in cold),
                   input_tokens=lengths, output_tokens=[r['output_tokens'] for r in rows],
                   followup_cached=[r['cached_tokens'] for r in reused], coalesced_tokens=merged,
                   full_width_tps=round(1000*(first['end_sequence']-last['first_sequence'])/elapsed, 2))
    result = dict(summary=summary, startup_s=server.startup, plan=server.plan, totals=stats, options=args.options,
                  max_tokens=args.max_tokens, cold=cold, serial=control, decode=rows, followup=reused)
    if control:
        summary['serial_differences'] = []
        for i, (a, b) in enumerate(zip(singles, answers)):
            if a != b or rows[i]['output_tokens'] != control[i]['output_tokens']:
                offset = next((j for j, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a),len(b)))
                summary['serial_differences'].append(dict(lane=i, byte=len(a[:offset].encode()),
                    common=a[max(0, offset-50):offset], serial=a[offset:offset+50], parallel=b[offset:offset+50]))
    if args.baseline:
        reference = json.loads(args.baseline.read_text(encoding='utf-8'))
        check(reference['max_tokens'] == args.max_tokens, 'different token budget')
        keys = ('input_tokens', 'output_tokens', 'cached_tokens', 'reason', 'prompt_sha256', 'output_sha256')
        summary['differences'] = [f'{name}[{i}].{key}' for name in ('cold', 'decode', 'followup')
                                  for i in lanes for key in keys if result[name][i][key] != reference[name][i][key]]
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--ae', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--context', type=int, default=4096)
    p.add_argument('--max-tokens', type=int, default=128)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--lanes', type=int, choices=(4, 8), default=4)
    p.add_argument('--source', type=Path, help='Frozen source excerpt corpus for --review-tokens')
    p.add_argument('--review-tokens', type=int, default=0,
                   help='Read real source excerpts, shortening each successive input by 53 tokens')
    p.add_argument('--batch-decode', action='store_true')
    p.add_argument('--same-process', action='store_true', help='Replay serial and parallel from the same KV snapshots')
    p.add_argument('--out', type=Path, required=True)
    args, extra = p.parse_known_args()
    if args.review_tokens and not 2048 + 53 * (args.lanes - 1) < args.review_tokens <= args.context - args.max_tokens - 64:
        p.error('reserve space for a sparse history, generation and follow-up on every lane')
    args.options = ['--parallel', str(args.lanes), *extra]
    if args.batch_decode:
        args.options.append('--batch-decode')
    with launch(args) as service:
        report = run(service, args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['summary']))
    check(not report['summary']['ticket_mismatches'], 'historical ticket mismatch')
    check(not report['summary'].get('differences') and not report['summary'].get('serial_differences'),
          'long-context comparison failed')
