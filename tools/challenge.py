"""Measure the preview's exact-length workloads, including natural early stops."""
import argparse
import hashlib
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from local_service import launch, report_devices
from throughput_service import check, sample

ROOT = Path(__file__).resolve().parents[1]
SHRINK = (1024, 640, 256, 256, 256, 256, 256, 256)


def task(index):
    choices = (
        ('中文方案评审', '逐项评估下列技术提案，列出隐含的假设、反例和替代设计，并给出可执行的里程碑。',
         ('docs/architecture.md', 'docs/roadmap.md', 'docs/evaluation.md')),
        ('代码审查', '请审查下列代码，指出并发、内存和尾延迟风险，给出完整修订代码及测试用例。',
         ('tools/throughput_service.py', 'tools/kv_pressure.py', 'tools/long_lanes.py', 'tools/overlap_service.py',
          'tools/draft_sweep.py', 'tools/bunny_upgrade.py')),
        ('工具接入', '基于以下资料给客户端作者写一份迁移指南。给出完整的 Python 客户端、错误处理和验收清单。',
         ('docs/server.md', 'tools/replay_clients.py', 'tools/replay_service.py', 'tools/local_service.py',
          'tools/README-bunny.md', 'docs/tuning.md', 'docs/compare.md')),
    )
    name, instruction, paths = choices[index % len(choices)]
    text = '\n\n'.join((ROOT / p).read_text(encoding='utf-8') for p in paths)
    pos = index * 619 % len(text)
    return f'评审编号 {index:03}，以下是资料节选。\n', text[pos:] + '\n' + text[:pos], (
        f'\n\n{name}。{instruction}面向实际维护者，逐段说明取舍，正文至少三千字，不要复述原文。')


def fit(server, index, target):
    """Fit real material to the wire template. Only a short reference number varies."""
    prefix, source, question = task(index)

    def count(text):
        payload = dict(model=server.model, messages=[dict(role='user', content=text)], reasoning_effort='off')
        return server.call('chat/completions/input_tokens', payload)['input_tokens']

    lo, hi = 0, len(source)
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        text = prefix + source[:mid] + question
        gap = target - count(text)
        if not gap:
            return text
        if gap > 0:
            best = (mid, gap)
            lo = mid + 1
        else:
            hi = mid - 1
    check(best and best[1] <= 12, f'not enough source text for {target} tokens, case {index}')
    text = prefix.replace('，', '135792468013'[:best[1]]+'，') + source[:best[0]] + question
    check(count(text) == target, 'cannot match exact prompt budget for this tokenizer')
    return text


def decode_windows(rows):
    """Measure delivered tokens after all writers have started, split at actual completions."""
    last = max(rows, key=lambda r: r['first_sequence'])
    start, sequence = last['first_at_ms'], last['first_sequence']
    active = list(range(len(rows)))
    windows = {}
    for i in sorted(active, key=lambda i: rows[i]['end_at_ms']):
        row = rows[i]
        if row['end_at_ms'] > start:
            duration = row['end_at_ms'] - start
            tokens = row['end_sequence'] - sequence
            # Several lanes can retire in one step. A partial round times
            # the completion callbacks, not sustained generation.
            rate = round(1000*tokens/duration, 2) if tokens >= len(active) else None
            windows[str(len(active))] = dict(clients=active.copy(), tokens=tokens, ms=round(duration, 2),
                                             tps=rate)
            start, sequence = row['end_at_ms'], row['end_sequence']
        active.remove(i)
    return windows


def measure(server, prompts, budget, expected, *, mixed=False):
    gate = Barrier(len(prompts))
    limits = [budget]*len(prompts) if isinstance(budget, int) else budget
    writer = []
    with ThreadPoolExecutor(len(prompts)) as pool:
        jobs = [pool.submit(sample, server, i, gate, limits[i], mixed, prompt, visible=writer if i == 0 else None)
                for i, prompt in enumerate(prompts)]
        clients = [job.result() for job in jobs]
    origin = min(c['start'] for c in clients)
    elapsed = max(c['end'] for c in clients) - origin
    if mixed:
        drained = max(c['end'] for c in clients[1:])
        clients[0]['next_text_after_peers_ms'] = next((round(1000*(t-drained), 2) for t in writer if t > drained), None)
    ledger = server.call('requests')
    check(not ledger['requests'], 'undrained service')
    by_id = {r['id']: r for r in ledger['recent']}
    rows = [by_id[c['id']] for c in clients]
    for c, r in zip(clients, rows):
        check(c['input_tokens'] == r['input_tokens'] == expected and not r['cached_tokens'], 'wrong input cost')
        check(c['output_tokens'] == r['output_tokens'] and c['reason'] == r['reason'], 'stream usage mismatch')
        c['start_ms'] = round(1000*(c.pop('start')-origin), 2)
        c['end_ms'] = round(1000*(c.pop('end')-origin), 2)
    return dict(width=len(rows), inputs=expected, limit=budget, mixed=mixed, clients=clients, records=rows,
                windows=decode_windows(rows),
                complete=all(r['reason'] == 'length' and r['output_tokens'] == n for r, n in zip(rows, limits)),
                wall_ms=round(1000*elapsed, 1), total_tps=round(sum(r['output_tokens'] for r in rows)/elapsed, 2),
                last_first_ms=max(c['first_ms'] for c in clients))


def run(server, args):
    report = dict(plan=server.plan, startup_s=server.startup, model=server.model, options=args.options,
                  context=args.context, gpu=args.gpu,
                  rounds=[], results={})
    check(not server.plan['prefix_cache'], 'challenge requires a cold prefix every time')
    if args.cases.exists():
        cases = json.loads(args.cases.read_text(encoding='utf-8'))
    else:
        cases = [{str(n): [fit(server, 8*g+i, n) for i in range(width)]
                  for n, width in ((8192, 1), (2048, 1), (1024, max(args.widths)))}
                 for g in range(args.groups)]
        args.cases.parent.mkdir(parents=True, exist_ok=True)
        args.cases.write_text(json.dumps(cases, ensure_ascii=False), encoding='utf-8')
    check(len(cases) >= args.groups and all(len(c['1024']) >= max(args.widths) for c in cases), 'short fixture')
    selected = [{k: c[k][:width] for k, width in (('8192', 1), ('2048', 1), ('1024', max(args.widths)))}
                for c in cases[:args.groups]]
    report['cases_sha256'] = hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()
    report['ae_sha256'] = hashlib.sha256(args.ae.read_bytes()).hexdigest()
    check(server.call('stats')['completed'] == 0, 'counting submitted model work')
    server.call('responses', dict(input='请解释并发和并行的区别。', reasoning={'effort': 'off'}, max_output_tokens=32))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for g, case in enumerate(selected):
        if args.shrink:
            solo = measure(server, case['1024'][:1], 1024, 1024)
            burst = measure(server, case['1024'], SHRINK, 1024, mixed=True)
            windows = burst['windows']
            burst['same_writer'] = solo['clients'][0]['output_sha256'] == burst['clients'][0]['output_sha256']
            burst['observed'] = all(windows.get(str(n), {}).get('clients') == list(range(n))
                                    and windows[str(n)]['tps'] is not None for n in (8, 2, 1))
            solo_tps = solo['windows'].get('1', {}).get('tps')
            valid = burst['observed'] and burst['same_writer'] and burst['complete'] and solo['complete'] and solo_tps
            burst['solo_recovery'] = round(windows['1']['tps']/solo_tps, 4) if valid else None
            report['rounds'].append({'1': solo, 'shrink': burst})
            print(g, 'shrink', burst['total_tps'], burst['last_first_ms'], burst['solo_recovery'], flush=True)
            continue
        start = time.perf_counter()
        pre = server.call('chat/completions', dict(messages=[dict(role='user', content=case['8192'][0])],
                                                   reasoning_effort='off', max_tokens=1))
        wall = 1000*(time.perf_counter()-start)
        row = server.call('requests')['recent'][0]
        check(row['id'] == pre['id'] and row['input_tokens'] == 8192 and not row['cached_tokens'], 'wrong PP')
        samples = dict(prefill=row, prefill_http_ms=round(wall, 2))
        report['rounds'].append(samples)
        for key, n, width in [('decode', 2048, 1)] + [(str(w), 1024, w) for w in args.widths]:
            result = measure(server, case[str(n)][:width], 1024, n, mixed=args.mixed and width > 1)
            samples[key] = result
            print(g, key, round(row['prefill_tps']), result['total_tps'], result['last_first_ms'],
                  [c['output_tokens'] for c in result['clients']], flush=True)
            args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    rounds = report['rounds']
    for k in (['1', 'shrink'] if args.shrink else ['prefill', 'decode', *map(str, args.widths)]):
        complete = all(k == 'prefill' or r[k]['complete'] for r in rounds)
        if k == 'shrink':
            complete = complete and all(r[k]['solo_recovery'] is not None for r in rounds)
        if k == 'prefill':
            values = [r[k]['prefill_tps'] for r in rounds]
        elif k == 'decode':
            values = [r[k]['records'][0]['decode_tps'] for r in rounds]
        else:
            values = [r[k]['total_tps'] for r in rounds]
        report['results'][k] = dict(complete=complete, samples=values,
                                    median_tps=round(statistics.median(values), 2) if complete else None)
    report['totals'] = server.call('stats')
    report['devices'] = report_devices(args.ae, server.plan)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(report['results'])
    check(not any(report['totals'][k] for k in ('active', 'queued', 'failed', 'cancelled')), 'unclean service')
    if args.shrink:
        check(report['results']['shrink']['complete'], 'incomplete shrink workload or changed solo output')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--ae', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--context', type=int, default=16384)
    p.add_argument('--groups', type=int, default=3)
    p.add_argument('--widths', type=lambda s: list(map(int, s.split(','))), default=[1, 2, 4, 8])
    p.add_argument('--mixed', action='store_true',
                   help='Alternate greedy and fixed-seed sampling in each multi-request group')
    p.add_argument('--shrink', action='store_true',
                   help='Run solo then mixed 8→2→1 drain instead of the fixed-length sweep')
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args, extra = p.parse_known_args()
    if args.shrink:
        args.widths = [1, 8]
    if args.groups < 1 or args.context < 8193 or set(args.widths) - {1, 2, 4, 8}:
        p.error('use at least one group, context >= 8193 and widths from 1,2,4,8')
    args.options = ['--parallel', str(max(args.widths)), '--no-prefix-cache', *extra]
    with launch(args) as service:
        run(service, args)
