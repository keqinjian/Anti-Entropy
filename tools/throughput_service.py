"""Measure synchronized requests, separating shared decode from end-to-end time."""
import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

if __package__:
    from .local_service import launch
    from .verification_work import verification_work
else:
    from local_service import launch
    from verification_work import verification_work


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def prompt(index):
    topics = ['月球背面的灯塔', '穿过极夜的信使', '海底图书馆', '天空中的失物招领处',
              '火星维修站', '在雪地里寻找春天的机器人', '木星云层中的列车', '林间的最后一艘飞船']
    constraints = ['用第一人称叙事。', '多写人物对话。', '以一封信开场。', '描绘天气变化。',
                   '故事发生在黎明之前。', '加入一次误会。', '不要提前揭示谜底。']
    return f'围绕“{topics[index]}”写一篇三千字以上的中文科幻小说。直接写正文，不要解释。' + ''.join(constraints[:index])


def sample(service, index, barrier, limit, mixed, text=None, stagger_ms=0, *, visible=None):
    use_story = text is None
    if use_story:
        text = prompt(index)
    params = dict(messages=[dict(role='user', content=text)], max_tokens=limit, reasoning_effort='off',
                  stream=True, stream_options={'include_usage': True})
    if mixed and index % 2:
        params.update(temperature=0.7, top_k=40, top_p=0.9, seed=100 + index)
    sha = hashlib.sha256()
    visible = [] if visible is None else visible
    usage = finish = None
    barrier.wait(timeout=10)
    if stagger_ms and index:
        time.sleep(index * stagger_ms / 1000)
    start = time.perf_counter()
    with service.response('chat/completions', params) as reply:
        request_id = reply.getheader('X-Request-Id')
        for raw in reply:
            if not raw.startswith(b'data: '):
                continue
            if raw.strip() == b'data: [DONE]':
                break
            frame = json.loads(raw[6:])
            if 'error' in frame:
                raise RuntimeError(frame['error'])
            check(frame['id'] == request_id, 'mixed stream')
            if frame.get('usage'):
                usage = frame['usage']
            for chunk in frame['choices']:
                delta = chunk['delta'].get('content') or ''
                if delta.strip():
                    visible.append(time.perf_counter())
                sha.update(delta.encode())
                finish = chunk['finish_reason'] or finish
        else:
            raise RuntimeError(f'client {index}: missing SSE terminator')
    end = time.perf_counter()
    check(usage and visible and finish in ('stop', 'length'), f'client {index}: incomplete response')
    if use_story:
        check(usage['completion_tokens'] >= min(limit, 96), f'client {index}: insufficient sustained decode')
    gaps = sorted(1000*(b-a) for a, b in zip(visible, visible[1:]))
    return dict(index=index, id=request_id, start=start, end=end, first_ms=round(1000*(visible[0]-start), 1),
                p95_gap_ms=round(gaps[math.ceil(.95*len(gaps))-1], 2) if gaps else None,
                max_gap_ms=round(gaps[-1], 2) if gaps else None,
                input_tokens=usage['prompt_tokens'], output_tokens=usage['completion_tokens'], reason=finish,
                prompt_sha256=hashlib.sha256(text.encode()).hexdigest(), output_sha256=sha.hexdigest())


def experiment(args, server):
    n = args.parallel
    texts = [None] * n
    if args.prompts:
        texts = json.loads(args.prompts.read_text(encoding='utf-8'))
        check(isinstance(texts, list) and len(texts) == n and all(isinstance(t, str) and t for t in texts),
              'expected one non-empty prompt string per client')
    barrier = Barrier(n)
    with ThreadPoolExecutor(n) as pool:
        jobs = [pool.submit(sample, server, i, barrier,
                            args.max_tokens + (args.tail_tokens if i == 0 else 0), args.mixed, texts[i], args.stagger_ms)
                for i in range(n)]
        clients = [job.result() for job in jobs]
    stats, ledger = server.call('stats'), server.call('requests')
    check(not ledger['requests'] and not stats['active'] and not stats['queued'], 'stale requests')
    check(stats['parallel'] == n and stats['completed'] == n and not stats['failed'] and not stats['cancelled'],
          'unexpected request counters')
    records = {r['id']: r for r in ledger['recent']}
    check(len(records) == n, 'request history mismatch')
    for c in clients:
        row = records[c['id']]
        check(all(c[key] == row[key] for key in ('input_tokens', 'output_tokens', 'reason')), 'usage mismatch')
    for key in ('input_tokens', 'cached_tokens', 'output_tokens', 'reasoning_tokens'):
        check(stats[key] == sum(row[key] for row in records.values()), f'{key} mismatch')

    origin = min(c['start'] for c in clients)
    elapsed = max(c['end'] for c in clients) - origin
    for c in clients:
        c['start_ms'] = round(1000*(c.pop('start')-origin), 2)
        c['end_ms'] = round(1000*(c.pop('end')-origin), 2)
    summary = dict(first_ms=[c['first_ms'] for c in clients], elapsed_ms=round(1000*elapsed, 1),
                   total_tps=round(stats['output_tokens']/elapsed, 2))
    if work := verification_work(records.values()):
        summary['verification'] = work
    if all('shared_prefix_tokens' in r for r in records.values()):
        check(all(0 <= r['shared_prefix_tokens'] <= r['cached_tokens'] for r in records.values()),
              'shared prefix not counted as cached')
        summary['shared_prefix_tokens'] = sum(r['shared_prefix_tokens'] for r in records.values())
        summary['evaluated_tokens'] = stats['input_tokens'] - stats['cached_tokens']
    if all('packed_prefill_tokens' in r for r in records.values()):
        summary['packed_prefill_tokens'] = sum(r['packed_prefill_tokens'] for r in records.values())
        summary['wave_prefill_tokens'] = sum(r.get('wave_prefill_tokens', 0) for r in records.values())
        check(all(0 <= r['packed_prefill_tokens'] + r.get('wave_prefill_tokens', 0) <= r['input_tokens'] - r['cached_tokens']
                  for r in records.values()), 'overreported packed prompt work')
    coalesced = sum(r.get('coalesced_tokens', 0) for r in records.values())
    if coalesced:
        rows = sum(r['coalesced_rows'] for r in records.values())
        summary.update(coalesced_tokens=coalesced, rows_per_coalesced_token=round(rows / coalesced, 2))
    if args.batch_verify:
        check(server.plan.get('batch_verify'), 'server did not enable joint verification')
        for r in records.values():
            check(0 <= r['joint_batches'] <= r['verified_batches'] and
                  0 <= r['joint_accepted'] <= r['joint_proposed'] <= r['proposed'] and
                  r['joint_accepted'] <= r['accepted'] and
                  0 <= r.get('pipelined_tokens', 0) <= r['coalesced_tokens'] and
                  r['joint_batches'] <= r['coalesced_tokens'] < r['output_tokens'],
                  'inconsistent speculative counters')
        summary['pipelined_tokens'] = sum(r.get('pipelined_tokens', 0) for r in records.values())
        check(server.plan.get('duplex') or not summary['pipelined_tokens'], 'unplanned pipelined output')
        for key in ('joint_batches', 'joint_proposed', 'joint_accepted', 'lookup_proposed', 'lookup_accepted'):
            summary[key] = sum(r[key] for r in records.values())
        if summary['joint_proposed']:
            summary['joint_acceptance'] = round(summary['joint_accepted'] / summary['joint_proposed'], 4)

    # Counter snapshots count actual token emissions, not decoded UTF-8 chunks.
    # The first completion ends the full-width window. The last includes the tail.
    if all(r.get('first_sequence') for r in records.values()):
        last_first = max(records.values(), key=lambda r: r['first_sequence'])
        first_end = min(records.values(), key=lambda r: r['end_at_ms'])
        last_end = max(records.values(), key=lambda r: r['end_at_ms'])
        if args.tail_tokens:
            # Measure the surviving writer after all other requests have
            # finished. Sequence counters exclude the other lanes' tokens.
            peer = max((records[c['id']] for c in clients[1:]), key=lambda r: r['end_sequence'])
            writer = records[clients[0]['id']]
            tail = writer['end_sequence'] - peer['end_sequence']
            ms = writer['end_at_ms'] - peer['end_at_ms']
            check(tail > 0 and ms > 0, 'writer did not outlast the other requests')
            summary.update(tail_tokens=tail, tail_ms=round(ms, 2), tail_tps=round(1000*tail/ms, 2),
                           writer_proposed=writer['proposed'], writer_accepted=writer['accepted'])
        check(last_end['end_sequence'] == stats['output_tokens'], 'emission count mismatch')
        for name, end in [('full_width', first_end), ('decode', last_end)]:
            tokens = end['end_sequence'] - last_first['first_sequence']
            duration = end['end_at_ms'] - last_first['first_at_ms']
            if args.prompts and (duration <= 0 or tokens <= 0):
                summary[name + '_tps'] = None
                continue
            check(duration > 0 and tokens > 0, 'no shared decode interval')
            summary[name + '_tokens'] = tokens
            summary[name + '_ms'] = round(duration, 2)
            summary[name + '_tps'] = round(1000*tokens/duration, 2)
    else:
        # Older builds have only per-request timers. Keep those for hash
        # baselines without estimating a concurrent rate from unrelated clocks.
        summary.update(full_width_tps=None, decode_tps=None)
    if args.baseline:
        ref = json.loads(args.baseline.read_text(encoding='utf-8'))
        check(ref.get('stagger_ms', 0) == args.stagger_ms, 'different arrival schedules')
        check(len(ref['clients']) == n and ref['max_tokens'] == args.max_tokens and
              ref.get('tail_tokens', 0) == args.tail_tokens and ref.get('mixed', False) == args.mixed, 'baseline shape or sampling mismatch')
        for client, other in zip(clients, ref['clients']):
            check(client['prompt_sha256'] == other['prompt_sha256'], 'different test prompts')
            client['matches_baseline'] = all(client[k] == other[k] for k in
                                             ('output_sha256', 'output_tokens', 'input_tokens', 'reason'))
        summary['matching_clients'] = sum(c['matches_baseline'] for c in clients)
        # A different replica or prefill batch can change a floating-point
        # reduction. Expose it without relaxing the output check below.
        if len(ref.get('records', [])) == n:
            for client, previous in zip(clients, ref['records']):
                actual = records[client['id']]
                client['same_replica'] = actual.get('replica') == previous.get('replica')
                client['same_packing'] = actual.get('packed_prefill_tokens') == previous.get('packed_prefill_tokens')
            summary['replica_changes'] = [c['index'] for c in clients if not c['same_replica']]
            summary['packing_changes'] = [c['index'] for c in clients if not c['same_packing']]
    return dict(summary=summary, parallel=n, context=args.context, max_tokens=args.max_tokens,
                tail_tokens=args.tail_tokens, mixed=args.mixed, stagger_ms=args.stagger_ms,
                options=args.options, startup_s=server.startup, plan=server.plan, totals=stats,
                clients=clients, records=[records[c['id']] for c in clients])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--ae', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--context', type=int, default=4096)
    p.add_argument('--parallel', type=int, choices=(1, 2, 4, 8), default=4)
    p.add_argument('--max-tokens', type=int, default=128)
    p.add_argument('--batch-decode', action='store_true')
    p.add_argument('--batch-verify', action='store_true', help='Verify independent proposals together')
    p.add_argument('--prompts', type=Path, help='JSON array with one user prompt per client')
    p.add_argument('--stagger-ms', type=int, default=0, help='Delay between consecutive arrivals after the barrier')
    p.add_argument('--tail-tokens', type=int, default=0,
                   help='Additional output budget for the first writer to measure return to solo decode')
    p.add_argument('--mixed', action='store_true', help='Alternate greedy and seeded temperature sampling')
    p.add_argument('--sgemm', action='store_true')
    p.add_argument('--baseline', type=Path)
    p.add_argument('--out', type=Path)
    args, extra = p.parse_known_args()
    if args.stagger_ms < 0:
        p.error('stagger must be nonnegative')
    if args.tail_tokens < 0 or (args.tail_tokens and args.parallel < 2):
        p.error('tail requires at least two clients and a positive extra token count')
    args.options = ['--parallel', str(args.parallel), *extra]
    if args.batch_verify:
        args.options.append('--batch-verify')
    elif args.batch_decode:
        args.options.append('--batch-decode')
    if args.sgemm:
        args.options.append('--sgemm')
    with launch(args) as live:
        result = experiment(args, live)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result['summary']))
    if args.baseline:
        check(result['summary']['matching_clients'] == args.parallel, 'baseline output mismatch')
