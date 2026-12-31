"""Check Qwen4 prefill, independent sampling and prefix replay on one to four GPUs."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from local_service import launch
from long_lanes import phase, review
from throughput_service import check, sample

# At the default 512 rows these leave tails of 1, 0, 7 and 65 rows.
# Each burst prompt fits a window but two together do not.
LONG = (513, 2048, 2567, 4161)
BURST = (301, 354, 409, 470)
LATE = (451, 469, 487)
SIGNATURE = ('prompt_sha256', 'input_tokens', 'output_tokens', 'reason', 'output_sha256')
SOURCE = ''.join(f'{i:04} worker={i % 7} shard={i % 13} queued={i * 17 % 83} '
                 f'elapsed_ms={i * 31 % 157} retries={int(i % 23 == 0)}\n' for i in range(512))


def streams(server, jobs, late=False):
    """One gate for the measured clients. Delay the probe after the gate opens."""
    gate = Barrier(len(jobs))

    def send(job):
        i, text, budget = job
        start = gate
        if late and i == 3:
            gate.wait(timeout=10)
            time.sleep(.120)
            start = Barrier(1)
        return sample(server, i, start, budget, not late, text)

    with ThreadPoolExecutor(len(jobs)) as pool:
        clients = list(pool.map(send, jobs))
    origin = min(c['start'] for c in clients)
    records = {r['id']: r for r in server.call('requests')['recent']}
    rows = []
    for c in clients:
        row = records[c['id']]
        check(all(c[k] == row[k] for k in ('input_tokens', 'output_tokens', 'reason')), 'SSE usage mismatch')
        rows.append(dict(row, prompt_sha256=c['prompt_sha256'], output_sha256=c['output_sha256'],
                         first_ms=c['first_ms'], sent_ms=round(1000*(c['start']-origin), 1)))
    return rows


def exercise(server, parallel, late, shared):
    prompts = [review(server, SOURCE, i, n) for i, n in enumerate(LONG + BURST)]
    rounds = {name: [] for name in ('cold', 'mixed', 'restored', 'follow', 'burst', 'replay')}
    order = [2, 0, 3, 1] if parallel == 4 else [0]
    # A serial reference must replay a prompt before replacing its only slot.
    for start in range(0, 4, parallel):
        ids = range(start, start + parallel)
        group = [prompts[i] for i in ids]
        rounds['cold'].extend(phase(server, group, 96, order)[1])
        jobs = [(i, prompts[i][0]['content'], 31 + 13*i) for i in ids]
        rounds['mixed'].extend(streams(server, jobs))
        replies, restored = phase(server, group, 96, order[::-1])
        rounds['restored'].extend(restored)
        follow = [p + [dict(role='assistant', content=r),
                       dict(role='user', content='针对前文给出一个简短反例，附具体数字。')]
                  for p, r in zip(group, replies)]
        rounds['follow'].extend(phase(server, follow, 24, order)[1])
        burst = [prompts[i+4] for i in ids]
        rounds['burst'].extend(phase(server, burst, 48, order)[1])
        rounds['replay'].extend(phase(server, burst, 48, order[::-1])[1])
    if shared:
        # Two branches diverge earlier. Each question has a different suffix.
        text = review(server, SOURCE, 0, 2357)[0]['content']
        forks = [[dict(role='user', content=text[:len(text)//2] + f'\n区域 {i//2}\n' +
                       text[len(text)//2:] + f'\n重点关注 worker {i}。')] for i in range(4)]
        rounds.update(shared=[], replay_shared=[])
        for start in range(0, 4, parallel):
            group = forks[start:start + parallel]
            rounds['shared'].extend(phase(server, group, 64, order)[1])
            rounds['replay_shared'].extend(phase(server, group, 64, order[::-1])[1])
    if late:
        jobs = [(i, review(server, SOURCE, i, n)[0]['content'], 96) for i, n in enumerate(LATE)]
        jobs.append((3, '只回答数字：100减去7等于多少？', 24))
        rounds['late'] = streams(server, jobs, late=True)
    return rounds


def audit(plan, rounds, stats, baseline):
    errors = []
    previous = baseline['rounds'] if baseline else {}
    for name, data in rounds.items():
        replay = {'restored': 'cold', 'replay': 'burst', 'replay_shared': 'shared'}.get(name)
        lengths = {'burst': BURST, 'replay': BURST, 'late': LATE}.get(name, LONG)
        full_hit = replay is not None or name == 'mixed'
        for i, row in enumerate(data):
            key = f'{name}[{i}]'
            if name in previous:
                ref = previous[name][i]
                errors.extend(f'{key}.{k}' for k in SIGNATURE if row[k] != ref[k])
            if replay and any(row[k] != rounds[replay][i][k] for k in SIGNATURE):
                errors.append(f'{key}.replay')
            n, cached = row['input_tokens'], row['cached_tokens']
            if name == 'shared':
                if cached != row['shared_prefix_tokens'] or cached >= n or cached % plan['prefill_window']:
                    errors.append(f'{key}.shared_prefix')
            elif name == 'replay_shared':
                if cached != n or row['shared_prefix_tokens']:
                    errors.append(f'{key}.replay_cache')
            elif name == 'follow':
                if not LONG[i] <= cached < n:
                    errors.append(f'{key}.continuation')
            elif (i < len(lengths) and n != lengths[i]) or cached != (n if full_hit else 0):
                errors.append(f'{key}.prefix')
            if row['packed_prefill_tokens'] + row['wave_prefill_tokens'] > n - cached:
                errors.append(f'{key}.prefill')
            if not (0 <= row['joint_accepted'] <= row['joint_proposed'] <= row['proposed'] and
                    row['joint_accepted'] <= row['accepted'] and
                    0 <= row['joint_batches'] <= min(row['verified_batches'], row['coalesced_tokens']) and
                    0 <= row['pipelined_tokens'] <= row['coalesced_tokens'] < row['output_tokens']):
                errors.append(f'{key}.verification')

    rows = [r for data in rounds.values() for r in data]
    if stats['completed'] != len(rows) or any(stats[k] for k in ('failed', 'cancelled', 'queued', 'active')):
        errors.append('requests')
    for key in ('input_tokens', 'output_tokens', 'cached_tokens', 'reasoning_tokens'):
        if stats[key] != sum(r[key] for r in rows):
            errors.append('sum.' + key)
    summary = {k: sum(r[k] for r in rows) for k in (
        'wave_prefill_tokens', 'coalesced_tokens', 'joint_batches', 'joint_proposed',
        'joint_accepted', 'pipelined_tokens')}
    for planned, observed in (('batch_decode', 'coalesced_tokens'), ('batch_verify', 'joint_batches'),
                              ('duplex', 'pipelined_tokens')):
        if plan[planned] != bool(summary[observed]):
            errors.append('coverage.' + planned)
    if 'shared' in rounds:
        shared = sum(r['shared_prefix_tokens'] for r in rounds['shared'])
        summary['shared_prefix_tokens'] = shared
        if bool(shared) != plan['share_prefix']:
            errors.append('coverage.share_prefix')
    if 'late' in rounds:
        probe = rounds['late'][-1]
        summary['late'] = dict(sent_ms=probe['sent_ms'], first_ms=probe['first_ms'],
                               scheduler_ms=round(probe['scheduler_ms'], 1),
                               waves=[r['wave_prefill_tokens'] for r in rounds['late']])
        if 'late' in previous:
            summary['late']['before_ms'] = previous['late'][-1]['first_ms']
    summary['errors'] = errors
    return summary


def run(args, server, baseline):
    plan = server.plan
    stages = [(s['gpu'], s['begin'], s['end']) for s in plan['stages']]
    print('stages', stages, 'duplex', plan['duplex'], flush=True)
    check(plan['prefix_cache'] and plan['parallel'] == args.parallel and
          plan['batch_decode'] == (args.mode != 'solo') and
          plan['batch_verify'] == (args.mode == 'verify'), 'unexpected verification plan')
    rounds = exercise(server, args.parallel, args.late, args.shared)
    stats = server.call('stats')
    summary = audit(plan, rounds, stats, baseline)
    return dict(mode=args.mode, plan=plan, summary=summary, rounds=rounds, totals=stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--ae', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--gpu', type=int, action='append', help='First device. Put further --gpu flags after --.')
    p.add_argument('--mode', choices=('solo', 'batch', 'verify'), required=True)
    p.add_argument('--shared', action='store_true', help='Fork a common document twice, then replay in reverse order')
    p.add_argument('--late', action='store_true', help='Insert a short request 120 ms into a three-client burst')
    p.add_argument('--baseline', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args, extra = p.parse_known_args()
    if args.gpu and len(args.gpu) > 1:
        p.error('put additional --gpu flags after --')
    args.gpu = args.gpu[0] if args.gpu else 0
    if args.late and args.mode == 'solo':
        p.error('--late requires batch or verify mode')
    args.parallel = 1 if args.mode == 'solo' else 4
    args.context = 8192
    args.options = ['--ram-mib', '24576', '--pinned-mib', '512', '--parallel', str(args.parallel)]
    if '--goal' not in extra:
        args.options += ['--window', '512', '--prefill-slice', '64', '--mtp', 'auto', '--lookup', '7', '--sgemm']
    if args.parallel > 1:
        args.options += ['--batch-verify' if args.mode == 'verify' else '--batch-decode',
                         '--kv-pool-tokens', '12288']
    args.options += extra
    baseline = json.loads(args.baseline.read_text(encoding='utf-8')) if args.baseline else None
    with launch(args) as live:
        report = run(args, live, baseline)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['summary']))
    check(not report['summary']['errors'], 'verification differences recorded in report')
