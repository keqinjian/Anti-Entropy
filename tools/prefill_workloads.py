"""One serial HTTP run with cold/warm reviews, document lookup and tool history.

Offline: python tools/prefill_workloads.py compare BASE.json RUN.json [RUN.json ...]
"""
import argparse
import json
from pathlib import Path
import sys
import time

if __package__:
    from .gguf_files import gguf_files
    from . import quality_gate as quality, workflow_bench as workflow
    from .compare_engines import identity
    from .local_service import launch, report_devices
    from .session_bench import material
    from .verification_work import verification_work
    from .workload_source import revision
else:
    from gguf_files import gguf_files
    import quality_gate as quality
    import workflow_bench as workflow
    from compare_engines import identity
    from local_service import launch, report_devices
    from session_bench import material
    from verification_work import verification_work
    from workload_source import revision


TASKS = ('cold', 'service', 'warm', 'clients', 'execution', 'lookup/checkpoint', 'tool/refill')
WORK = ('verified_batches', 'verified_rows', 'drafted', 'proposed', 'accepted')
DETAILS = ('lookup_batches', 'lookup_proposed', 'lookup_accepted', 'joint_batches', 'joint_proposed',
           'joint_accepted', 'repaired', 'replayed', 'flash_triple', 'flash_ahead')
EXECUTION = ('prefill_chunks', 'prefill_expert_rows', 'prefill_dense_rows', 'history_recomputed',
             'expert_layers', 'expert_device_layers', 'expert_cpu_rows')


def fixtures(rev=None, holdout_rev=None):
    tools = workflow.fixtures(31, rev, inline_ci=True)
    for label, case in [
        ('cold', tools),
        ('service', workflow.fixtures(19, rev, material=material(rev, False), inline_ci=True)),
        ('warm', tools),
        ('clients', workflow.fixtures(17, rev, material=material(rev, False, 'clients'), inline_ci=True)),
        ('execution', workflow.fixtures(29, rev, material=material(rev, False, 'execution'), inline_ci=True)),
    ]:
        yield label, dict(messages=[workflow.user(case[1])]), case
    yield 'lookup/checkpoint', *quality.checkpoint_case(holdout_rev)
    yield 'tool/refill', *quality.refill_case()


def summarize(records):
    warm = [r for name, r in records.items() if name != 'cold']
    tokens = sum(r['new_tokens'] for r in warm)
    elapsed = sum(r['engine']['prompt_ms'] for r in warm)
    decoding = [r['engine'] for r in warm if r['engine']['output_tokens'] > 1]
    steps = sum(r['output_tokens'] - 1 for r in decoding)
    decode_ms = sum(r['decode_ms'] for r in decoding)
    return dict(passed=sum(r['ok'] for r in records.values()), total=len(records),
                warm_tokens=tokens, warm_prefill_tps=tokens * 1000 / elapsed,
                warm_decode_tokens=steps, warm_decode_tps=steps * 1000 / decode_ms if decode_ms else None,
                warm_verify=verification_work(decoding, legacy_qwen=True),
                wall_ms=sum(r['total_ms'] for r in records.values()))


def check_records(records, order, cached=(), probes=()):
    if tuple(records) != order:
        raise ValueError(f'Expected tasks in order: {order}')
    if len({row['id'] for row in records.values()}) != len(records):
        raise ValueError('Duplicate request ID')
    for name, row in records.items():
        e = row['engine']
        probe = name in probes
        first = row['first_ms']
        valid_finish = ('length',) if probe else ('stop', 'tool_calls')
        valid_first = probe if first is None else first <= row['total_ms']
        if (row.get('error') or row['name'] != name or row['id'] != e['id'] or
                row['finish'] != e['reason'] or row['finish'] not in valid_finish or
                not row['input_sha256'] or not row['output_sha256'] or not valid_first or
                e['output_tokens'] <= 0 or e['prompt_ms'] <= 0 or
                (e['output_tokens'] > 1 and e['decode_ms'] <= 0)):
            raise ValueError(f'{name}: incomplete response or timing')
        hit = e['cached_tokens']
        if (hit < 0 or (hit > 0) != (name in cached) or row['new_tokens'] <= 0 or
                row['new_tokens'] + hit != e['input_tokens']):
            raise ValueError(f'{name}: inconsistent input or cache use')


def check_context(current, old, fields):
    missing = []
    for report in (old, current):
        if not report.get('ledger', True) or not report.get('drained', True):
            raise ValueError('Request ledger did not reconcile')
    for key in ('weights', 'devices', *fields):
        if not old.get(key) or not current.get(key):
            missing.append(key)
        elif old[key] != current[key]:
            raise ValueError(f'Different {key}')
    if not old.get('plan') or not current.get('plan'):
        missing.append('plan')
    else:
        if [s['gpu'] for s in old['plan']['stages']] != [s['gpu'] for s in current['plan']['stages']]:
            raise ValueError('Different GPU stage order')
        for key in ('model_id', 'context_per_lane', 'matmul', 'parallel', 'prefill_window',
                    'mtp_max', 'adaptive_mtp', 'lookup_max', 'prefix_cache', 'codec_policy'):
            if old['plan'].get(key) != current['plan'].get(key):
                raise ValueError(f'Different plan.{key}')
    binaries = [r.get('exe', {}).get('sha256') or r.get('binary') for r in (old, current)]
    if not all(binaries):
        missing.append('binary')
    return dict(missing=missing, baseline_sha256=binaries[0], candidate_sha256=binaries[1])


def draft_counts(engine):
    return [{k: v for k, v in c.items() if k != 'elapsed_ms'} for c in engine.get('draft_cost', ())]


def pair_reports(current, old, context):
    """Compare serial requests, separating answer and grade changes from work changes."""
    result = {}
    missing = context['missing']
    for name, row in current.items():
        prev = old[name]
        e, p = row['engine'], prev['engine']
        for key in ('input_sha256', 'new_tokens', 'sampling'):
            if row.get(key) != prev.get(key):
                raise ValueError(f'{name}: different {key}')
        for key in ('cached_tokens', 'max_tokens'):
            if e[key] != p[key]:
                raise ValueError(f'{name}: different {key}')
        unknown = [k for k in WORK if e.get(k) is None or p.get(k) is None]
        missing.extend(k for k in unknown if k not in missing)
        changed = [k for k in WORK + DETAILS if k not in unknown and e.get(k) != p.get(k)]
        if draft_counts(e) != draft_counts(p):
            changed.append('draft_cost')
        execution = [k for k in EXECUTION if k in e and k in p and e[k] != p[k]]
        # Queue and scheduler clocks can overlap other phases. Never add them to wall time.
        saved = {k: p[k] - e[k] if k in p and k in e else None
                 for k in ('prompt_ms', 'decode_ms', 'queue_ms', 'scheduler_ms')}
        first = None if None in (prev['first_ms'], row['first_ms']) else prev['first_ms'] - row['first_ms']
        saved.update(first_ms=first, wall_ms=prev['total_ms'] - row['total_ms'])
        result[name] = dict(prefill_gain_pct=100 * (p['prompt_ms'] / e['prompt_ms'] - 1),
                            wall_saved_ms=saved['wall_ms'], decode_saved_ms=saved['decode_ms'], saved_ms=saved,
                            same_verification=not changed if changed or not unknown else None,
                            changed_work=changed, changed_execution=execution,
                            lost=prev['ok'] and not row['ok'],
                            same_grade=(prev['ok'], prev.get('grade')) == (row['ok'], row.get('grade')),
                            same_output=(prev['output_sha256'] == row['output_sha256'] and
                                         prev['finish'] == row['finish'] and p['output_tokens'] == e['output_tokens']))

    def failed(records):
        return [name for name, r in records.items() if not r['ok']]

    def savings(names):
        clocks = [result[k]['saved_ms'] for k in names]
        return {k: round(sum(c[k] for c in clocks), 4) if all(c[k] is not None for c in clocks) else None
                for k in clocks[0]}

    # A failed task can have identical answers. Keep its cost in the full workload.
    pairing = dict(**context, baseline_failed=failed(old), failed=failed(current),
                   changed_output=[k for k, r in result.items() if not r['same_output']],
                   changed_grade=[k for k, r in result.items() if not r['same_grade']],
                   changed_work=[k for k, r in result.items() if r['changed_work']],
                   changed_execution=[k for k, r in result.items() if r['changed_execution']],
                   slower_first_ms={k: round(-r['saved_ms']['first_ms'], 2) for k, r in result.items()
                                    if (r['saved_ms']['first_ms'] or 0) < 0},
                   all_saved_ms=savings(current))
    if 'cold' in current:
        pairing['warm_saved_ms'] = savings(k for k in current if k != 'cold')
    return dict(requests=result, pairing=pairing)


def compare(current, old):
    if 'material' in current and 'material' in old and current['material'] != old['material']:
        raise ValueError('Different review or holdout material')
    for report in (current, old):
        check_records(report['requests'], TASKS)
    context = check_context(current, old, ('options',))
    return dict(exe=old['exe'], summary=summarize(old['requests']),
                **pair_reports(current['requests'], old['requests'], context))


def offline(compare):
    """Read existing reports only. A mismatched candidate must not hide later runs."""
    parser = argparse.ArgumentParser(description='Compare serial workload reports offline')
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidates', nargs='+', type=Path)
    parser.add_argument('--details', action='store_true', help='Include per-request work and timings')
    args = parser.parse_args(sys.argv[2:])
    old = json.loads(args.baseline.read_bytes())
    for path in args.candidates:
        try:
            comparison = compare(json.loads(path.read_bytes()), old)
            result = comparison['pairing']
            if args.details:
                result['requests'] = comparison['requests']
        except (KeyError, ValueError, TypeError, OSError) as exc:
            result = dict(incomparable=str(exc))
        print(json.dumps(dict(candidate=str(path), **result)))


def run(args):
    cases = list(fixtures(args.source_rev, args.holdout_rev))
    args.context = 65536
    args.options = ['--no-prefix-cache', '--seed', '1', '--window', str(args.window), '--cores', '4',
                    '--sgemm', '--matmul', args.matmul, '--mtp', args.mtp, '--lookup', '7',
                    '--projection-cache-mib', 'auto', '--ram-mib', '24576', '--vram-mib', '45056']
    records = {}
    parts = gguf_files(args.weights)
    report = dict(exe=identity(args.ae, True), weights=list(map(identity, parts)),
                  source_rev=args.source_rev, holdout_rev=args.holdout_rev, material=workflow.digest(cases),
                  options=args.options, requests=records)
    sampling = (dict(temperature=.7, top_k=args.sample_top_k, top_p=.92, seed=10266)
                if args.sample_top_k is not None else {})

    def payload(body):
        return dict(body, max_tokens=1800, reasoning_effort='off',
                    stream=True, stream_options={'include_usage': True}, **sampling)

    if args.baseline:
        # Older reports only have per-request hashes. Check those before loading the model.
        baseline = json.loads(args.baseline.read_bytes())
        for name, body, _ in cases:
            if workflow.digest(payload(body)) != baseline['requests'][name]['input_sha256']:
                raise ValueError(f'{name}: baseline input differs. Use matching sources and sampling options.')
    with launch(args) as server:
        report.update(startup_s=server.startup, plan=server.plan)
        depths = (2, 3) if args.mtp == 'auto' else (2,)
        if (server.plan['mtp_max'] not in depths or bool(server.plan['adaptive_mtp']) != (args.mtp == 'auto')
                or server.plan['lookup_max'] != 7 or server.plan['prefix_cache']):
            raise ValueError(f'Expected MTP {args.mtp}, lookup 7 and no prefix cache')
        for name, body, expected in cases:
            row, message = workflow.capture(server, time.perf_counter(), name, payload(body))
            if sampling:
                row['sampling'] = sampling
            if name == 'cold' and row.get('first_ms') is not None:
                report['startup_to_first_ms'] = round(server.startup * 1000 + row['first_ms'], 2)
            if '/' in name:
                row['grade'] = quality.assess(row, message, body, expected)
                row.pop('actual', None)
                row['ok'] = row['grade'] == 'pass'
            else:
                row['ok'] = not row.get('error') and workflow.grade('review', message, row['finish'], expected)
            records[name] = row
        _, drained, balanced = workflow.ledger_check(server, records)
    if not drained or not balanced:
        raise ValueError('Request ledger mismatch')
    for name, r in records.items():
        e = r['engine']
        if e['prefill_tps'] is None or (e['output_tokens']>1 and e['decode_tps'] is None):
            args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
            raise ValueError(f"{name}: missing timings ({r.get('error') or e['reason']})")
        print(name, r['ok'], r['new_tokens'], e['output_tokens'], round(e['prefill_tps']),
              round(e['decode_tps'], 1) if e['decode_tps'] is not None else None,
              r['first_ms'], r['total_ms'], flush=True)
    try:
        check_records(records, TASKS)
        report['devices'] = report_devices(args.ae, server.plan)
        report['summary'] = summarize(records)
        print(report['summary'])
        if args.baseline:
            report['comparison'] = compare(report, baseline)
            print(report['comparison']['pairing'])
    finally:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    if sys.argv[1:2] == ['compare']:
        sys.exit(offline(compare))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ae', required=True, type=Path)
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--source-rev', type=revision,
                        help='Read local review inputs by default. Use f690ce3 for the historical reviews.')
    parser.add_argument('--holdout-rev', type=revision,
                        help='Read local lookup inputs by default. Use 99f7296 for the historical lookup.')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--matmul', default='progressive')
    parser.add_argument('--window', type=int, default=4096)
    parser.add_argument('--mtp', choices=('2', 'auto'), default='2')
    parser.add_argument('--sample-top-k', type=int, metavar='K',
                        help='Sample at temperature 0.7, top_p 0.92 and seed 10266 (0 for unbounded K)')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.sample_top_k is not None and args.sample_top_k < 0:
        parser.error('--sample-top-k must be nonnegative')
    if args.baseline and args.out.resolve() == args.baseline.resolve():
        parser.error('Choose a separate --out path')
    run(args)
