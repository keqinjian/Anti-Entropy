"""Pair Qwen4 prefill and live-writer latency on a private SSE service."""
import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
import time

if __package__:
    from . import review_batch, review_facts, session_overlap, workflow_bench as wf
    from .local_service import report_devices
else:
    import review_batch
    import review_facts
    import session_overlap
    import workflow_bench as wf
    from local_service import report_devices


SHORT = ('config', 'budget')
INSPECT = ('inspect-a', 'inspect-b')
REFILL = ('refill-a', 'refill-b')
PLANNED = ('main', *SHORT, *INSPECT, *REFILL, 'live')
DELAYS = dict(cold=60, inspect=40, refill=wf.TOOL_MS, live=100)
BURSTS = dict(cold=(100, 140, 180, 220, 260), live=(160, 220, 280, 340, 400))
WRITERS = ('main', 'peer')
DUAL_DELAY = 140
MIXED = ('mixed_prefill_tokens', 'mixed_decode_rows', 'mixed_turns')


def arrivals(pressure):
    if not pressure:
        return {}
    return {f'{group}-{i}': delay for group, times in BURSTS.items() for i, delay in enumerate(times)}


def review(server, origin, name, case, first, other=None):
    body = dict(messages=[wf.user(case[1])], max_tokens=wf.LIMIT['review'], stream=True,
                stream_options={'include_usage': True}, reasoning_effort='off')
    try:
        row, answer = wf.capture(server, origin, name, body, first.set_result)
        row['ok'] = 'error' not in row and wf.grade('review', answer, row['finish'], case)
        if other and other in answer['content']:
            row.update(ok=False, mismatch='other_ci_run')
        return row, answer['content']
    finally:
        if not first.done():
            first.set_result(None)


def dual_writer(server, seed, arriving=False):
    material = wf.source('tools/local_service.py', None) if arriving else ''
    cases = [wf.fixtures(seed+i, material=source, inline_ci=True) for i, source in enumerate(('', material))]
    first = [Future(), Future()]
    origin = time.perf_counter()
    with ThreadPoolExecutor(2) as pool:
        jobs, due = {}, None
        for i, name in enumerate(WRITERS):
            if arriving and name == 'peer' and (at := first[0].result()) is not None:
                due = at + DUAL_DELAY/1000
                time.sleep(max(0, due-time.perf_counter()))
            jobs[name] = pool.submit(review, server, origin, name, cases[i], first[i], cases[1-i][0])
        visible = [f.result() for f in first]
        rows = {}
        if not arriving and None not in visible:
            target = max(visible) + DUAL_DELAY/1000
            rows['live'] = review_batch.short_request(server, cases[0], origin, 'budget', target, None)
            rows['live']['name'] = 'live'
        rows.update({name: job.result()[0] for name, job in jobs.items()})
        if due is not None:
            rows['peer']['scheduled_ms'] = wf.ms(due-origin)
    stats, drained, balanced = wf.ledger_check(server, rows)
    facts = review_facts.aggregate({name: review_facts.audit(case[1], jobs[name].result()[1])
                                    for name, case in zip(WRITERS, cases)})
    mode = dict(arriving_review=True, clients=2) if arriving else dict(dual_writer=True, clients=3)
    return dict(requests=rows, totals=stats, **mode,
                summary=dict(drained=drained, balanced=balanced), review_counts=facts)


def exercise(server, seed, pressure=False):
    main = wf.fixtures(seed, material=wf.source('tools/local_service.py', None), inline_ci=True)
    cases = [wf.fixtures(seed+i, material='') for i in (1, 2)]
    config = session_overlap.fixtures(seed, '', json_object=True)[1]['config']
    runs = {c[0] for c in [main, *cases]}
    extra = arrivals(pressure)
    first, rows = Future(), {}
    origin = time.perf_counter()

    def tool(name, case, history, target):
        time.sleep(max(0, target-time.perf_counter()))
        kind = 'inspect' if name in INSPECT else 'review'
        row, answer = wf.request(server, case, origin, kind, history)
        row.update(name=name, scheduled_ms=wf.ms(target-origin))
        if any(other in answer['content'] for other in runs-{case[0]}):
            row.update(ok=False, mismatch='other_ci_run')
        return row, answer

    def burst(group, anchor):
        for i, (name, delay) in enumerate(extra.items()):
            if not name.startswith(group+'-'):
                continue
            total, used = 48+8*i, 8+(seed+3*i)%19
            prompt = f'机器有 {total} GiB 显存，要为其它服务保留 {used} GiB。剩下多少 GiB？只答数字。'
            case = (*main[:-1], {'budget': (prompt, total-used)})
            probes[name] = pool.submit(review_batch.short_request, server, case, origin, 'budget',
                                       anchor+delay/1000, None)

    # The main stream and both short probes can still be open when the two
    # tool calls are due. Let the service handle admission at that instant.
    clients = 10 if pressure else 5
    with ThreadPoolExecutor(clients) as pool:
        writer = pool.submit(review, server, origin, 'main', main, first)
        arrival = origin+DELAYS['cold']/1000
        probes = {k: pool.submit(review_batch.short_request, server, main, origin, k, arrival, config)
                  for k in SHORT}
        burst('cold', origin)
        if (visible := first.result()) is not None:
            # Both tools return at the same fence. Replay the actual call IDs and
            # arguments. A failed tool never gets a synthetic successful follow-up.
            histories = [[wf.user(case[1])] for case in cases]
            start = visible+DELAYS['inspect']/1000
            calls = [pool.submit(tool, name, case, history, start)
                     for name, case, history in zip(INSPECT, cases, histories)]
            for name, job, case, history in zip(INSPECT, calls, cases, histories):
                row, answer = job.result()
                rows[name] = row
                if row['ok']:
                    history.extend([answer, dict(role='tool', tool_call_id=answer['tool_calls'][0]['id'],
                                                 content=case[2])])
            resume = time.perf_counter()+DELAYS['refill']/1000
            jobs = {name: pool.submit(tool, name, case, history, resume)
                    for name, case, history in zip(REFILL, cases, histories) if len(history) == 3}
            probes['live'] = pool.submit(review_batch.short_request, server, cases[0], origin, 'budget',
                                         resume+DELAYS['live']/1000, None)
            burst('live', resume)
            rows.update({name: job.result()[0] for name, job in jobs.items()})
        rows['main'] = writer.result()[0]
        for name, job in probes.items():
            rows[name] = job.result()
            rows[name]['name'] = name
    stats, drained, balanced = wf.ledger_check(server, rows)
    return dict(requests=rows, totals=stats, pressure=pressure, clients=clients,
                summary=dict(drained=drained, balanced=balanced))


def before_main(rows, cold):
    """Count complete short answers on the server's model-token clock, including stop."""
    first = rows['main'].get('engine', {}).get('first_sequence')
    if not first:
        return None
    engines = [rows[k]['engine'] for k in cold if 'engine' in rows[k]]
    done = [e for e in engines if e['first_at_ms'] is not None and e['end_sequence'] < first]
    # This envelope includes waits and other lanes. Summing decode_ms would
    # double-count overlapping streams and would not measure GPU occupancy.
    span = max(e['end_at_ms'] for e in done)-min(e['first_at_ms'] for e in done) if done else 0
    return dict(main_first_sequence=first, completed=len(done),
                decode_tokens=sum(e['output_tokens']-1 for e in done),
                coalesced_tokens=sum(e['coalesced_tokens'] for e in done),
                verification_participations=sum(e['verified_batches'] for e in done),
                decode_span_ms=round(span, 2))


def replica_timing(rows):
    """Use client clocks for the last reply on each replica, including failures."""
    groups = {}
    for name, row in rows.items():
        replica = row.get('engine', {}).get('replica')
        if replica is None:
            return {}
        groups.setdefault(replica, {})[name] = row
    origin = min(r['start_ms'] for r in rows.values())
    done = max(r['end_ms'] for r in rows.values())
    times = []
    for replica, group in sorted(groups.items()):
        last = max(r['end_ms'] for r in group.values())
        engines = [r['engine'] for r in group.values()]
        times.append(dict(replica=replica, requests=sorted(group, key=lambda k: group[k]['start_ms']),
                          new_tokens=sum(e['input_tokens']-e['cached_tokens'] for e in engines),
                          output_tokens=sum(e['output_tokens'] for e in engines),
                          max_ttft_ms=review_batch.peak(group.values(), 'first_ms'),
                          max_gap_ms=review_batch.peak(group.values(), 'max_gap_ms'),
                          last_end_ms=round(last-origin, 2), idle_at_end_ms=round(done-last, 2)))
    # With three or more replicas only the last survivor contributes here.
    idle = sorted(g['idle_at_end_ms'] for g in times)
    return dict(replicas=times, replica_tail_ms=idle[1] if len(idle) > 1 else None)


def summarize(report):
    rows, summary = report['requests'], report['summary']
    dual, arriving = report.get('dual_writer'), report.get('arriving_review')
    extra = arrivals(report.get('pressure'))
    cold = (*SHORT, *(k for k in extra if k.startswith('cold-')))
    live = ('live', *(k for k in extra if k.startswith('live-')))
    planned = (*WRITERS, 'live') if dual else (*PLANNED, *extra)
    if arriving:
        planned = WRITERS
    inputs, outputs, failed = wf.graded_requests(rows, summary)
    for missing in set(planned)-rows.keys():
        failed[missing] = 'skipped'
    report.update(inputs=inputs, answers=outputs)
    engines = [r['engine'] for r in rows.values() if 'engine' in r]
    counters = ('cached_tokens', 'shared_prefix_tokens', 'packed_prefill_tokens', 'coalesced_tokens',
                'coalesced_rows', 'expert_h2d_bytes', 'expert_panel_reuse_bytes', *MIXED)
    summary['counts'] = {k: sum(e[k] for e in engines) for k in counters if engines and all(k in e for e in engines)}
    ends = sorted(row['end_ms'] for row in rows.values())
    wall = round(ends[-1]-min(row['start_ms'] for row in rows.values()), 2)
    primary = rows['main']
    completed = sum(name not in failed for name in rows)
    summary.update(**replica_timing(rows), passed=completed, planned=len(planned), failures=failed, wall_ms=wall,
                   tasks_per_s=round(1000*completed/wall, 3), tail_ms=round(ends[-1]-ends[-2], 2),
                   main_ms=primary['total_ms'], main_first_ms=primary['first_ms'],
                   main_p95_ms=primary['p95_gap_ms'], main_gap_ms=primary['max_gap_ms'])
    summary['max_start_lag_ms'] = round(max((r['start_ms']-r['scheduled_ms'] for r in rows.values()
                                             if 'scheduled_ms' in r), default=0), 2)
    if dual or arriving:
        peer = rows['peer']
        probe = peer if arriving else rows.get('live', {})
        writers = (primary,) if arriving else (primary, peer)
        start = probe.get('start_ms')
        overlap = start is not None and all(
            r['first_ms'] is not None and r['start_ms']+r['first_ms'] < start < r['start_ms']+r['last_ms']
            for r in writers)
        if arriving:
            overlap = overlap and peer.get('engine', {}).get('decoding_on_arrival', False)
            summary.update(peer_ms=peer['total_ms'], peer_new_tokens=peer.get('new_tokens'),
                           review_counts=report['review_counts']['counts'])
        else:
            summary.update(live_first_ms=probe.get('first_ms'), live_total_ms=probe.get('total_ms'))
        summary.update(peer_first_ms=peer['first_ms'], peer_gap_ms=peer['max_gap_ms'],
                       during_text=overlap,
                       mixed_writers=sum(r.get('engine', {}).get('mixed_decode_rows', 0) > 0 for r in writers))
        if not overlap:
            failed['schedule'] = 'missing_main_overlap' if arriving else 'missing_two_writer_overlap'
        return summary
    summary['cold_packed_tokens'] = sum(rows[k].get('engine', {}).get('packed_prefill_tokens', 0)
                                        for k in cold)
    # All requests share one account and its emission counter, even when
    # separate replicas run the short answers and the main review.
    summary['before_main'] = before_main(rows, cold)
    summary['cold_max_gap_ms'] = max((rows[k]['max_gap_ms'] for k in cold if rows[k]['max_gap_ms'] is not None),
                                      default=None)
    for group, names in [('cold', cold), ('live', live), ('refill', REFILL)]:
        for key in ('first_ms', 'total_ms'):
            values = [rows.get(name, {}).get(key) for name in names]
            summary[group+'_'+key] = max(values) if None not in values else None
            if extra and len(names) > 2:
                summary[group+'_median_'+key] = round(median(values), 2) if None not in values else None
    if primary['first_ms'] is not None:
        start = primary['start_ms']+primary['first_ms']
        end = primary['start_ms']+primary['last_ms']
        summary['during_read'] = all(primary['start_ms'] < rows[k]['start_ms'] < start for k in cold)
        summary['finished_before_main_text'] = sum(rows[k]['end_ms'] < start for k in cold)
        summary['during_text'] = all(k in rows and start < rows[k]['start_ms'] < end for k in (*REFILL, *live))
    return summary


def compare(report, base):
    a, b = base['summary'], report['summary']
    mismatch = [k for k in ('scenario_sha256', 'weights', 'devices', 'options', 'gpu', 'context')
                if report[k] != base[k] or (k in ('weights', 'devices') and not report[k])]
    for k in ('parallel', 'matmul', 'codec_policy', 'batch_verify', 'prefill_window', 'prefill_slice', 'prefill_buffer_bytes',
              'mtp_max', 'adaptive_mtp', 'lookup_max', 'prefix_cache', 'context_per_lane', 'kv_pool_tokens'):
        if report['plan'].get(k) != base['plan'].get(k):
            mismatch.append('plan/'+k)
    for key in ('inputs', 'answers'):
        mismatch.extend(f'{key}/{n}' for n in sorted(report[key].keys() | base[key].keys())
                        if report[key].get(n) != base[key].get(n))
    checks = ('during_text', 'drained', 'balanced')
    arriving = report.get('arriving_review')
    paired = report.get('dual_writer') or arriving
    if not paired:
        checks += ('during_read',)
    for key in checks:
        if not (a.get(key) and b.get(key)):
            mismatch.append(key)
    valid = not (mismatch or a['failures'] or b['failures'])
    delta = {k: round(b[k]-v, 2) for k, v in a.items() if k.endswith('_ms') and None not in (v, b.get(k))}
    limits = ['main_first_ms', 'main_gap_ms', 'main_ms' if arriving else 'live_first_ms']
    limits += ['peer_first_ms', 'peer_gap_ms'] if paired else ['cold_first_ms']
    misses = [k for k in limits if k not in delta or delta[k] > max(10., .05*a[k])]
    # A prompt can give the same tool call in a different packed shape,
    # yet leave a numerically different cached prefix for its continuation.
    packing = {}
    for name in sorted(report['requests'].keys() & base['requests'].keys()):
        pair = [r['requests'][name].get('engine', {}).get('packed_prefill_tokens') for r in (base, report)]
        if pair[0] != pair[1]:
            packing[name] = pair
    same_binary = report['ae']['sha256'] == base['ae']['sha256']
    return dict(comparable=valid, same_binary=same_binary, mismatch=mismatch, observed_delta_ms=delta,
                interaction_misses=misses, packed_prefill_changes=packing,
                saved_pct={k: round(-100*d/a[k], 2) for k, d in delta.items() if a[k]} if valid else None)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ('ae', 'weights', 'out'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--context', type=int, default=8192)
    p.add_argument('--case', type=int, default=47)
    p.add_argument('--baseline', type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--pressure', action='store_true', help='Eight lanes, seven short reads and six live probes')
    mode.add_argument('--dual-writer', action='store_true',
                      help='Send a short question 140 ms after both independent reviews become visible')
    mode.add_argument('--arriving-review', action='store_true',
                      help='Start a long review 140 ms after the first review becomes visible')
    p.add_argument('--require-mixed', action='store_true', help='Require mixed prefill and decode work')
    p.add_argument('options', nargs=argparse.REMAINDER)
    args = p.parse_args()
    parallel = 2 if args.arriving_review else (8 if args.pressure else 4)
    args.options = ['--parallel', str(parallel), *args.options]
    base = json.loads(args.baseline.read_text(encoding='utf-8')) if args.baseline else None
    with wf.launch(args) as server:
        plan = server.plan or {}
        if not (plan.get('batch_decode') and (plan.get('replicas') or
                (plan.get('prefill_buffer_bytes') and len(plan['stages']) == 1))):
            raise RuntimeError('Use resident replicas or a single-stage --batch-verify plan with prefill buffers.')
        if args.arriving_review:
            report = dual_writer(server, args.case, arriving=True)
            schedule, planned = {'after_main': DUAL_DELAY}, WRITERS
        elif args.dual_writer:
            report = dual_writer(server, args.case)
            schedule, planned = {'after_both': DUAL_DELAY}, (*WRITERS, 'live')
        else:
            report = exercise(server, args.case, args.pressure)
            schedule, planned = {**DELAYS, **arrivals(args.pressure)}, PLANNED
    scenario = wf.digest([args.case, schedule, wf.TOOL, wf.LIMIT, planned, report['clients']])
    report.update(format='ae.deadline.v2', scenario_sha256=scenario, case=args.case, delays_ms=schedule,
                  startup_s=server.startup, plan=server.plan, gpu=args.gpu, context=args.context,
                  options=args.options, ae=wf.identity(args.ae, True),
                  weights=[wf.identity(f) for f in wf.gguf_files(args.weights)],
                  devices=report_devices(args.ae, server.plan))
    summary = summarize(report)
    if args.require_mixed:
        hit = all(summary['counts'].get(k, 0) > 0 for k in MIXED)
        if args.dual_writer:
            probe = report['requests'].get('live', {}).get('engine', {})
            hit = hit and probe.get('mixed_prefill_tokens', 0) > 0 and summary['mixed_writers'] > 0
        elif args.arriving_review:
            main, peer = (report['requests'][k].get('engine', {}) for k in WRITERS)
            hit = (hit and main.get('mixed_decode_rows', 0) >= peer.get('mixed_turns', 0) > 1
                   and peer.get('mixed_prefill_tokens') == summary['peer_new_tokens'])
        if not hit:
            summary['failures']['mixed'] = 'no_mixed_work'
    if base:
        report['comparison'] = compare(report, base)
        print(json.dumps(report['comparison']))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary))
    return 2 if summary['failures'] or (base and not report['comparison']['comparable']) else 0


if __name__ == '__main__':
    raise SystemExit(main())
