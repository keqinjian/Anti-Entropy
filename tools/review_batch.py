"""Measure useful throughput on concurrent CI reviews with independent answers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from threading import Barrier, Lock
import time

if __package__:
    from . import session_overlap, workflow_bench as wf
    from .local_service import launch, report_devices
else:
    import session_overlap
    import workflow_bench as wf
    from local_service import launch, report_devices


SEEDS = (47, 203, 31, 19, 59, 82, 108, 142)
SHORT = ('config', 'budget')


def short_request(service, case, origin, name, target, object_config):
    question, expected = case[-1][name]
    time.sleep(max(0, target-time.perf_counter()))
    if name == 'config' and object_config:
        question, expected = object_config
        body = dict(messages=[wf.user(question)], max_tokens=wf.LIMIT[name], stream=True,
                    reasoning_effort='off', stream_options={'include_usage': True},
                    response_format=session_overlap.OBJECT_FORMATS[name])
        row, answer = wf.capture(service, origin, name, body)
        if row['finish'] == 'stop' and not row.get('error') and not answer.get('tool_calls'):
            try:
                row['ok'] = wf.digest(json.loads(answer['content'])) == wf.digest(expected)
                if not row['ok']:
                    row['mismatch'] = 'wrong_result'
            except ValueError:
                row['mismatch'] = 'invalid_json'
    else:
        row, _ = wf.request(service, case, origin, name, [wf.user(question)])
    row.update(scheduled_ms=wf.ms(target-origin), expected=expected)
    return row


def exercise(service, width, arrivals_ms=None, *, insert_ms=None, json_object=False, audit_counts=False):
    mixed = insert_ms is not None
    count = width - len(SHORT) if mixed else width
    cases = [wf.fixtures(seed, material='', inline_ci=True) for seed in SEEDS[:count]]
    identifiers = {c[0] for c in cases}
    visible = [None] * count if audit_counts else None
    arrivals_ms = arrivals_ms or [0]*count
    object_config = session_overlap.fixtures(SEEDS[0], '', json_object=True)[1]['config'] if json_object else None
    jobs, lock = {}, Lock()
    origin = 0

    def release():
        nonlocal origin
        origin = time.perf_counter()

    barrier = Barrier(count, action=release)

    def insert(first):
        # Several reviews can start streaming together. Arm both short clients once.
        with lock:
            if not jobs:
                target = first + insert_ms/1000
                for name in SHORT:
                    jobs[name] = pool.submit(short_request, service, cases[0], origin, name, target, object_config)

    def review(index):
        case = cases[index]
        run, prompt = case[:2]
        body = dict(messages=[wf.user(prompt)], max_tokens=wf.LIMIT['review'], temperature=0,
                    reasoning_effort='off', stream=True, stream_options={'include_usage': True})
        barrier.wait()
        delay = origin + arrivals_ms[index]/1000 - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        row, answer = wf.capture(service, origin, f'review-{index}', body, on_text=insert if mixed else None)
        row['scheduled_ms'] = arrivals_ms[index]
        if not row.get('error'):
            if visible is not None:
                visible[index] = answer['content']
            row['ok'] = wf.grade('review', answer, row['finish'], case)
            if any(other in answer['content'] for other in identifiers - {run}):
                row.update(ok=False, mismatch='other_ci_run')
            elif not row['ok']:
                row['mismatch'] = wf.mismatch('review', answer, row['finish'], case)
        return row

    with ThreadPoolExecutor(width) as pool:
        rows = {row['name']: row for row in pool.map(review, range(count))}
        rows.update({name: job.result() for name, job in jobs.items()})
    totals, drained, balanced = wf.ledger_check(service, rows)
    summary = dict(drained=drained, balanced=balanced)
    if mixed:
        summary.update(delay_after_first_ms=insert_ms, json_object=json_object)
    report = analyze(dict(requests=rows, totals=totals, summary=summary))
    if visible is not None:
        # This diagnostic runs after all clocks stop. Do not store the replies.
        if __package__:
            from . import review_facts
        else:
            import review_facts
        report['review_counts'] = review_facts.aggregate({
            f'review-{i}': review_facts.audit(cases[i][1], text or '')
            for i, text in enumerate(visible)
        })
    return report


def timing(rows):
    first = [r['first_ms'] for r in rows if r['first_ms'] is not None]
    return dict(count=len(rows), min_ttft_ms=min(first, default=None), max_ttft_ms=max(first, default=None),
                max_p95_ms=peak(rows, 'p95_gap_ms'), max_gap_ms=peak(rows, 'max_gap_ms'))


def peak(rows, key):
    return max((r[key] for r in rows if r.get(key) is not None), default=None)


def prefill_kind(steps):
    # prefill_chunks is run-length encoded as (rows, consecutive steps).
    if not steps:
        return 'unknown'
    if sum(count for _, count in steps) == 1:
        return 'whole'
    return 'split_1024' if steps[0][0] == 1024 else 'other_split'


def insertion_timing(requests, summary, received):
    if not all(k in requests for k in SHORT):
        summary['failed']['schedule'] = 'no_visible_review'
        return
    overlap = None
    if len(received) == len(requests):
        first_end = min(r['engine']['end_at_ms'] for r in requests.values())
        overlap = round(max(0, first_end - max(received.values())), 3)
    late = {k: requests[k].get('engine', {}).get('decoding_on_arrival') for k in SHORT}
    summary.update(overlap_ms=overlap, short_during_decode=late,
                   long=timing([r for k, r in requests.items() if k not in SHORT]),
                   short={k: {f: requests[k][f] for f in ('sent_ms', 'first_ms', 'total_ms', 'ok')} for k in SHORT})
    if not (overlap and all(late.values())):
        summary['failed']['schedule'] = 'missing_eight_way_overlap_or_late_decode'


def analyze(report):
    """Use the same clocks and scoring for live runs and saved M5y reports."""
    requests, totals, summary = report['requests'], report['totals'], report['summary']
    inputs, outputs, failures = wf.graded_requests(requests, summary)
    report.update(scenario_sha256=wf.digest(inputs), answers=outputs)
    rows = list(requests.values())
    sent = min(r['start_ms'] for r in rows)
    wall = max(r['end_ms'] for r in rows) - sent
    engines = [r['engine'] for r in rows if 'engine' in r]
    # The server and client have independent origins. Compare spreads on each clock.
    received = {e['id']: e['end_at_ms'] - e['total_ms'] for e in engines if 'end_at_ms' in e}
    earliest = min(received.values(), default=None)
    chunks, groups = {}, {}
    for r in rows:
        engine = r.get('engine', {})
        r['sent_ms'] = round(r['start_ms'] - sent, 2)
        r['visible_ms'] = round(r['sent_ms'] + r['first_ms'], 2) if r['first_ms'] is not None else None
        if r.get('id') in received:
            r['received_ms'] = round(received[r['id']] - earliest, 2)
        kind = prefill_kind(engine.get('prefill_chunks'))
        chunks.setdefault(kind, []).append(r)
        groups.setdefault(r.get('scheduled_ms', 0), []).append(r)

    def counter(key):
        return sum(e.get(key, 0) for e in engines)

    first = [r['visible_ms'] for r in rows if r['visible_ms'] is not None]
    good = [r['engine']['output_tokens'] for name, r in requests.items() if name not in failures]
    merged = counter('coalesced_tokens')
    valid = summary['balanced'] and summary['drained']
    # Late, failed and truncated writers still count towards wall time.
    summary.update(wall_ms=round(wall, 2), total=len(rows), passed=len(good), failed=failures,
                   natural_stops=sum(r['finish'] == 'stop' for r in rows),
                   output_tokens=totals['output_tokens'], qualified_tokens=sum(good),
                   tps=round(1000*totals['output_tokens']/wall, 2),
                   qualified_tps=round(1000*sum(good)/wall, 2) if valid else None,
                   sent_span_ms=max(r['sent_ms'] for r in rows),
                   received_span_ms=round(max(received.values()) - earliest, 2) if len(received) == len(rows) else None,
                   last_first_ms=max(first) if len(first) == len(rows) else None,
                   max_ttft_ms=peak(rows, 'first_ms') if len(first) == len(rows) else None,
                   max_p95_ms=peak(rows, 'p95_gap_ms'), max_gap_ms=peak(rows, 'max_gap_ms'),
                   arrival_groups=[dict(scheduled_ms=t, **timing(batch)) for t, batch in sorted(groups.items())],
                   prefill={kind: timing(batch) for kind, batch in chunks.items()},
                   decoding_on_arrival=counter('decoding_on_arrival'), max_kv_wait_ms=peak(engines, 'kv_wait_ms'),
                   new_tokens=totals['input_tokens'] - totals['cached_tokens'],
                   cached_tokens=totals['cached_tokens'], shared_prefix_tokens=counter('shared_prefix_tokens'),
                   packed_prefill_tokens=counter('packed_prefill_tokens'),
                   wave_prefill_tokens=counter('wave_prefill_tokens'), coalesced_tokens=merged,
                   rows_per_coalesced_token=round(counter('coalesced_rows')/merged, 2) if merged else None,
                   joint_participations=counter('joint_batches'),
                   joint_proposed=counter('joint_proposed'), joint_accepted=counter('joint_accepted'))
    if 'delay_after_first_ms' in summary:
        insertion_timing(requests, summary, received)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ('ae', 'weights', 'out'):
        parser.add_argument('--'+key, type=Path)
    parser.add_argument('--analyze', type=Path, help='Analyze a saved review batch offline, optionally writing --out')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=16384)
    parser.add_argument('--parallel', type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument('--prefix-cache', action='store_true',
                        help='Keep the service prefix cache enabled on a fresh instance, as in Studio')
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument('--arrivals-ms', type=lambda s: list(map(float, s.split(','))),
                          help='Per-lane offsets from the common barrier, e.g. 0,0,0,0,50,50,50,50')
    schedule.add_argument('--insert-ms', type=int,
                          help='Send config and budget this many ms after the first visible text of six reviews')
    parser.add_argument('--json-object', action='store_true',
                        help='Use the session_overlap JSON object task for config only, with --insert-ms')
    parser.add_argument('--audit-counts', action='store_true',
                        help='Check explicit CI pass/fail counts after timing, separate from the task grade')
    parser.add_argument('options', nargs=argparse.REMAINDER, help='Put additional serve options after --')
    args = parser.parse_args()
    if args.analyze:
        if args.ae or args.weights or args.arrivals_ms or args.options or args.insert_ms is not None or args.json_object or args.prefix_cache or args.audit_counts:
            parser.error('--analyze takes a saved report and optional --out')
        report = json.loads(args.analyze.read_text(encoding='utf-8'))
        # Early mixed traces bundle an independent four-review run and the launch plan.
        analyze(report.get('mixed8', report))
    else:
        if not (args.ae and args.weights and args.out):
            parser.error('a live run requires --ae, --weights and --out')
        times = args.arrivals_ms
        if times and (len(times) != args.parallel or not all(map(math.isfinite, times)) or min(times) != 0):
            parser.error('--arrivals-ms needs one finite offset per lane with minimum zero')
        if args.insert_ms is not None and (args.parallel != 8 or args.insert_ms < 0):
            parser.error('--insert-ms requires --parallel 8 and a nonnegative delay')
        if args.json_object and args.insert_ms is None:
            parser.error('--json-object requires --insert-ms')
        if args.prefix_cache and '--no-prefix-cache' in args.options:
            parser.error('conflicting prefix cache settings')
        args.options = ['--parallel', str(args.parallel), *args.options]
        if not args.prefix_cache:
            args.options.append('--no-prefix-cache')
        with launch(args) as service:
            report = exercise(service, args.parallel, times, insert_ms=args.insert_ms, json_object=args.json_object,
                              audit_counts=args.audit_counts)
        report.update(ae=wf.identity(args.ae, True), plan=service.plan, startup_s=service.startup,
                      context=args.context, gpu=args.gpu, options=args.options,
                      devices=report_devices(args.ae, service.plan))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    summary = report.get('mixed8', report)['summary']
    print(json.dumps(summary))
    if 'review_counts' in report:
        print('CI counts:', json.dumps(report['review_counts']['counts']))
    return 2 if summary['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
