"""Run Flash's fixed long review with a second account's natural, late JSON answer.

Use --late-ms 80 --long-limit 1800, then repeat with --reference BASE.json
and optionally --require-early. Pass engine flags after -- as in flash_pair.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import flash_history as history
import flash_pair as pair
import flash_service as flash
from throughput_service import check


AUDIT = """排班器要部署一份新的推理服务。下面是一次设备状态快照，每行表示一张卡，空闲显存单位是 GiB，温度单位是摄氏度。
只考虑状态为 ready、温度低于 75 度、空闲显存至少 16 GiB 的卡。在这些卡中选择空闲显存最多的一张。
只输出一个 JSON 对象，键为 node（字符串）、gpu（整数）和 free_gib（整数）。从所选记录原样取值。不要代码围栏、单位或说明。
node,gpu,free_gib,temp,state
edge-01,0,24,72,ready
edge-01,1,41,65,drain
edge-02,2,32,60,ready
edge-03,1,44,81,ready
edge-03,3,28,56,ready
edge-04,0,15,42,ready
edge-05,1,34,69,ready
edge-06,0,48,55,offline
edge-07,3,17,68,ready
edge-08,2,22,64,ready
edge-09,0,39,61,ready
edge-10,1,12,43,ready
edge-11,3,23,72,drain
edge-12,1,37,56,ready
edge-13,0,24,60,ready
edge-14,2,42,76,ready
edge-14,3,30,59,ready
edge-15,2,46,51,offline
edge-16,0,27,63,ready
edge-17,1,20,50,ready"""
EXPECTED = dict(node='edge-09', gpu=0, free_gib=39)


def valid_audit(text):
    try:
        obj = history.parse(text)
    except ValueError:
        return False
    return obj == EXPECTED and all(type(obj[k]) is int for k in ('gpu', 'free_gib'))


def exercise(args, clients):
    lead, guest = clients['zh'], clients['code']
    case = history.tasks()[0]
    _, sampling = history.payload(case, 0, [])
    totals, recovered = {}, None
    with ThreadPoolExecutor(2) as pool:
        origin = time.perf_counter()
        first = pool.submit(flash.stream_text, lead, 'review', case[1], args.long_limit,
                            origin=origin, sampling=sampling)
        ticket = flash.ticket(lead, first, 'running', delay_ms=args.late_ms)
        second = pool.submit(flash.stream_text, guest, 'audit', AUDIT, args.long_limit,
                             origin=origin, cancelling=bool(args.cancel_after))
        if args.cancel_after:
            target = flash.ticket(guest, second, 'running', min_tokens=args.cancel_after)
            start = 1000 * (time.perf_counter() - origin)
            guest.call('requests/' + target['id'] + '/cancel', {}, 202)
        review, totals['review'], _ = first.result()
        audit, totals['audit'], _ = second.result()
    check(review['id'] == ticket['id'], 'unexpected lead request')
    if args.cancel_after:
        check(audit['id'] == target['id'] and audit['output_tokens'] >= args.cancel_after, 'wrong cancelled stream')
        audit['cancel_to_done_ms'] = round(audit['client_end_ms'] - start, 2)
        recovered = pair.recovery(guest, audit, AUDIT)
        totals['audit'] = flash.totals(guest, [audit, recovered])
    return dict(records=[review, audit], totals=totals, visitor=None, recovered=recovered)


def grade(args, report):
    owner, guest = rows = report['records']
    owner['coverage_ok'] = owner['reason'] == 'stop' and history.valid('review', owner['answer'])
    guest['coverage_ok'] = (guest['reason'] == 'stop' and 8 <= guest['output_tokens'] <= 50
                            and valid_audit(guest['answer']))
    summary = pair.summarize(args, report)
    failures = summary['failures']
    if owner['input_tokens'] != 20990 or not owner['coverage_ok']:
        failures.append('long_review')
    if not 300 <= guest['input_tokens'] <= 600 or (not args.cancel_after and not guest['coverage_ok']):
        failures.append('short_audit')
    if args.cancel_after:
        flash.prefill_tiles(guest, report['plan'])
        if guest['reason'] != 'cancelled' or guest['output_tokens'] < args.cancel_after:
            failures.append('cancel_target')
        summary.update(recovery_ok=report['recovered']['ok'], cancel_to_done_ms=guest['cancel_to_done_ms'])
    for r in rows:
        r['visible_at_ms'] = round(r['arrival_ms'] + r['client_first_ms'], 2)
        r['done_at_ms'] = round(r['client_end_ms'] - owner['client_start_ms'], 2)
    if not (0 < guest['arrival_ms'] < owner['visible_at_ms'] and
            owner['received_ms'] < guest['received_ms'] < owner['first_at_ms']):
        failures.append('late_arrival')
    # No shared decode tokens are expected if the short answer already finished.
    early = (guest['received_ms'] < guest['first_at_ms'] < guest['end_at_ms'] < owner['first_at_ms']
             and guest['done_at_ms'] < owner['visible_at_ms'])
    mark = owner.get('flash_prefix', {})
    preempted = owner.get('flash_checkpoint', {}).get('prefill_pauses', 0)
    cold_guest = (summary['duet'] and early and owner['scheduler_ms'] > 0 and not summary['pipeline']
                  and not preempted and mark.get('cuts', 0) > 0)
    summary.update(short_finished_first=early, cold_guest=cold_guest, prefix=mark,
                   first_at_ms=[r['visible_at_ms'] for r in rows], done_at_ms=[r['done_at_ms'] for r in rows],
                   arrival_ms=guest['arrival_ms'], review_ok=owner['coverage_ok'],
                   audit_ok=None if args.cancel_after else guest['coverage_ok'])
    if args.require_early and not cold_guest:
        failures.append('no_early_guest')
    return summary


def compare(report, base):
    now, old = report['summary'], base['summary']
    current = report['records']
    check([r['name'] for r in base['records']] == ['review', 'audit'] and not old.get('cancelled'),
          'reference must be a complete review pair')
    changes = {r['name']: pair.differences(r, b) for r, b in zip(current, base['records'])}
    a, b = current[0], base['records'][0]
    plan_fields = ('prefill_chunks', 'prefill_step', 'flash_prefix', 'prefill_expert_rows')
    now.update(differences=changes, review_matches=not changes['review']['answers'],
               review_work_changed=[k for k in plan_fields if a.get(k) != b.get(k)])
    for name, diff in changes.items():
        if diff['inputs'] or diff['answers']:
            now['failures'].append(name + '_mismatch')
    def options(r):
        return [x for x in r['options'] if x not in ('--', '--flash-duet')]

    comparable = (not old['failures'] and not now['failures'] and not now['cancelled']
                  and all(report.get(k) and report[k] == base.get(k) for k in ('devices', 'weights', 'context'))
                  and all(report['plan'].get(k) == base['plan'].get(k) for k in ('matmul', 'prefill_window', 'mtp_max'))
                  and report['late_ms'] == base['late_ms'] and options(report) == options(base))
    now['same_engine'] = report['ae']['sha256'] == base['ae']['sha256']
    if comparable:
        now.update(wall_saved_ms=round(old['wall_ms'] - now['wall_ms'], 2),
                   review_first_saved_ms=round(old['visible_ms'][0] - now['visible_ms'][0], 2),
                   audit_first_saved_ms=round(old['visible_ms'][1] - now['visible_ms'][1], 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--ae', type=Path)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=65536)
    parser.add_argument('--late-ms', type=int, default=80)
    parser.add_argument('--long-limit', type=int, default=1800)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--recheck', type=Path, help='Regrade a saved pair offline, optionally against another reference')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--require-early', action='store_true', help='Require guest completion before the review starts streaming')
    parser.add_argument('--cancel-after', type=int, help='Cancel the guest after N output tokens and test recovery')
    parser.add_argument('options', nargs=argparse.REMAINDER)
    parser.set_defaults(require_pipeline=False, require_complete=False, visitor=None)
    args = parser.parse_args()
    if args.late_ms < 0 or args.long_limit <= 128 or args.cancel_after is not None and not 1 <= args.cancel_after < 50:
        parser.error('use --late-ms >= 0, --long-limit > 128 and optionally --cancel-after 2')
    if any(f and f.resolve() == args.out.resolve() for f in (args.reference, args.recheck)):
        parser.error('choose a separate output for the new run')
    reference = json.loads(args.reference.read_text(encoding='utf-8-sig')) if args.reference else None
    if args.recheck:
        report = json.loads(args.recheck.read_text(encoding='utf-8-sig'))
        check([r['name'] for r in report['records']] == ['review', 'audit'], 'expected a saved review pair')
        args.cancel_after = report['cancel_after']
        report.pop('reference', None)
    else:
        if not args.ae or not args.weights:
            parser.error('live runs require --ae and --weights')
        report = pair.run_clients(args, exercise)
    args.cancel = 'audit' if args.cancel_after else None
    report['summary'] = grade(args, report)
    if reference:
        report['reference'] = pair.identity(args.reference, True)
        compare(report, reference)
    return pair.save(args, report, None)


if __name__ == '__main__':
    raise SystemExit(main())
