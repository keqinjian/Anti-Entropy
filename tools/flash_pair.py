"""Replay two independent Flash HTTP streams on the same client clock.

Run first without --flash-duet. Repeat with --reference SERIAL.json and
--require-pipeline, adding --flash-duet to the serve options after --.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
from threading import Barrier
import time

import flash_service as flash
from compare_engines import identity
from gguf_files import gguf_files
from local_service import launch, report_devices
from throughput_service import check

NAMES = ('zh', 'code')


def weights_id(args):
    """Use the project's three-window sample plus file size and mtime for both models."""
    files = gguf_files(args.weights)
    if len(files) != 2:
        return None
    if '--flash-draft' in args.options:
        pack = Path(args.options[args.options.index('--flash-draft')+1])
        files.extend(pack/name for name in ('dense.bin', 'dense.txt', 'experts.bin', 'experts.txt'))
        if (pack/'draft_vocab.bin').exists():
            files.append(pack/'draft_vocab.bin')
    return [dict(identity(p), mtime_ns=p.stat().st_mtime_ns) for p in files]


def recovery(client, stopped, prompt=None):
    """Return the interrupted transcript. Its cancelled prefix must not be reusable."""
    history = [flash.user(prompt or flash.LONG_ANSWERS[stopped['name']]), dict(role='assistant', content=stopped['answer']),
               flash.user('只回答数字：33 加 18 等于几？')]
    reply = client.call(flash.CHAT, dict(messages=history, max_tokens=16, reasoning_effort='off'))
    row = flash.recorded(client, reply)
    answer, usage = reply['choices'][0], reply['usage']
    row.update(name='recovered', answer=answer['message']['content'], **client.timings[row['id']])
    row['ok'] = (row['reason'] == answer['finish_reason'] == 'stop' and row['answer'].strip() == '51'
                 and row['cached_tokens'] == usage['prompt_tokens_details']['cached_tokens'] == 0
                 and row['input_tokens'] == usage['prompt_tokens'] and row['output_tokens'] == usage['completion_tokens'])
    return row


def exercise(args, clients):
    gate = Barrier(2)
    origin = time.perf_counter()

    def request(name):
        gate.wait()
        if name == 'code':
            time.sleep(args.late_ms/1000)
        if args.refill and name == 'code':
            return flash.stream_text(clients[name], name, flash.LONG_ANSWERS[name], args.refill, origin=origin)[:2]
        if name == args.cancel:
            return flash.stream_text(clients[name], name, flash.LONG_ANSWERS[name], args.long_limit,
                                     origin=origin, cancelling=True)[:2]
        limit = 64 if args.visitor == 'survivor' and name == 'zh' else args.long_limit
        return flash.stream_answer(clients[name], name, limit, origin=origin)

    visitor = recovered = None
    totals = {}
    with ThreadPoolExecutor(2) as pool:
        jobs = {name: pool.submit(request, name) for name in NAMES}
        if args.refill:
            trigger = flash.ticket(clients['code'], jobs['code'], 'running', min_tokens=12)
            third, totals['refill'], _ = flash.stream_text(
                clients['visitor'], 'refill', flash.LONG_ANSWERS['code'], args.refill, origin=origin)
        elif args.cancel:
            owner = clients[args.cancel]
            live = flash.ticket(owner, jobs[args.cancel], 'running', min_tokens=args.cancel_after)
            path = 'requests/' + live['id'] + '/cancel'
            clients['visitor'].call(path, {}, 404)
            cancel_ms = 1000*(time.perf_counter()-origin)
            owner.call(path, {}, 202)
        elif args.visitor:
            if args.visitor == 'pair':
                flash.ticket(clients['code'], jobs['code'], 'running', min_tokens=12)
            else:
                jobs['zh'].result()
            visitor, totals['visitor'], _ = flash.stream_text(
                clients['visitor'], 'visitor', '只回答数字：19 加 23 等于几？', 16, origin=origin)
        records = []
        for name, job in jobs.items():
            row, totals[name] = job.result()
            records.append(row)
    if args.refill:
        check(trigger['id'] == records[1]['id'], 'unrelated refill trigger')
        records.append(third)
    if args.cancel:
        stopped = records[NAMES.index(args.cancel)]
        check(stopped['id'] == live['id'], 'cancelled a different stream')
        check(stopped['output_tokens'] >= args.cancel_after, 'cancellation preceded the requested token')
        stopped['cancel_to_done_ms'] = round(stopped['client_end_ms']-cancel_ms, 2)
        recovered = recovery(owner, stopped)
        totals[args.cancel] = flash.totals(owner, [stopped, recovered])
    return dict(records=records, totals=totals, visitor=visitor, recovered=recovered)


def differences(row, old, *, shortened=False):
    """A cancellation or short visitor tests the committed prefix only."""
    inputs, answers, execution = [], [], []
    if row['input_tokens'] != old['input_tokens'] or (not shortened and row['input_sha256'] != old['input_sha256']):
        inputs.append('input')
    if shortened or row['reason'] == 'cancelled':
        if not row['answer'] or not old['answer'].startswith(row['answer']):
            answers.append('prefix')
        if shortened and (row['reason'] != 'length' or row['output_tokens'] != 64):
            answers.append('length')
    else:
        answers = [key for key in ('answer', 'output_sha256', 'reason', 'output_tokens') if row[key] != old[key]]
        execution = [key for key in ('proposed', 'accepted') if row[key] != old[key]]
        counts = ('drafted', 'verified_batches', 'verified_rows', 'repaired', 'replayed')
        execution.extend(key for key in counts if row.get(key) != old.get(key))
    return dict(inputs=inputs, answers=answers, execution=execution)


def compare(report, reference, *, require_execution=False):
    """Check serial equivalence independently from work counts and timing eligibility."""
    before = {r['name']: r for r in reference['records']}
    now = report['summary']
    check(len(before) == len(reference['records']) == len(report['records'])
          and set(before) == {r['name'] for r in report['records']}, 'reference request set differs')
    groups = dict(inputs=[], answers=[], execution=[])
    for row in report['records']:
        name = row['name']
        shortened = name == 'zh' and now.get('visitor') == 'survivor'
        for group, keys in differences(row, before[name], shortened=shortened).items():
            groups[group].extend(f'{name}.{key}' for key in keys)
    now.update(serial_differences=groups, require_execution=require_execution,
               mismatches=[key for keys in groups.values() for key in keys])
    # Re-grading a saved pair replaces only the previous serial verdicts.
    for group, keys in groups.items():
        failure = 'serial_' + group
        if failure in now['failures']:
            now['failures'].remove(failure)
        if keys and (group != 'execution' or require_execution):
            now['failures'].append(failure)
    serial = reference.get('summary', {})
    for key in ('speedup', 'capped_speedup', 'serial_wall_ms', 'serial_last_first_ms'):
        now.pop(key, None)
    binary = report.get('ae', {}).get('sha256')
    checks = {
        'ae.sha256': binary and reference.get('ae', {}).get('sha256') == binary,
        'weights': report.get('weights') and reference.get('weights') == report['weights'],
        'devices': report.get('devices') and reference.get('devices') == report['devices'],
        'serial_vs_duet': serial.get('parallel') == 1 and serial.get('wall_ms') and now['paired'],
        'failures': not now['failures'] and not serial.get('failures'),
        'scenario': len(report['records']) == 2 and not any(s.get(k) for s in (now, serial) for k in ('visitor', 'cancelled')),
        'options': reference.get('options') == [x for x in report['options'] if x != '--flash-duet'],
        'limits': all(row['max_tokens'] == before[row['name']].get('max_tokens') for row in report['records']),
    }
    for key in ('late_ms', 'context'):
        checks[key] = report.get(key) is not None and reference.get(key) == report[key]
    for key in ('stages', 'prefill_window', 'flash_prefill_split', 'matmul', 'mtp_max', 'codec_policy'):
        checks['plan.'+key] = report['plan'].get(key) is not None and reference['plan'].get(key) == report['plan'][key]
    rows = report['records'] + reference['records']
    complete = all(r['reason'] == 'stop' and r.get('coverage_ok') for r in rows)
    capped = all(r['reason'] == 'length' and r['output_tokens'] == r['max_tokens'] for r in rows)
    checks['completion_or_coverage'] = complete or capped
    now['incomparable_fields'] = [key for key, ok in checks.items() if not ok]
    if not now['incomparable_fields']:
        now.update(serial_wall_ms=serial['wall_ms'], serial_last_first_ms=serial['last_first_ms'])
        now['speedup' if complete else 'capped_speedup'] = round(serial['wall_ms']/now['wall_ms'], 4)


def summarize(args, report):
    rows, visitor = report['records'], report['visitor']
    streams = [*rows, visitor] if visitor else rows
    origin = min(r['client_start_ms'] for r in rows)
    wall = round(max(r['client_end_ms'] for r in streams)-origin, 2)
    for r in streams:
        r['arrival_ms'] = round(r['client_start_ms']-origin, 2)
        r['received_ms'] = r['end_at_ms'] - r['total_ms']
    counts = [r.get('pipelined_tokens', 0) for r in rows]
    total = sum(r['output_tokens'] for r in streams)
    duet = report['plan'].get('flash_duet', False)
    paired = duet and min(counts) > 0
    covered = all(r.get('coverage_ok') for r in rows)
    failures = []
    if args.require_pipeline and not paired:
        failures.append('no_shared_pipeline')
    if args.require_complete and not covered:
        failures.append('long_answer_coverage')
    if (len({r['id'] for r in streams}) != len(streams) or (any(counts) and not duet)
            or any(not 0 <= n <= r['output_tokens'] for n, r in zip(counts, rows))):
        failures.append('stream_accounting')
    if args.cancel and not report['recovered']['ok']:
        failures.append('cancel_recovery')
    summary = dict(wall_ms=wall, output=total, tps=None if args.cancel else round(1000*total/wall, 2),
                   parallel=report['plan']['parallel'], duet=duet, coverage_ok=covered,
                   server_gap_ms=round(abs(rows[0]['received_ms']-rows[1]['received_ms']), 2),
                   pipeline_by_client=counts, pipeline=sum(counts), paired=paired, failures=failures,
                   cancelled=args.cancel, visitor=args.visitor, queue_ms=[r['queue_ms'] for r in rows],
                   visible_ms=[r['client_first_ms'] for r in rows], p95_gap_ms=[r['p95_gap_ms'] for r in rows],
                   max_gap_ms=[r['max_gap_ms'] for r in rows],
                   last_first_ms=round(max(r['arrival_ms']+r['client_first_ms'] for r in rows), 2))
    if len(rows) == 3:
        owner, peer, refill = rows
        if not peer['first_at_ms'] < refill['received_ms'] < peer['end_at_ms'] < owner['end_at_ms']:
            failures.append('refill_arrival')
        diff = summary['refill_differences'] = differences(refill, peer)
        if diff['inputs']:
            failures.append('refill_input')
        if diff['answers']:
            failures.append('refill_answer')
        if args.require_execution and diff['execution']:
            failures.append('refill_execution')
        first = refill['client_start_ms'] + refill['client_first_ms']
        summary['refill_delay_ms'] = round(first-peer['client_start_ms']-peer['client_last_ms'], 2)
        summary['refilled'] = paired and peer['end_at_ms'] <= refill['first_at_ms'] < owner['end_at_ms']
        if args.require_pipeline and not summary['refilled']:
            failures.append('no_refill')
    if visitor:
        active = rows if args.visitor == 'pair' else rows[1:]
        checkpoints = [r.get('flash_checkpoint', {}) for r in active]
        pauses = [cp.get('decode_pauses', 0) for cp in checkpoints]
        summary.update(visitor_first_ms=visitor['client_first_ms'], visitor_total_ms=visitor['http_total_ms'],
                       pauses=pauses)
        if visitor['reason'] != 'stop' or visitor['answer'].strip() != '42':
            failures.append('visitor_answer')
        if not sum(pauses) or not all(cp['saved_bytes'] == cp['restored_bytes'] > 0 for cp in checkpoints if cp):
            failures.append('checkpoint_restore')
        if not all(r['client_start_ms']+r['client_first_ms'] < visitor['client_start_ms']
                   and visitor['client_end_ms'] < r['client_start_ms']+r['client_last_ms'] for r in active):
            failures.append('visitor_did_not_interrupt')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--ae', type=Path)
    p.add_argument('--weights', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--recheck', type=Path, help='Regrade a saved pair against --reference without starting a server')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--context', type=int, default=65536)
    p.add_argument('--long-limit', type=int, default=160, help='Cap per writer. Use 6144 for natural answers')
    p.add_argument('--late-ms', type=int, default=80, help='Send the code request this many ms after the gate')
    p.add_argument('--reference', type=Path, help='Serial flash_pair or flash_service --check-long-answers JSON')
    p.add_argument('--require-pipeline', action='store_true', help='Require both writers to use the dual-GPU pipeline')
    p.add_argument('--require-complete', action='store_true', help='Require natural stops and both coverage checks')
    p.add_argument('--require-execution', action='store_true', help='Also require identical draft and verification counts')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--refill', type=int, metavar='TOKENS',
                      help='Queue the same shorter task on a third account while the second writes')
    mode.add_argument('--visitor', choices=('pair', 'survivor'), help='Ask a third question during both or one answer')
    mode.add_argument('--cancel', choices=NAMES, help='Cancel one writer and check recovery')
    p.add_argument('--cancel-after', type=int, metavar='TOKENS',
                   help='Cancel after this many output tokens (default 12). Use 96 to reach paired decode.')
    p.add_argument('options', nargs=argparse.REMAINDER, help='Put extra ae serve options after --')
    args = p.parse_args()
    reference = json.loads(args.reference.read_text(encoding='utf-8-sig')) if args.reference else None
    if args.recheck:
        if not args.reference or args.out.resolve() in (args.recheck.resolve(), args.reference.resolve()):
            p.error('use --recheck with --reference and a separate --out')
        report = json.loads(args.recheck.read_text(encoding='utf-8-sig'))
        summary = report['summary']
        for required, key, failure in ((args.require_pipeline, 'paired', 'no_shared_pipeline'),
                                       (args.require_complete, 'coverage_ok', 'long_answer_coverage')):
            if required and not summary[key] and failure not in summary['failures']:
                summary['failures'].append(failure)
        return save(args, report, reference)
    if not args.ae or not args.weights:
        p.error('live runs require --ae and --weights')
    if args.require_execution and not (args.reference or args.refill):
        p.error('use --require-execution with --reference or --refill')
    if args.refill is not None and not 128 < args.refill < args.long_limit:
        p.error('use 128 < --refill < --long-limit, e.g. --refill 192 --long-limit 640')
    if args.require_complete and (args.cancel or args.refill or args.visitor == 'survivor'):
        p.error('this scenario intentionally cuts off one answer')
    if args.cancel_after is not None and (not args.cancel or args.cancel_after < 1):
        p.error('use --cancel-after with --cancel and a positive token count')
    if args.cancel and args.cancel_after is None:
        args.cancel_after = 12
    minimum = args.cancel_after if args.cancel else 64 if args.visitor == 'survivor' else 12 if args.visitor else 0
    if args.late_ms < 0 or args.long_limit <= minimum:
        p.error(f'use nonnegative lag and --long-limit above {minimum} for this scenario')
    report = run_clients(args, exercise)
    report['summary'] = summarize(args, report)
    return save(args, report, reference)


def run_clients(args, scenario):
    """Use one server, separate HTTP accounts and identical plan checks for each pair."""
    keys = {name: secrets.token_hex(24) for name in ('code', 'visitor')}
    env = dict(os.environ, AE_CLIENT_KEYS=json.dumps(keys))
    with launch(args, env=env) as api:
        model, plan = api.call('models')['data'][0], api.plan
        duet = plan.get('flash_duet', False)
        check(model['model_id'] == 'qwen3.8-flash-next-q8g' and model.get('flash_duet', False) == duet
              and model['parallel'] == plan['parallel'] == (2 if duet else 1),
              'Flash plan and HTTP discovery disagree')
        if '--flash-checkpoint-mib' in args.options:
            flash.check_plan(plan, args, int(args.options[args.options.index('--flash-checkpoint-mib')+1]), None)
        if duet:
            bounds = ('flash_duet_peer_tokens', 'flash_duet_peer_prompt')
            check(plan['runtime_submitters'] == 1 and plan['flash_duet_extra_bytes'] > 0
                  and model['duet_short_limit'] >= 16 and all(model.get(k) == plan.get(k) for k in bounds),
                  'incomplete Flash duet plan')
        clients = {'zh': api, **{name: api.with_token(key) for name, key in keys.items()}}
        report = scenario(args, clients)
    report.update(plan=plan, ae=identity(args.ae, True), weights=weights_id(args),
                  options=args.options, gpu=args.gpu, context=args.context,
                  late_ms=args.late_ms, cancel_after=args.cancel_after, startup_s=api.startup, devices=report_devices(args.ae, plan, env=env))
    return report


def save(args, report, reference):
    if reference is not None:
        report['reference'] = identity(args.reference, True)
        compare(report, reference, require_execution=args.require_execution)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report['summary']))
    return 2 if report['summary']['failures'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
