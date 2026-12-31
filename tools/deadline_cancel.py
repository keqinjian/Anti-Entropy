"""Cancel one of two cached Qwen4 tool returns during an independent review."""
import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import time

if __package__:
    from . import deadline_bench as db, workflow_bench as wf
else:
    import deadline_bench as db
    import workflow_bench as wf


def interrupt(clients, jobs):
    # Each account owns one active request. Wait for both leases, not just
    # the HTTP headers, which can precede cache selection and admission.
    limit = time.perf_counter() + 10
    time.sleep(.090)  # Allow the first layer group to start.
    while time.perf_counter() < limit and not any(job.done() for job in jobs.values()):
        active = {}
        for k in jobs:
            rows = clients[k].call('requests')['requests']
            if len(rows) == 1 and rows[0]['status'] == 'running' and rows[0]['cached_tokens']:
                active[k] = rows[0]
        if len(active) == len(jobs):
            stop = time.perf_counter()
            clients['a'].call(f"requests/{active['a']['id']}/cancel", {}, 202)
            return stop, active
        time.sleep(.01)
    raise RuntimeError('Did not observe two live cached tool returns')


def evaluate(records, ledger, active, slice_rows, require_merged=False):
    a, b = (records[k]['review'] for k in ('a', 'b'))
    reads = (a, b)
    cached = all(row['engine']['decoding_on_arrival'] and row['engine']['cached_tokens'] == active[k]['cached_tokens'] > 0 and
                 row['new_tokens'] > slice_rows and row['id'] == active[k]['id'] and
                 active[k]['prefilled_tokens'] < row['new_tokens'] and not active[k]['output_tokens']
                 for k, row in zip(('a', 'b'), reads))
    merged = all(row['new_tokens'] == row['engine']['packed_prefill_tokens'] > 0 for row in reads)
    checks = dict(
        ledger=all(drained and balanced for _, drained, balanced in ledger.values()),
        cached_refills=cached,
        cancelled=a.get('error') == a['engine']['reason'] == 'cancelled' and
                  not a['engine']['output_tokens'] and ledger['a'][0]['cancelled'] == 1,
        answers=all(row['ok'] for group in records.values() for row in group.values() if row is not a),
        reused=records['b']['replay']['new_tokens'] == 0,
        isolated=not records['other']['replay']['engine']['cached_tokens'],
        discarded=not records['a']['retry']['engine']['cached_tokens'])
    if require_merged:
        checks['merged'] = merged
    return checks, merged


def exercise(server, keys, seed, require_merged):
    clients = {k: server.with_token(v) for k, v in keys.items()}
    main = wf.fixtures(seed, material=wf.source('tools/local_service.py', None), inline_ci=True)
    cases = {k: wf.fixtures(seed+i, material='') for i, k in enumerate(('a', 'b'), 1)}
    records = {k: {} for k in ('main', *clients)}
    origin, first = time.perf_counter(), Future()

    def inspect(k):
        case = cases[k]
        history = [wf.user(case[1])]
        row, call = wf.request(clients[k], case, origin, 'inspect', history)
        records[k]['inspect'] = row
        if not row['ok']:
            raise RuntimeError(f'{k}: invalid tool call')
        return [*history, call, dict(role='tool', tool_call_id=call['tool_calls'][0]['id'], content=case[2])]

    with ThreadPoolExecutor(3) as pool:
        writer = pool.submit(db.review, server, origin, 'main', main, first)
        if first.result() is None:
            raise RuntimeError('Missing main review text')
        calls = {k: pool.submit(inspect, k) for k in cases}
        histories = {k: call.result() for k, call in calls.items()}
        time.sleep(wf.TOOL_MS/1000)
        jobs = {k: pool.submit(wf.request, clients[k], case, origin, 'review', histories[k])
                for k, case in cases.items()}
        stop, active = interrupt(clients, jobs)
        records['a']['review'], _ = jobs['a'].result()
        records['b']['review'], answer = jobs['b'].result()
        records['main']['writer'], _ = writer.result()

    # The same input must hit for the survivor and miss for another account.
    body = dict(messages=histories['b'], max_tokens=16, tools=[wf.TOOL], stream=True,
                stream_options=dict(include_usage=True), reasoning_effort='off')
    for k in ('b', 'other'):
        row, message = wf.capture(clients[k], origin, 'replay', body, tool_id=histories['b'][-1]['tool_call_id'])
        text = message['content']
        row['ok'] = row['finish'] == 'length' and bool(text.strip()) and answer['content'].startswith(text)
        records[k]['replay'] = row
    records['a']['retry'], _ = wf.request(clients['a'], cases['a'], origin, 'inspect', histories['a'][:1])
    ledger = {k: wf.ledger_check(client, records[k]) for k, client in {'main': server, **clients}.items()}
    checks, merged = evaluate(records, ledger, active, server.plan['prefill_slice'], require_merged)
    writer = records['main']['writer']
    cancel_at = wf.ms(stop-origin)
    checks['during_review'] = writer['start_ms']+(writer['last_ms'] or 0) > cancel_at
    return dict(checks=checks, merged=merged, active=active,
                cancel_ms=round(records['a']['review']['end_ms']-cancel_at, 2),
                requests=records, totals={k: entry[0] for k, entry in ledger.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ('ae', 'weights', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=8192)
    parser.add_argument('--case', type=int, default=47)
    parser.add_argument('--require-merged', action='store_true', help='Require both full suffixes in packed prefill')
    parser.add_argument('options', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.options = ['--parallel', '4', *args.options]
    keys = {k: secrets.token_hex(24) for k in ('a', 'b', 'other')}
    with wf.launch(args, env=dict(os.environ, AE_CLIENT_KEYS=json.dumps(keys))) as server:
        report = exercise(server, keys, args.case, args.require_merged)
    report.update(format='ae.deadline.cancel.v1', case=args.case, context=args.context, options=args.options,
                  ae=wf.identity(args.ae, True), plan=server.plan, devices=db.report_devices(args.ae, server.plan),
                  weights=[wf.identity(f) for f in wf.gguf_files(args.weights)])
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(report['checks'], 'merged', report['merged'], 'cancel_ms', report['cancel_ms'])
    return 0 if all(report['checks'].values()) else 2


if __name__ == '__main__':
    raise SystemExit(main())
