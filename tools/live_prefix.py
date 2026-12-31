"""One streaming writer, three questions about a common document, one cancelled reader."""
import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
from pathlib import Path
import time

import workflow_bench as wf
from local_service import report_devices
from throughput_service import check, prompt


def active(server, count, ready=lambda rows: True):
    """A running stream has a lane only once the engine reports its input."""
    deadline = time.perf_counter() + 20
    while time.perf_counter() < deadline:
        rows = {r['id']: r for r in server.call('requests')['requests']}
        if (len(rows) == count and all(r['status'] == 'running' and r['input_tokens'] for r in rows.values())
                and ready(rows)):
            return rows
        time.sleep(.02)
    raise RuntimeError(f'Missed {count}-way overlap. Check context, KV pool and sustained writer output.')


def exercise(server, questions):
    origin = time.perf_counter()
    ids, jobs, first = {}, {}, Future()
    window = server.plan['prefill_window']
    with ThreadPoolExecutor(4) as pool:
        def start(name, text, limit):
            body = dict(messages=[wf.user(text)], max_tokens=limit, reasoning_effort='off',
                        stream=True, stream_options={'include_usage': True})
            jobs[name] = pool.submit(wf.capture, server, origin, name, body,
                                     first.set_result if name == 'writer' else None)
            if name == 'writer':
                first.result(timeout=20)
            live = active(server, len(jobs))
            # Exactly one new ID per admission. Do not infer identity from queue order.
            ids[name], = set(live).difference(ids.values())
            return live

        start('writer', prompt(0), 1536)
        for name, question in zip(('a', 'b', 'cancel'), questions):
            live = start(name, question, 192)
        check(all(not r['prefilled_tokens'] and not r['cached_tokens'] for r in live.values()
                  if r['id'] != ids['writer']), 'Readers missed the first window')
        before = live[ids['writer']]['output_tokens']
        live = active(server, 4, lambda rows: rows[ids['a']]['prefilled_tokens'] >= window
                      and rows[ids['writer']]['output_tokens'] > before)
        check(not any(live[ids[k]]['output_tokens'] for k in ('a', 'b', 'cancel')), 'Missed reader prefill')
        sent = wf.ms(time.perf_counter()-origin)
        server.call(f"requests/{ids['cancel']}/cancel", {}, 202)
        acknowledged = wf.ms(time.perf_counter()-origin)
        rows = {}
        for name, job in jobs.items():
            row, message = job.result()
            check(row.get('id') == ids[name], 'Crossed stream IDs')
            row['ok'] = bool(message['content'].strip()) and row['finish'] in ('stop', 'length')
            rows[name] = row
    stats, drained, balanced = wf.ledger_check(server, rows)
    writer, a, b, stopped = (rows[k] for k in ('writer', 'a', 'b', 'cancel'))
    # Cancelled SSE ends with an error and carries no final usage object.
    cancel = stopped['engine']
    # ledger_check counts uncached input, including unexecuted rows on cancellation.
    stopped['uncached_input_tokens'] = stopped.pop('new_tokens')
    stopped['ok'] = (stopped.get('error') == cancel['reason'] == 'cancelled' and cancel['output_tokens'] == 0)
    check(drained and balanced and stats['cancelled'] == 1 and stats['completed'] == 3, 'Ledger mismatch')
    check(all(r['ok'] for r in rows.values()), 'Incomplete or incorrect termination')
    check(all(r['engine']['decoding_on_arrival'] for r in (a, b, stopped)), 'No writer on arrival')
    check(writer['start_ms']+writer['first_ms'] < a['start_ms'] and
          writer['start_ms']+writer['last_ms'] > max(r['start_ms']+r['first_ms'] for r in (a, b)),
          'Writer did not span both prefills')

    def submitted(engine):
        return sum(n*count for n, count in engine['prefill_chunks'])

    for row in (a, b):
        e = row['engine']
        check(submitted(e) == row['new_tokens'] and e['cached_tokens'] == e['shared_prefix_tokens'],
              'Inconsistent reader work')
    # A cancelled tile can be only partly executed. Keep its last confirmed
    # progress and scheduled rows separate from the two completed reads.
    summary = dict(reader_rows=a['new_tokens']+b['new_tokens'],
                   shared_tokens=sum(r['engine']['shared_prefix_tokens'] for r in (a, b)),
                   a_first_ms=a['first_ms'], b_first_ms=b['first_ms'],
                   active_at_cancel=len(live), a_prefilled_at_cancel=live[ids['a']]['prefilled_tokens'],
                   cancel_sent_at_ms=sent, cancel_post_ms=round(acknowledged-sent, 2),
                   # The SSE reader records its own end independently of the HTTP 202.
                   cancel_ms=round(stopped['end_ms']-sent, 2),
                   cancel_prefilled=live[ids['cancel']]['prefilled_tokens'], cancel_scheduled=submitted(cancel),
                   writer_tokens_to_cancel=live[ids['writer']]['output_tokens']-before,
                   writer_gap_ms=writer['max_gap_ms'], writer_p95_ms=writer['p95_gap_ms'],
                   writer_ms=writer['total_ms'], wall_ms=max(r['end_ms'] for r in rows.values()))
    return dict(summary=summary, requests=rows, totals=stats)


def compare(base, result):
    old, new = base['summary'], result['summary']
    mismatch = [k for k in ('format', 'weights', 'devices', 'options', 'context', 'gpu')
                if base[k] != result[k] or (k in ('devices', 'weights') and not result[k])]
    for key in ('matmul', 'codec_policy', 'prefill_window', 'prefill_slice', 'kv_pool_tokens',
                'mtp_max', 'adaptive_mtp', 'lookup_max', 'prefix_cache', 'share_prefix'):
        if base['plan'].get(key) != result['plan'].get(key):
            mismatch.append('plan/'+key)
    for name, row in result['requests'].items():
        other = base['requests'][name]
        if any(other[k] != row[k] for k in ('input_sha256', 'output_sha256', 'finish')):
            mismatch.append(name)
    # Use deadline_bench's interaction allowance on each surviving stream.
    misses = [k for k in ('writer_ms', 'writer_gap_ms', 'a_first_ms', 'b_first_ms', 'cancel_ms')
              if new[k]-old[k] > max(10., .05*old[k])]
    saved = old['reader_rows']-new['reader_rows']
    return dict(mismatch=mismatch, interaction_misses=misses, saved_rows=saved,
                passed=not mismatch and not misses and saved > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ('ae', 'weights', 'prompts', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=12288)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('options', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    questions = json.loads(args.prompts.read_text(encoding='utf-8'))
    check(isinstance(questions, list) and all(isinstance(t, str) and t for t in questions[:3])
          and len(set(questions[:3])) == 3,
          'Supply three distinct prompts sharing a long document')
    args.options = ['--parallel', '4', *args.options]
    with wf.launch(args) as server:
        plan = server.plan
        check(plan['parallel'] == 4 and len(plan['stages']) == 1 and plan['batch_verify']
              and plan['share_prefix'], 'Expected four lanes on one device with shared prefill and batch verification')
        result = exercise(server, questions[:3])
    result.update(format='ae.live-prefix.v1', plan=plan, options=args.options, context=args.context,
                  gpu=args.gpu, ae=wf.identity(args.ae, True), devices=report_devices(args.ae, plan),
                  weights=[wf.identity(f) for f in wf.gguf_files(args.weights)])
    if args.baseline:
        result['comparison'] = compare(json.loads(args.baseline.read_text(encoding='utf-8')), result)
        print(json.dumps(result['comparison']))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result['summary']))
    return 2 if args.baseline and not result['comparison']['passed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
