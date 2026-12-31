"""Exercise real KV oversubscription, cancellation, page reuse and retrieval."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from local_service import launch
from long_lanes import TICKETS, check, prompt


def exercise(server):
    def wait(status):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            for r in server.call('requests')['requests']:
                if r['status'] == status:
                    return r['id']
            time.sleep(.01)
        raise RuntimeError(f'no request reached {status}')

    def review(i):
        return server.call('responses', dict(input=prompt(i)[0]['content'],
                                             reasoning={'effort': 'off'}, max_output_tokens=384))

    def recall(i):
        question = prompt(i)[0]['content'] + '\n更正任务。只回答日志开头的四位工单号。'
        answer = server.call('chat/completions', dict(messages=[dict(role='user', content=question)],
                                                       reasoning_effort='off', max_tokens=16))
        check(answer['choices'][0]['message']['content'].strip() == TICKETS[i], 'wrong ticket')
        return answer['id']

    with ThreadPoolExecutor(3) as threads:
        first = threads.submit(review, 0)
        owner = wait('running')
        second = threads.submit(review, 1)
        blocked = wait('waiting_kv')
        server.call(f'requests/{blocked}/cancel', {}, 202)
        check(second.result()['status'] == 'cancelled', 'reservation was not cancelled')
        third = threads.submit(recall, 2)
        reused = wait('waiting_kv')
        # One spare lane and enough unused pages for a short request.
        probe = server.call('responses', dict(input='只回答数字，六乘七等于多少？',
                                               reasoning={'effort': 'off'}, max_output_tokens=16))
        check(not first.done() and not third.done(), 'short request blocked behind a large reservation')
        check(any(i['type'] == 'message' and i['content'][0]['text'].strip() == '42'
                  for i in probe['output']), 'wrong probe response')
        check(first.result()['status'] == 'incomplete', 'writer did not reach its budget')
        check(third.result() == reused, 'unexpected queue order')

    hit = recall(2)
    displaced = recall(0)
    ledger = server.call('requests')
    records = {r['id']: r for r in ledger['recent']}
    check(not ledger['requests'] and len(records) == 6, 'missing ledger entry')
    check(records[owner]['output_tokens'] == 384, 'writer interrupted')
    check(not records[blocked]['output_tokens'] and not records[blocked]['kv_reserved_tokens'],
          'cancelled waiter consumed the pool')
    check(records[reused]['kv_wait_ms'] > 0 and records[reused]['kv_evicted_tokens'] > 0, 'no eviction')
    check(records[hit]['cached_tokens'] == records[hit]['input_tokens'], 'warm prefix lost')
    check(records[displaced]['kv_evicted_tokens'] and not records[displaced]['cached_tokens'], 'stale hit')
    for r in records.values():
        if r['reason'] == 'cancelled':
            continue
        demand = r['input_tokens'] + r['max_tokens']
        check(r['kv_reserved_tokens'] == (demand+63)//64*64 <= 4096, 'incorrect reservation')
    return dict(plan=server.plan, records=ledger['recent'], totals=server.call('stats'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--ae', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    args, extra = p.parse_known_args()
    args.context = 4096
    args.options = ['--parallel', '3', '--kv-pool-tokens', '4096', *extra]
    with launch(args) as server:
        report = exercise(server)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(report['totals'])
