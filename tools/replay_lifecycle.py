"""Exercise draining, unloading and reloading a real, private loopback instance."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import subprocess
from time import monotonic, sleep

from local_service import check_benchmark_host, launch


def check(value, reason):
    if not value:
        raise RuntimeError(reason)


def run(api, admin, guest, ae):
    def control(*args):
        cmd = [ae, 'control', *args, '--port', str(api.port)]
        return json.loads(subprocess.check_output(cmd))

    check(control('status')['status'] == 'ok', 'CLI health check failed')

    def operate(command, status=200):
        return admin.call('admin/' + command, {}, status)

    def ask(text, size=32):
        return api.call('chat/completions', dict(messages=[dict(role='user', content=text)],
                                                  reasoning_effort='off', max_tokens=size))

    question = '只回答数字，19加23等于几？'
    api.call('admin/unload', {}, 401)
    admin.call('models', expected=401)
    with ThreadPoolExecutor(1) as pool:
        writer = pool.submit(ask, '写一个异步调度器的完整实现并逐行解释，再给出全部测试。', 384)
        rows = []
        start = monotonic()
        while not writer.done() and monotonic() - start < 90:
            rows = api.call('requests')['requests']
            if rows and rows[0]['output_tokens'] >= 2:
                break
            sleep(.03)
        check(rows and rows[0]['decode_tps'] and rows[0]['prefilled_tokens'], 'missing live counters')
        check(guest.call('requests')['requests'] == [], 'another client can see writer')
        guest.call('requests/' + rows[0]['id'] + '/cancel', {}, 404)
        check(control('drain')['active'] == 1, 'lost active writer')
        operate('unload', 409)
        api.call('responses', {'input': question}, 503)
        answer = writer.result()
    check(answer['choices'][0]['finish_reason'] in ('length', 'stop'), 'drain interrupted generation')
    check(operate('resume')['status'] == 'ok', 'resume failed')
    ask(question)
    ask(question)
    check(api.call('requests')['recent'][0]['cached_tokens'] > 0, 'no test prefix')
    guest.call('responses', {'input': question, 'max_output_tokens': 32, 'reasoning': {'effort': 'off'}})
    isolated = guest.call('requests')['recent']
    check(len(isolated) == 1 and not isolated[0]['cached_tokens'], 'shared another client history')
    before = api.call('stats')
    all_users = control('totals')
    check(all_users['clients']['local'] == before and all_users['clients']['guest'] == guest.call('stats')
          and all_users['completed'] == before['completed'] + 1, 'inconsistent per-client totals')
    start = monotonic()
    check(control('unload')['status'] == 'unloaded', 'unload failed')
    empty = monotonic()
    api.call('responses/input_tokens', {'model': api.model, 'input': question}, 503)
    check_benchmark_host()
    check(control('load')['status'] == 'ok', 'reload failed')
    ready = monotonic()
    check(ask(question)['choices'][0]['message']['content'].strip() == '42', 'wrong reloaded answer')
    check(api.call('requests')['recent'][0]['cached_tokens'] == 0, 'old prefix survived unload')
    after = api.call('stats')
    check(after['completed'] == before['completed'] + 1 and not after['failed'], 'incorrect lifetime totals')
    return dict(load_s=api.startup, captured=rows[0], writer=answer['usage'], unload_s=empty-start,
                reload_s=ready-empty, stats=after)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--ae', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--context', type=int, default=8192)
    p.add_argument('--out', type=Path)
    options, options_tail = p.parse_known_args()
    options.options = options_tail
    token = os.environ['AE_CONTROL_KEY'] = secrets.token_hex(24)
    guest_key = secrets.token_hex(24)
    os.environ['AE_CLIENT_KEYS'] = json.dumps({'guest': guest_key})
    with launch(options) as client:
        result = run(client, client.with_token(token), client.with_token(guest_key), options.ae.resolve())
    if options.out:
        options.out.parent.mkdir(parents=True, exist_ok=True)
        options.out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))
