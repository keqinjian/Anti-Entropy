"""Read, follow up, change the question, revise the source, then switch accounts."""
import argparse
import json
import os
from pathlib import Path
import random
import secrets
import time

if __package__:
    from . import session_bench as session, workflow_bench as wf
    from .local_service import launch, report_devices
else:
    import session_bench as session
    import workflow_bench as wf
    from local_service import launch, report_devices


def exercise(server, guest, source, case, effort):
    rng = random.Random(case)
    first, second, last, revised = map(str, rng.sample(range(100000, 1000000), 4))
    cut = source.find('\n', len(source)//2)
    if cut < 0:
        cut = len(source)//2

    def page(code, section):
        return wf.user(f'请核对以下审查记录。\n开篇工单号 {first}\n{source[:cut]}\n'
                       f'中段工单号 {code}\n{source[cut:]}\n末尾工单号 {last}\n\n'
                       f'问题：{section}工单号是多少？只回复六位数字。')

    rows = []
    start = time.perf_counter()

    def ask(client, label, messages, expected):
        body = dict(messages=messages, max_tokens=768, reasoning_effort=effort,
                    stream=True, stream_options={'include_usage': True})
        row, answer = wf.capture(client, start, label, body)
        # first_ms is a visible answer from SSE. Engine first_visible_ms can include reasoning.
        ledger = client.call('requests')['recent']
        r = next((r for r in ledger if r['id'] == row.get('id')), {})
        keys = ('input_tokens', 'cached_tokens', 'history_common_tokens', 'output_tokens',
                'first_visible_ms', 'prefill_tps', 'decode_tps', 'reasoning_tokens',
                'handoff_bytes', 'document_prefix', 'flash_prefix')
        row['engine'] = {k: r[k] for k in keys if k in r}
        row['ok'] = (not row.get('error') and bool(r) and row['finish'] == 'stop'
                     and answer['content'].strip() == expected)
        usage = row.get('usage') or {}
        if row['ok'] and (usage.get('prompt_tokens') != r['input_tokens']
                          or usage.get('completion_tokens') != r['output_tokens']
                          or usage.get('prompt_tokens_details', {}).get('cached_tokens') != r['cached_tokens']):
            row.update(ok=False, error='usage_mismatch')
        if client is guest and r.get('cached_tokens', 0):
            row.update(ok=False, error='account_isolation')
        rows.append(row)
        print(label, row['ok'], 'input', r.get('input_tokens'), 'cached', r.get('cached_tokens'),
              'answer_ms', row['first_ms'], 'total_ms', row['total_ms'], flush=True)
        return answer

    question = page(second, '末尾')
    reply = ask(server, 'read', [question], last)
    if reply['content'].strip():
        ask(server, 'omit_thought', [question, reply, wf.user('开篇工单号呢？只回复六位数字。')], first)
    ask(server, 'change_question', [page(second, '中段')], second)
    ask(server, 'another_question', [page(second, '开篇')], first)
    changed = page(revised, '中段')
    ask(server, 'edit_source', [changed], revised)
    ask(guest, 'other_account', [changed], revised)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--ae', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=65536)
    parser.add_argument('--article', type=Path, help='use local UTF-8 text instead of repository files')
    parser.add_argument('--source-rev')
    parser.add_argument('--corpus', choices=session.CORPORA, default='service')
    parser.add_argument('--extra', action='store_true')
    parser.add_argument('--case', type=int, default=41)
    parser.add_argument('--effort', choices=['off', 'low'], default='low')
    parser.add_argument('--out', type=Path, required=True)
    args, extra = parser.parse_known_args()
    args.options = extra
    source = (args.article.read_text(encoding='utf-8-sig') if args.article
              else session.material(args.source_rev, args.extra, args.corpus))
    key = secrets.token_hex(24)
    with launch(args, env=dict(os.environ, AE_CLIENT_KEYS=json.dumps({'guest': key}))) as api:
        rows = exercise(api, api.with_token(key), source, args.case, args.effort)
    report = dict(format='ae.document.v1', case=args.case, source_sha256=wf.digest(source),
                  effort=args.effort, plan=api.plan, startup_s=api.startup,
                  devices=report_devices(args.ae, api.plan), requests=rows,
                  passed=sum(row['ok'] for row in rows),
                  total_ms=round(sum(row['total_ms'] for row in rows), 2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(f"{report['passed']}/6 · {report['total_ms']} ms")
    return 0 if report['passed'] == 6 else 2


if __name__ == '__main__':
    raise SystemExit(main())
