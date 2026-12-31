"""Cold source review followed by cached sampling and structured output on the same lane.

Offline: python tools/flash_history.py compare BASE.json RUN.json [RUN.json ...]
Use --save-history NAME on a free run, then --fixed-history NAME on both binaries.
The two one-token probes warm the input cache. Only the final fill is a full answer.
Alternatively add --short-turns to a free run for eight extra cached, mixed-sampling turns.
To measure connection reuse pass --keep-alive to this client and --http-keep-alive to ae.
"""
import argparse
import json
from pathlib import Path
import re
from statistics import median
import sys
import time

import workflow_bench as wf
from compare_engines import identity
from flash_pair import weights_id
from local_service import launch, report_devices
from prefill_workloads import check_context, check_records, offline, pair_reports
from quality_gate import parse

SYMBOLS = ('retain_projections', 'promote_experts', 'stage_input')
PREFIX = ('review', 'follow')
SHORT = (('举个例子', 0), ('只列函数名', 4), ('转成 JSON', 4), ('把上一条改成 Python 列表', 0),
         ('解释第三个', 4), ('解释第二个', 0), ('解释第一个', 4), ('总结成三段。', 0))
HISTORY = Path(__file__).resolve().parents[1] / '.local' / 'flash-history'


def tasks():
    files = ('src/model/container.hpp', 'src/model/container.cpp', 'src/execution/qwen_weights.hpp',
             'src/execution/qwen_weights.cpp', 'src/bonsai/weights.cpp')
    source = '\n'.join('=== '+f+' ===\n'+wf.source(f, '6f2647d') for f in files)
    return [
        ('review', '我们在做一款面向消费卡的推理引擎，请阅读下列源文件。\n'+source+
         '\n请用中文写一份 400 到 600 字的走读笔记，给新同事解释可用显存不足以存放全部权重时，本项目有哪些选择。'
         '必须分别引用 retain_projections、promote_experts、stage_input 这三处，说明它们各自处理的对象、预算选择与先后限制。'
         '最后用一句话说明不能从这几份文件推断出的结论。', 0, 1, 0, 1800),
        ('follow', '回到刚才的问题。请为代码审查者准备 5 条可实际执行的容量回归测试。'
         '逐条写清输入、只改变的那个量、观察指标和失败判据，至少包含一条和主存页有关的测试。'
         '不要贴长代码，限定 350 到 550 个汉字。', .65, .91, 0, 1800),
        ('fill', '要把审查结果写入流水线。只返回一个合法 JSON 对象，不要 Markdown，'
         '键为上文三个函数的未限定名，值为各自的一句中文业务说明。', .5, .93, 20, 500),
    ]


def valid(name, text):
    if name == 'review':
        return all(key in text for key in SYMBOLS)
    if name == 'follow' or name.startswith('extra'):
        return bool(text.strip())
    try:
        obj = parse(text)
    except ValueError:
        return False
    return (isinstance(obj, dict) and set(obj) == set(SYMBOLS) and
            all(isinstance(v, str) and v.strip() for v in obj.values()))


def verification(engines):
    """Separate draft work, target batches and matches outside batched verification."""
    def total(key):
        return sum(e[key] for e in engines)

    batches = total('verified_batches')
    candidates = total('verified_rows') - batches
    # The adaptive ledger counts committed guesses per batch. Fixed-depth
    # runs may only report global matches, including a final stop proposal.
    hits = 0
    for e in engines:
        costs = e.get('draft_cost', ())
        if (any(not 0 <= c['accepted'] <= c['verified'] for c in costs) or
                sum(c['accepted'] for c in costs) > e['accepted'] or
                sum(c['batches'] for c in costs) != e['verified_batches'] or
                sum(c['verified'] for c in costs) != e['verified_rows'] - e['verified_batches']):
            hits = None
            break
        hits += sum(c['accepted'] for c in costs)
    return dict(drafted=total('drafted'), proposed=total('proposed'), accepted=total('accepted'),
                batched_candidates=candidates, batched_hits=hits,
                batched_steps=batches + hits if hits is not None else None)


def short_latency(records):
    rows = [row for name, row in records.items() if name.startswith('extra')]
    if not rows:
        return None
    result = dict(client_ms=median(r['first_ms'] for r in rows),
                  server_ms=median(r['engine']['first_visible_ms'] for r in rows),
                  gap_ms=median(r['first_ms'] - r['engine']['first_visible_ms'] for r in rows))
    if all('http' in r for r in rows):
        result.update(reused=sum(r['http']['reused'] for r in rows),
                      connect_ms=median(r['http']['connect_ms'] for r in rows),
                      request_to_headers_ms=median(r['http']['request_to_headers_ms'] for r in rows))
    for key in ('http_body_ms', 'http_parse_ms', 'http_admit_ms'):
        if all(key in r['engine'] for r in rows):
            result[key] = median(r['engine'][key] for r in rows)
    return result


def summary(records):
    engines = [r['engine'] for r in records.values()]
    sequence = {name: dict(new=r['new_tokens'], cached=r['engine']['cached_tokens'],
                           steps=r['engine']['output_tokens']-1) for name, r in records.items()}
    steps = sum(e['output_tokens']-1 for e in engines)
    ms = sum(e['decode_ms'] for e in engines)
    return dict(sequence=sequence, total_ms=sum(r['total_ms'] for r in records.values()),
                initial_ms=engines[0]['prompt_ms'], follow_ms=sum(e['prompt_ms'] for e in engines[1:]),
                decode_ms=ms, steps=steps, decode_tps=1000*steps/ms if ms else None,
                batches=sum(e['verified_batches'] for e in engines), **verification(engines))


def check(records, fixed=None, short_turns=False, keep_alive=False):
    probes = PREFIX if fixed else ()
    extra = tuple(f'extra{i}' for i in range(len(SHORT))) if short_turns else ()
    check_records(records, (*PREFIX, 'fill', *extra), cached=('follow', 'fill', *extra), probes=probes)
    previous = 0
    for i, (name, row) in enumerate(records.items()):
        e = row['engine']
        if row.get('http', {}).get('reused', False) != (keep_alive and i > 0):
            raise ValueError(f'{name}: unexpected connection reuse. Check --http-keep-alive and idle timeout.')
        if not row['ok'] or not row['sampling'] or (name not in probes and row['finish'] != 'stop'):
            raise ValueError(f'{name}: bad output structure, stop or sampling')
        if name in probes and not (e['output_tokens'] == e['max_tokens'] == 1):
            raise ValueError(f'{name}: expected one cache priming token')
        if fixed and e['cached_tokens'] != previous:
            raise ValueError(f'{name}: expected to reuse {previous} input tokens')
        previous = e['input_tokens']
    if fixed and records['fill']['input_sha256'] != fixed['fill_input_sha256']:
        raise ValueError('Fill input does not match the captured free run')


def audit(new, old):
    fixed = new.get('fixed_history')
    if fixed != old.get('fixed_history'):
        raise ValueError('Different history mode or source')
    short = old.get('short_turns', False)
    if short != new.get('short_turns', False):
        raise ValueError('Different short-turn mode')
    for report in (old, new):
        check(report['records'], fixed, short, report.get('client_keep_alive', False))
    context = check_context(new, old, ('config', 'material'))
    context['history_mode'] = 'fixed' if fixed else 'free'
    context['client_keep_alive'] = [r.get('client_keep_alive', False) for r in (old, new)]
    # The original snapshots only have command-line options, without device or weight identities.
    if new.get('config', new)['options'] != old.get('config', old)['options']:
        raise ValueError('Different options')
    return pair_reports(new['records'], old['records'], context)


def saved_ms(new, old, pairing):
    if pairing['missing'] or pairing['changed_output']:
        raise ValueError(f'Cannot pair runs: {pairing}')
    a, b = summary(old['records']), summary(new['records'])
    return {k: v-b[k] for k, v in a.items() if k.endswith('_ms')}


def compare(new, old):
    return saved_ms(new, old, audit(new, old)['pairing'])


def history_path(name):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
        raise argparse.ArgumentTypeError('Use a local label, e.g. r27-review')
    return HISTORY / (name + '.json')


def save_history(path, report, messages):
    # Only the two assistant replies from this benchmark, never arbitrary user messages.
    replies = [m['content'] for m in messages if m['role'] == 'assistant'][:2]
    data = dict(material=report['material'], source_sha256=report['exe']['sha256'],
                fill_input_sha256=report['records']['fill']['input_sha256'], replies=replies)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)


def payload(case, i, history, probe=False):
    _, text, temp, p, k, cap = case
    sampling = dict(temperature=temp, top_p=p, top_k=k, seed=3792+i)
    body = dict(messages=[*history, wf.user(text)], max_tokens=1 if probe else cap, reasoning_effort='off',
                stream=True, stream_options={'include_usage': True}, **sampling)
    return body, sampling


def load_history(path, cases):
    data = json.loads(path.read_bytes())
    fixed = {key: data[key] for key in ('material', 'source_sha256', 'fill_input_sha256')}
    replies = data['replies']
    if fixed['material'] != wf.digest(cases) or len(replies) != len(PREFIX):
        raise ValueError('Wrong history fixture')
    history = []
    for case, reply in zip(cases, replies):
        history.extend((wf.user(case[1]), dict(role='assistant', content=reply)))
    body, _ = payload(cases[-1], len(PREFIX), history)
    if wf.digest(body) != fixed['fill_input_sha256']:
        raise ValueError('Captured fill input changed')
    return fixed, replies


def run(args):
    records, history = {}, []
    cases = tasks()
    if args.short_turns:
        cases.extend((f'extra{i}', text, .6 if k else 0, .95, k, args.short_max) for i, (text, k) in enumerate(SHORT))
    config = dict(gpu=args.gpu, context=args.context, options=args.options)
    report = dict(weights=weights_id(args), exe=identity(args.ae, True), config=config,
                  material=wf.digest(cases), records=records)
    if args.short_turns:
        report['short_turns'] = True
    if not report['weights']:
        raise ValueError('Expected a two-part Flash GGUF directory')
    fixed = None
    if args.fixed_history:
        fixed, replies = load_history(args.fixed_history, cases)
        report['fixed_history'] = fixed
    with launch(args) as server, server.serial(args.keep_alive) as client:
        report.update(startup_s=server.startup, plan=server.plan, client_keep_alive=args.keep_alive)
        start = time.perf_counter()
        for i, case in enumerate(cases):
            name = case[0]
            probe = fixed is not None and name in PREFIX
            body, sampling = payload(case, i, history, probe)
            row, reply = wf.capture(client, start, name, body)
            if row.get('error'):
                raise RuntimeError(row['error'])
            row['http'] = client.last_http
            if probe:
                row.update(sampling=sampling, ok=row['finish'] == 'length', cache_probe=True)
                reply = dict(role='assistant', content=replies[i])
            else:
                row.update(sampling=sampling, ok=row['finish'] == 'stop' and not reply.get('tool_calls')
                           and valid(name, reply['content']))
            records[name] = row
            history = [*body['messages'], reply]
        _, drained, balanced = wf.ledger_check(server, records)
    if not drained or not balanced:
        raise ValueError('Request ledger did not reconcile')
    report['devices'] = report_devices(args.ae, server.plan)
    report['summary'] = summary(records)
    try:
        check(records, fixed, args.short_turns, args.keep_alive)
        if args.short_turns:
            report['summary']['short_medians'] = short_latency(records)
        if args.save_history:
            save_history(args.save_history, report, history)
        print(report['summary'])
        if args.baseline:
            baseline = json.loads(args.baseline.read_bytes())
            report['comparison'] = audit(report, baseline)
            print(report['comparison']['pairing'])
            print('Saved ms', saved_ms(report, baseline, report['comparison']['pairing']))
    finally:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    if sys.argv[1:2] == ['compare']:
        sys.exit(offline(audit))
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('ae', 'weights', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=65536)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--keep-alive', action='store_true')
    group = parser.add_mutually_exclusive_group()
    parser.add_argument('--short-max', type=int, default=160, help='Maximum generated tokens per extra turn')
    group.add_argument('--short-turns', action='store_true')
    group.add_argument('--save-history', type=history_path, metavar='NAME')
    group.add_argument('--fixed-history', type=history_path, metavar='NAME')
    parser.add_argument('options', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.short_max < 1 or (args.short_max != 160 and not args.short_turns):
        parser.error('--short-max needs --short-turns and a positive limit')
    if args.out.exists():
        parser.error('Choose a new --out path')
    if args.save_history and (args.save_history.exists() or args.save_history == args.out.resolve()):
        parser.error('Choose a new --save-history label')
    run(args)
