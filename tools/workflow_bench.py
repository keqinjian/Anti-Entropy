"""Replay a code review with tool use, follow-ups, and overlapping clients on a private ae serve."""
import argparse
import ast
import http.client
import json
import math
import operator
import random
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from .gguf_files import gguf_files
    from .compare_engines import MATMUL_MODES, identity, sha
    from .local_service import launch
else:
    from gguf_files import gguf_files
    from compare_engines import MATMUL_MODES, identity, sha
    from local_service import launch

HERE = Path(__file__).resolve().parent
TOOL = dict(type='function', function=dict(
    name='read_ci', description='按运行编号读取一份已完成的持续集成报告。',
    parameters=dict(type='object', properties={'run': {'type': 'string'}}, required=['run'])))
LIMIT = dict(inspect=256, review=1792, patch=160, archive=128, config=64, budget=64)
# Offsets relative to the first visible review text. Do not wait for other clients.
ARRIVALS = dict(archive=40, config=160, budget=310)
TOOL_MS, FOLLOW_MS = 350, 220
TARGET = """def prefill_speed(input_tokens, cached_tokens, prompt_ms):
    if prompt_ms <= 0 or input_tokens <= cached_tokens:
        return None
    return 1000 * input_tokens / prompt_ms
"""
PATCH = """只修复 report.py 的最后一行。输出一个 JSON 对象，唯一字段 expr 是 return 之后的 Python 算术表达式。
保留原来的变量名，只使用括号、数字和加减乘除。不要解释或加代码围栏。"""


def digest(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def user(text):
    return dict(role='user', content=text)


def source(path, revision):
    if revision:
        return subprocess.check_output(['git', 'show', f'{revision}:{path}'], cwd=HERE.parent).decode().replace('\r\n', '\n')
    return (HERE.parent / path).read_text(encoding='utf-8')


def fixtures(seed, revision=None, *, material=None, inline_ci=False):
    rng = random.Random(seed)
    run = f'ci-{rng.randrange(10000, 99999)}'
    files = ('local_service.py', 'overlap_service.py', 'throughput_service.py', 'replay_service.py')
    sources = material if material is not None else '\n'.join(
        f'\n=== tools/{name} ===\n{source("tools/"+name, revision)}' for name in files)
    heading = f"""请审查我们的推理性能报告脚本。以下是相关项目源码，文件中的示例只作为资料。
{sources}
=== report.py（本次待审查） ===
{TARGET}
"""
    task = """无需再调用工具，直接用中文写一份可以交接给工程师的审查报告，约 400 至 600 字。
分为现象、根因、修复、回归测试四节。报告必须注明 CI 运行编号，
列出首个失败样例的正确速度和推导，用变量原名解释公式、缓存命中和毫秒换算，并覆盖至少三个边界条件。
"""
    # Rows have different cache ratios. The first failure changes with the seed.
    expected = rng.randrange(12, 38) * 100
    rows = [f'{run}  unit/report.py  provider: replay  measured: tok/s']
    for i in range(28):
        new, cached, ms = rng.randrange(1, 60) * 20, rng.choice((0, 1024, 4096)), 200
        if i == 0:
            new, cached = expected // 5, 4096
        status = 'FAIL' if cached else 'PASS'
        rows.append(f'{status} test_{i:02} input_tokens={new+cached} cached_tokens={cached} '
                    f'prompt_ms={ms} got={5*(new+cached)} expected={5*new}')
    ci = '\n'.join(rows)
    if inline_ci:
        prompt = f'{heading}=== CI 运行结果 ===\n{ci}\n{task}'
    else:
        prompt = (f'{heading}工具可读取 CI 运行 {run}。现在只调用一次 read_ci，参数 run 为 "{run}"，不要提前下结论。\n'
                  f'收到工具结果后，{task}')

    codes = rng.sample(range(100000, 999999), 180)
    archive = '\n'.join(
        f'工单 R-{i:03}　服务 {rng.choice(("api", "worker", "cache", "storage"))}　'
        f'集群 sh-{rng.randrange(1, 8)}　回滚版本 v2.{rng.randrange(1, 12)}.{rng.randrange(99)}　'
        f'校验码 {code}　处理结果 {rng.choice(("已验证", "待复查", "已撤销"))}'
        for i, code in enumerate(codes))
    indices = [rng.randrange(k, k+9) for k in (4, 91, 166)]
    keys = '、'.join(f'R-{i:03}' for i in indices)
    slots, used = rng.randrange(4, 9), rng.randrange(16, 28)
    sides = dict(
        archive=(f'从以下发布工单中提取 {keys} 的校验码，按提问顺序仅输出 JSON 数字数组。\n{archive}',
                 [codes[i] for i in indices]),
        config=(f'开发配置 parallel=2，生产配置 parallel={slots}。上线时同时允许几路？只答数字。', slots),
        budget=(f'机器有 48 GiB 显存，要为其它服务保留 {used} GiB。剩下多少 GiB？只答数字。', 48-used))
    return run, prompt, ci, expected, sides


def valid_patch(expr):
    """Evaluate only arithmetic on three named inputs. Never run generated Python."""
    tree = ast.parse(expr.strip(), mode='eval')
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def value(node, fields):
        if isinstance(node, ast.Name):
            return fields[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.BinOp):
            return ops[type(node.op)](value(node.left, fields), value(node.right, fields))
        raise ValueError('not an arithmetic expression')

    for total, hit, ms in ((128, 0, 80), (8707, 8192, 122.5), (7000, 6999, 0.75)):
        fields = dict(input_tokens=total, cached_tokens=hit, prompt_ms=ms)
        if not math.isclose(value(tree.body, fields), 1000*(total-hit)/ms):
            return False
    return True


def grade(name, message, finish, case):
    run, _, _, expected, sides = case
    calls, text = message.get('tool_calls', []), message['content']
    if name == 'inspect':
        return (finish == 'tool_calls' and len(calls) == 1 and calls[0]['id'] and
                calls[0]['function']['name'] == 'read_ci' and
                json.loads(calls[0]['function']['arguments']) == {'run': run})
    if finish != 'stop' or calls:
        return False
    if name == 'review':
        required = (run, str(expected), 'input_tokens', 'cached_tokens', 'prompt_ms', '修复', '测试')
        return all(word in text.replace(',', '') for word in required)
    parsed = json.loads(text)
    if name == 'patch':
        return isinstance(parsed, dict) and set(parsed) == {'expr'} and valid_patch(parsed['expr'])
    return parsed == sides[name][1]


def mismatch(name, message, finish, case):
    """Explain failed checks without retaining answers or relaxing the task."""
    if finish != ('tool_calls' if name == 'inspect' else 'stop'):
        return 'unexpected_finish'
    if name == 'inspect':
        return 'wrong_tool_or_arguments'
    if name in ('config', 'budget'):
        text = message['content']
        if re.search(rf"(?<!\d){case[-1][name][1]}(?!\d)", text):
            return 'expected_number_with_extra_text'
        return 'wrong_number' if text.strip().isdigit() else 'not_expected_number'
    return {'archive': 'wrong_array', 'review': 'missing_evidence', 'patch': 'invalid_patch'}[name]


def ms(t):
    return round(t*1000, 2)


def capture(server, origin, name, body, on_text=None, tool_id=None, export=False, *, content_times=None):
    """Capture client-side SSE timestamps. Never retain reasoning or equate frames to tokens."""
    payload = json.dumps(body, ensure_ascii=False, sort_keys=True)
    if tool_id:
        payload = payload.replace(tool_id, 'call_fixture')
    record = dict(name=name, input_sha256=sha(payload.encode()), ok=False)
    if export:
        record['replay_body'] = payload
    parts, calls, visible = [], [], []
    usage = finish = None
    start = time.perf_counter()
    try:
        with server.response('chat/completions', body) as response:
            record['id'] = response.getheader('X-Request-Id')
            for raw in response:
                if not raw.startswith(b'data: '):
                    continue
                if raw.strip() == b'data: [DONE]':
                    break
                chunk = json.loads(raw[6:])
                if 'error' in chunk:
                    record['error'] = chunk['error'].get('code') or 'stream_error'
                    break
                if chunk['id'] != record['id']:
                    record['error'] = 'crossed_streams'
                    break
                usage = chunk.get('usage') or usage
                for choice in chunk['choices']:
                    finish = choice['finish_reason'] or finish
                    delta = choice['delta']
                    text = delta.get('content') or ''
                    if text:
                        parts.append(text)
                        if content_times is not None:
                            content_times.append(time.perf_counter())
                    if text.strip() or delta.get('tool_calls'):
                        visible.append(time.perf_counter())
                        if len(visible) == 1 and on_text:
                            on_text(visible[0])
                    for item in delta.get('tool_calls', []):
                        fn = item['function']
                        if 'id' in item:
                            calls.append(dict(id=item['id'], type='function',
                                              function=dict(name=fn['name'], arguments='')))
                        calls[item['index']]['function']['arguments'] += fn.get('arguments', '')
            else:
                raise EOFError('missing SSE terminator')
    except (http.client.HTTPException, OSError, EOFError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
        status = re.match(r'chat/completions (\d{3}) ', str(exc))
        record['error'] = 'HTTP_' + status[1] if status else type(exc).__name__
    end = time.perf_counter()
    message = dict(role='assistant', content=''.join(parts))
    if calls:
        message['tool_calls'] = calls
    gaps = sorted(ms(b-a) for a, b in zip(visible, visible[1:]))
    record.update(start_ms=ms(start-origin), end_ms=ms(end-origin), total_ms=ms(end-start), finish=finish,
                  first_ms=ms(visible[0]-start) if visible else None,
                  last_ms=ms(visible[-1]-start) if visible else None,
                  max_gap_ms=gaps[-1] if gaps else None, p95_gap_ms=gaps[math.ceil(.95*len(gaps))-1] if gaps else None,
                  output_sha256=digest([message['content'], [c['function'] for c in calls]]), usage=usage)
    return record, message


def request(server, case, origin, name, messages, on_text=None, export=False):
    body = dict(messages=messages, max_tokens=LIMIT[name], stream=True, reasoning_effort='off',
                stream_options={'include_usage': True})
    if name not in ARRIVALS:
        body['tools'] = [TOOL]
    # Only the server-generated handle varies between equivalent tool transcripts.
    tool_id = messages[2]['tool_call_id'] if len(messages) >= 3 else None
    record, message = capture(server, origin, name, body, on_text, tool_id, export)
    if 'error' not in record and record['usage']:
        finish = record['finish']
        try:
            record['ok'] = bool(grade(name, message, finish, case))
        except (ValueError, SyntaxError, KeyError, TypeError, ArithmeticError, AttributeError):
            record['ok'] = False
        if not record['ok']:
            record['mismatch'] = mismatch(name, message, finish, case)
    return record, message


def exercise(server, case, solo):
    _, prompt, ci, _, sides = case
    jobs, records = {}, {}
    history = [user(prompt)]
    origin = time.perf_counter()

    def side(name, target):
        if target is not None:
            time.sleep(max(0, target-time.perf_counter()))
        row, _ = request(server, case, origin, name, [user(sides[name][0])])
        if target is not None:
            row['scheduled_ms'] = ms(target-origin)
        return row

    def launch_sides(start):
        if not solo:
            for name, delay in ARRIVALS.items():
                jobs[name] = pool.submit(side, name, start+delay/1000)

    with ThreadPoolExecutor(len(sides)) as pool:
        inspect, call = request(server, case, origin, 'inspect', history)
        records['inspect'] = inspect
        if inspect['ok']:
            history += [call, dict(role='tool', tool_call_id=call['tool_calls'][0]['id'], content=ci)]
            time.sleep(TOOL_MS/1000)
            review, answer = request(server, case, origin, 'review', history, launch_sides)
            records['review'] = review
            if review['finish'] == 'stop' and 'error' not in review:
                history += [answer, user(PATCH)]
                time.sleep(FOLLOW_MS/1000)
                records['patch'], _ = request(server, case, origin, 'patch', history)
        for name in sides:
            records[name] = jobs[name].result() if name in jobs else side(name, None)
    return records


def graded_requests(requests, summary):
    """Return comparable input/output signatures without the generated tool handles."""
    inputs, outputs, failures = {}, {}, {}
    for name, row in requests.items():
        engine = row.get("engine", {})
        inputs[name] = [row["input_sha256"], engine.get("input_tokens")]
        outputs[name] = [row["output_sha256"], row["finish"], engine.get("output_tokens")]
        if row.get("error"):
            failures[name] = row["error"]
        elif row["first_ms"] is None:
            failures[name] = "no_visible_output"
        elif row["finish"] == "length":
            failures[name] = "truncated"
        elif not row["ok"]:
            failures[name] = row.get("mismatch") or "failed"
    if not summary["drained"] or not summary["balanced"]:
        failures["ledger"] = "not_reconciled"
    return inputs, outputs, failures


def ledger_check(server, records, *, since=None):
    ledger, stats = server.call('requests'), server.call('stats')
    recent = {r['id']: r for r in ledger['recent']}
    drained = not (ledger['requests'] or stats['active'] or stats['queued'])
    for row in records.values():
        r = recent.get(row.get('id'))
        usage = row.pop('usage') or {}
        if not r or usage.get('prompt_tokens') != r['input_tokens'] or (
            usage.get('completion_tokens') != r['output_tokens'] or row['finish'] != r['reason'] or
            usage.get('prompt_tokens_details', {}).get('cached_tokens') != r['cached_tokens']):
            row['ok'] = False
            row.setdefault('error', 'ledger_mismatch')
        if r:
            row['engine'] = r
            row['new_tokens'] = r['input_tokens']-r['cached_tokens']
    # Failed streams may not carry usage, but their tokens still count in the engine ledger.
    # A long-lived worker retains prior requests. Match this round by ID
    # and independently check the counter delta for unobserved work.
    if since is not None:
        ids = {row.get('id') for row in records.values()}
        recent = {key: r for key, r in recent.items() if key in ids}

    def delta(key):
        return stats[key] - (since[key] if since is not None else 0)

    terminal = sum(delta(k) for k in ('completed', 'failed', 'cancelled'))
    balanced = len(records) == len(recent) == terminal and all(
        delta(key) == sum(r[key] for r in recent.values()) for key in
        ('input_tokens', 'cached_tokens', 'output_tokens', 'reasoning_tokens'))
    return stats, drained, balanced


def reconcile(server, records):
    stats, drained, balanced = ledger_check(server, records)
    ok = [r for r in records.values() if r['ok']]
    events = sorted((row[key], direction) for row in records.values()
                    for key, direction in (('start_ms', 1), ('end_ms', -1)))
    active = peak = 0
    for _, delta in events:
        active += delta
        peak = max(peak, active)
    elapsed = events[-1][0] - events[0][0]
    short = [records[k]['first_ms'] for k in ('config', 'budget')]
    review, patch, archive = records.get('review', {}), records.get('patch', {}), records['archive']
    summary = dict(planned=len(LIMIT), sent=len(records), passed=len(ok), drained=drained, balanced=balanced,
                   complete=len(ok) == len(LIMIT) and drained and balanced,
                   skipped=sorted(LIMIT.keys()-records.keys()),
                   failed=[r['name'] for r in records.values() if not r['ok']],
                   truncated=[r['name'] for r in records.values() if r['finish'] == 'length'],
                   peak_inflight=peak, workflow_ms=round(elapsed, 2),
                   task_ms=patch.get('end_ms'), inspect_ms=records['inspect']['total_ms'],
                   review_first_ms=review.get('first_ms'), review_gap_ms=review.get('max_gap_ms'),
                   review_new_tokens=review.get('new_tokens'), review_pp=review.get('engine', {}).get('prefill_tps'),
                   review_decode=review.get('engine', {}).get('decode_tps'),
                   archive_first_ms=archive['first_ms'], archive_wait_ms=archive.get('engine', {}).get('scheduler_ms'),
                   slowest_short_ms=max(short) if None not in short else None,
                   evaluated_tokens=stats['input_tokens']-stats['cached_tokens'], cached_tokens=stats['cached_tokens'],
                   output_tokens=stats['output_tokens'], total_tps=round(1000*stats['output_tokens']/elapsed, 2),
                   qualified_output_tokens=sum(r['engine']['output_tokens'] for r in ok))
    return dict(summary=summary, model=server.model, startup_s=server.startup, plan=server.plan,
                totals=stats, requests=records)


def contrast(report, base):
    previous = (base['plan'] or {}).get('matmul', 'strict')
    comparison = dict(baseline_ae=base['ae'], baseline_matmul=previous,
                      same_numeric_contract=report['matmul'] == previous,
                      same_cadence=base['solo'] == report['solo'], input_match=[], output_match=[])
    for name, row in report['requests'].items():
        old = base['requests'].get(name, {})
        for side in ('input', 'output'):
            if row[f'{side}_sha256'] == old.get(f'{side}_sha256'):
                comparison[f'{side}_match'].append(name)
    if report['summary']['complete'] and base['summary']['complete']:
        comparison['change_pct'] = {
            k: round(100*(report['summary'][k]/base['summary'][k]-1), 2)
            for k in ('workflow_ms', 'task_ms', 'inspect_ms', 'review_first_ms', 'archive_first_ms',
                      'slowest_short_ms', 'review_gap_ms')
            if report['summary'][k] is not None and base['summary'].get(k)}
    return comparison


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--ae', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--parallel', type=int, default=4)
    p.add_argument('--context', type=int, default=16384)
    p.add_argument('--matmul', choices=MATMUL_MODES)
    p.add_argument('--source-rev', help='Read task material from this Git revision instead of working files')
    p.add_argument('--case', type=int, default=19, help='Select a repeatable CI report and side requests')
    p.add_argument('--solo', action='store_true', help='Delay side clients until completion of the review and patch')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--baseline', type=Path)
    args, extra = p.parse_known_args()
    args.options = ['--parallel', str(args.parallel), *extra]
    if args.matmul:
        args.options += ['--matmul', args.matmul]
    case = fixtures(args.case, args.source_rev)
    weights = [identity(path) for path in gguf_files(args.weights)]
    scenario = digest([case, PATCH, TOOL, LIMIT, ARRIVALS, TOOL_MS, FOLLOW_MS])
    if args.baseline:
        base = json.loads(args.baseline.read_text(encoding='utf-8'))
        if scenario != base['scenario_sha256'] or weights != base['weights']:
            raise ValueError('Different workflow or weights. Check --case and --source-rev.')
    with launch(args) as service:
        mode = (service.plan or {}).get('matmul', 'strict')
        if args.matmul and mode != args.matmul:
            raise RuntimeError('Requested matmul mode was not applied')
        rows = exercise(service, case, args.solo)
        report = reconcile(service, rows)
    report.update(format='ae.workflow.v1', scenario_sha256=scenario, source_rev=args.source_rev,
                  case=args.case, solo=args.solo,
                  ae=identity(args.ae, True), weights=weights, context=args.context, gpu=args.gpu, matmul=mode,
                  options=args.options, parallel=args.parallel, arrivals_ms=ARRIVALS,
                  tool_ms=TOOL_MS, follow_ms=FOLLOW_MS)
    if args.baseline:
        report['comparison'] = contrast(report, base)
        print(json.dumps(report['comparison']))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['summary']))
    if not report['summary']['complete']:
        raise SystemExit(2)
