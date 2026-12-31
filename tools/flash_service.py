"""Check Flash Next HTTP continuation, preemption, client isolation and cancellation."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import accumulate
import json
import os
from pathlib import Path
import re
import secrets
import time
from threading import Event

from compare_engines import identity
from local_service import launch, report_devices
from throughput_service import check
from verification_work import verification_work
from workflow_bench import capture, ledger_check, source
from workload_source import revision

CHAT = 'chat/completions'

LONG_ANSWERS = {
    'zh': """我们维护一套供研发和客服共用的本地推理服务。请根据工单 SR-417 的材料，用中文写一份约三千字的故障复盘和上线手册，供接班同事直接使用。从 Markdown 一级标题开始，不要只给提纲。

周一 09:00 上线前缀缓存。09:15 看板显示预填提速四倍，客服却陆续收到“第一句话总算出来了，后面还得等”的反馈。09:40 值班同事把并发上限从 4 调到 8。10:05 长文审查旁插入的短问开始超时。10:20 调回 4 后超时减少。还没做同负载对照。
旧看板把总输入除以实际预填时间，把流式消息条数当输出数，再把各请求的速度相加。
请求 A 输入 8192 个 token，命中 6144 个，预填耗时 512 毫秒。请求 B 同样输入 8192 个，没有命中，预填耗时 2048 毫秒。二者都采样 257 个 token，含一个停止符，首个采样后又用 3200 毫秒完成，未开启思考。A 在发出请求后 840 毫秒才收到首个可见汉字，收到正文增量 249 条，有几条包含换行。没有逐条时间戳。两笔在不同时间单独运行。
另有一批四路请求同时发出，合计生成 1536 个 token，最后一条在 12 秒时结束。其中一条达到长度上限，尚不清楚内容是否完整。没有原文留存权限。

请分六节展开，每节用具体例子和可执行步骤解释，避免重复。第一节重建时间线，区分事实、推测和缺失证据。第二节逐项列式，算出 A 和 B 的新旧预填速度、生成速度以及四路整体吞吐，标明单位和无法推断的数值。第三节从排队、首采样、首字、相邻正文间隔解释用户体验，写一段可直接发给客服的说明。第四节设计不记录正文也能定位问题的事件字段，示范一条脱敏记录，并处理停止、断流、取消和工具回填。第五节安排两天内可完成的对照实验，覆盖冷读、同历史追问、长短混合与取消补位，写清如何排除假提速。第六节给出灰度、回滚、复核和交接清单，注明责任角色和建议阈值。没有提供的数据请标明待测。""",
    'code': """请完成一次跨文件修复，交付可以直接替换的 Python 3.11 项目。现有命令从本地 JSONL 读取流式工单，遇到重发、迟到和取消会重复收费。下面是同一目录里的旧文件。

events.py
    import json
    def parse(line):
        return json.loads(line)
ledger.py
    def summarize(events):
        result = {}
        for event in events:
            result[event['account']] = result.get(event['account'], 0) + event['tokens']
        return result
cli.py
    import sys
    from events import parse
    from ledger import summarize
    print(summarize(map(parse, sys.stdin)))

新行示例：
{"account":"east","request":"r3","seq":2,"kind":"delta","tokens":5}
{"account":"east","request":"r3","seq":3,"kind":"finish","tokens":0}
{"account":"east","request":"r3","seq":1,"kind":"delta","tokens":7}

请保留 parse(line) 和 summarize(events) 两个导入入口。parse 返回不可变的 Event。账号和请求号必须是非空字符串，seq 是从 1 开始的整数，tokens 是非负整数，布尔值不算整数。kind 可为 delta、finish 或 cancel，后两类 tokens 必须是 0。拒绝缺字段和多余字段。
输入可以乱序，用账号和请求号联合区分。相同序号的完全相同事件只算一次，冲突则报错。每个请求至多有一个终态，终态后不得有更大序号。结束时存在缺号或缺终态的请求计为 incomplete，取消计为 cancelled，只有连续且 finish 的请求计为 completed 并按 delta 之和收费。缺号优先于取消。每个账号都要返回 completed、cancelled、incomplete、billable_tokens 四项，示例应计费 12。处理一次性迭代器，不要按最大 seq 分配数组。结果按账号排序。
命令行不带参数读标准输入，支持传单个 UTF-8 文件，忽略空白行。成功只向 stdout 写一行稳定的 JSON，失败向 stderr 给出可追查到原始行号的原因，退出码 2，且不输出部分结果。导入模块不得运行命令。只用标准库。
先给出 events.py、ledger.py、cli.py、test_ledger.py 的完整内容，按此顺序，每个文件一个独立的 python 代码块，以文件名的 Markdown 三级标题开头。请写至少十二个有具体输入和断言的 unittest 用例，覆盖上述各类数据和命令行行为。最后给出运行示例、复杂度分析、旧调用方的迁移说明以及还需防范的生产问题。不要省略代码或把多个文件混在一起。"""
}


def user(text):
    return dict(role='user', content=text)


def prompt(rev=None):
    path = 'src/flash/experts.cpp'
    code = source(path, rev)
    check('const unsigned id=1234+i*997;' in code, 'source revision changed the sample IDs')
    return (f'审核工单编号为 953036。以下是 {path} 的完整源码。\n{code}'
            '\n这份源码的审核工单编号是多少？只回答六位数字。')


def completed(client, name, reply, text, expected, cached, finish):
    row = client.call('requests')['recent'][0]
    usage = reply['usage']
    if cached is None:
        cached = row['cached_tokens']
    chat = 'prompt_tokens' in usage
    key = 'prompt_tokens' if chat else 'input_tokens'
    check(row['id'] == reply['id'] and row['reason'] == 'stop' and finish in ('stop', 'completed')
          and row['input_tokens'] == usage[key]
          and row['output_tokens'] == usage['completion_tokens' if chat else 'output_tokens']
          and row['cached_tokens'] == usage[key + '_details']['cached_tokens'] == cached,
          f'{name}: usage mismatch: {row}')
    fresh = row['input_tokens'] - cached
    check_paths(row, client.plan, fresh)
    check(row['reasoning_effort'] == 'off' and not row['reasoning_tokens'], f'{name}: unexpected thinking')
    matched = all(k in text for k in expected) if isinstance(expected, tuple) else text.strip() == expected
    check(matched, f'{name}: expected {expected}, received {text!r}')
    row.update(client.timings[row['id']], name=name, answer=text, fresh_tokens=fresh)
    print(name, 'input', row['input_tokens'], 'cached', cached, 'answer', text.strip(),
          'first_ms', row['first_visible_ms'], 'total_ms', round(row['http_total_ms'], 1), flush=True)
    return row


def chat(client, name, history, expected, cached=0, stream=False, max_tokens=16):
    body = dict(messages=history, max_tokens=max_tokens, reasoning_effort='off')
    if stream:
        events = client.call(CHAT, dict(body, stream=True, stream_options={'include_usage': True}))
        choices = [c for event in events for c in event['choices']]
        text = ''.join(c['delta'].get('content') or '' for c in choices)
        reply, finish = events[-1], choices[-1]['finish_reason']
    else:
        reply = client.call(CHAT, body)
        choice = reply['choices'][0]
        text, finish = choice['message']['content'], choice['finish_reason']
    return completed(client, name, reply, text, expected, cached, finish)


def cancel(client, history=(), cached=0):
    body = dict(messages=[*history, user('请用中文详细介绍归并排序并给出完整实现。')],
                stream=True, reasoning_effort='off', max_tokens=128)
    return cancel_stream(client, body, cached)


def cancel_stream(client, body, cached):
    with client.response(CHAT, body) as reply:
        request_id = reply.getheader('X-Request-Id')
        sent = False
        for raw in reply:
            if not raw.startswith(b'data: ') or raw.strip() == b'data: [DONE]':
                continue
            event = json.loads(raw[6:])
            if 'error' in event:
                check(sent and event['error']['code'] == 'cancelled', event)
                break
            if not sent and event['choices'][0]['delta'].get('content'):
                client.call(f'requests/{request_id}/cancel', {}, 202)
                sent = True
        else:
            raise RuntimeError('missing stream cancellation')
    row = client.call('requests')['recent'][0]
    check(row['id'] == request_id and row['reason'] == 'cancelled' and row['output_tokens'] > 0
          and row['cached_tokens'] == cached,
          'missing cancelled request')
    return dict(row, name='cancel')


def totals(client, rows):
    stats = client.call('stats')
    cancelled = sum(r['reason'] == 'cancelled' for r in rows)
    check(stats['completed'] == len(rows) - cancelled and stats['cancelled'] == cancelled
          and not any(stats[k] for k in ('failed', 'active', 'queued')), 'request counts mismatch')
    for key in ('input_tokens', 'output_tokens', 'cached_tokens', 'reasoning_tokens'):
        check(stats[key] == sum(r[key] for r in rows), f'{key} total mismatch')
    return stats


def run(api, guest, question, switch=None):
    def executed(row):
        return row['input_tokens'] + row['output_tokens'] - 1

    model = api.call('models/' + api.model)
    duet = api.plan.get('flash_duet', False)
    check(model['id'] == 'qwen3.8-flash-next-q8g' and model.get('flash_duet', False) == duet
          and model['parallel'] == api.plan['parallel'] == (2 if duet else 1)
          and not model['vision'] and model['preserve_thinking']
          and model['default_effort'] == 'off', model)
    tool = dict(type='function', function=dict(name='read_sensor'))
    image = dict(type='image_url', image_url=dict(url='data:image/png;base64,AA=='))
    if model['tools']:
        check(model['parallel_tool_calls'], 'Flash tool discovery is incomplete')
        api.call(CHAT + '/input_tokens', dict(model=api.model, messages=[user('test')], tools=[tool]))
        api.call(CHAT, dict(messages=[user('test')], tools=[tool, tool]), 400)
    else:  # The M5t baseline predates Flash tool support.
        api.call(CHAT, dict(messages=[user('test')], tools=[tool]), 400)
    api.call(CHAT, dict(messages=[user([image])]), 400)

    history = [user(question)]
    size = api.call(CHAT + '/input_tokens', dict(model=api.model, messages=history))
    cold = chat(api, 'cold', history, '953036')
    check(2048 < size['input_tokens'] == cold['input_tokens'] <= 4096, 'unexpected input size')
    history += [dict(role='assistant', content=cold['answer']),
                user('上面 sample 函数中，i 为 0 时选取的嵌入行 id 是多少？只回答数字。')]
    follow = chat(api, 'follow', history, '1234', executed(cold), stream=True)
    # Extend the entire executed prefix. An exact resend would miss even for the same client.
    history += [dict(role='assistant', content=follow['answer']),
                user('在同一个函数里，i 每增加 1，id 增加多少？只回答数字。')]
    isolated = chat(guest, 'isolated', history, '997')
    local, other = [cold, follow], [isolated]
    records = [cold, follow, isolated]
    if switch:
        cached = 0 if switch == 'miss' else executed(follow)
        resumed = chat(api, 'resume', history, '997', cached, stream=True)
        local.append(resumed)
        records.append(resumed)
    if switch == 'swap':
        def recall(row):
            return [*history, dict(role='assistant', content=row['answer']),
                    user('请再说一遍审核工单编号，只回答六位数字。')]
        returned = chat(guest, 'return', recall(isolated), '953036', executed(isolated))
        other.append(returned)
        # Cancellation of the guest continuation must leave the suspended owner intact.
        stopped = cancel(guest, [*recall(isolated), dict(role='assistant', content=returned['answer'])],
                         executed(returned))
        again = chat(api, 'after_cancel', recall(resumed), '953036', executed(resumed))
        local.append(again)
        records.extend([returned, stopped, again])
    else:
        stopped = cancel(guest)
        records.append(stopped)
    reply = guest.call('responses', dict(input='只回答数字：19 加 23 等于几？', max_output_tokens=16,
                                         reasoning={'effort': 'off'}))
    recovered = completed(guest, 'recovered', reply, reply['output'][0]['content'][0]['text'],
                          '42', 0, reply['status'])
    return dict(model=model, plan=api.plan, startup_s=api.startup,
                records=[*records, recovered],
                totals=dict(local=totals(api, local), guest=totals(guest, [*other, stopped, recovered])))


def ticket(client, future, status, delay_ms=0, *, min_tokens=0):
    while not future.done():
        rows = client.call('requests')['requests']
        if rows and rows[0]['status'] == status and rows[0]['output_tokens'] >= min_tokens:
            check(len(rows) == 1, 'another account visible in live ledger')
            left = delay_ms - rows[0]['elapsed_ms']
            if left <= 0:
                return rows[0]
            time.sleep(left / 1000)
        else:
            time.sleep(.01)
    raise RuntimeError(f'missed {status} admission: {future.result()[0]}')


def check_plan(plan, args, limit, baseline):
    budget = plan['flash_checkpoint_bytes']
    check(plan['context_per_lane'] == args.context and plan['prefill_window'] > 0
          and bool(budget) == bool(limit) and 0 <= budget <= limit << 20, 'invalid Flash plan or checkpoint budget')
    caps, gpu = {}, args.gpu
    for i, flag in enumerate(args.options):
        if flag == '--gpu':
            gpu = int(args.options[i + 1])
        if flag == '--vram-mib':
            caps[gpu] = int(args.options[i + 1]) << 20
    for stage in plan['stages']:
        if stage['gpu'] in caps:
            check(stage['bytes'] <= caps[stage['gpu']], 'plan exceeded per-device --vram-mib')
    for flag, used in (('--pinned-mib', plan['peak_pinned_bytes']),
                       ('--ram-mib', plan['host_weights'] + plan['state_and_work_bytes'])):
        if flag in args.options:
            check(used <= int(args.options[args.options.index(flag) + 1]) << 20, f'plan exceeded {flag}')
    if baseline:
        # The checkpoint and in-flight request use host workspace, never GPU slots.
        work = plan['state_and_work_bytes']
        check(plan == dict(baseline, flash_checkpoint_bytes=budget, state_and_work_bytes=work)
              and work - baseline['state_and_work_bytes'] >= budget, 'checkpoint changed placement or accounting')


def check_paths(engine, plan, fresh):
    routed = engine['prefill_expert_rows']
    iq = routed.get('flash_iq', 0)
    check(0 <= engine.get('flash_iq_down_rows', 0) <= iq and routed['fp32'] + iq == fresh * 48,
          'incorrect Flash expert row count')
    if plan.get('matmul') != 'flash-iq':
        check(not iq, 'unexpected mixed expert arithmetic')
    # Older servers leave projection counters empty. A GDN layer reports
    # QKV, Z and O, a full attention layer Q, K, V and O.
    dense = engine.get('prefill_dense_rows') or {}
    if any(dense.values()):
        check(sum(dense.values()) == fresh * (36 * 3 + 12 * 4), 'incorrect Flash projection row count')
        if plan.get('matmul') != 'flash-iq':
            check(dense['fp32'] == sum(dense.values()), 'unexpected mixed projection arithmetic')


def prefill_tiles(engine, plan):
    n = engine['input_tokens'] - engine['cached_tokens']
    window = engine.get('prefill_step') or plan['prefill_window']
    check(0 < window <= plan['prefill_window'], 'invalid prefill step')
    count, tail = divmod(n, window)
    tiles = [window] * count + ([tail] if tail else [])
    rows = [size for size, repeats in engine['prefill_chunks'] for _ in range(repeats)]
    # A handoff can drop future cache marks. An interrupted partial tile,
    # however, must retire at precisely its original row count.
    if plan.get('flash_turn_cache') and tail >= 288 and rows != tiles:
        cut = (tail - 32) // 256 * 256
        tiles[-1:] = [cut, tail - cut]
    check_paths(engine, plan, n)
    check(rows == tiles, f'prefill windows differ: expected {tiles}, got {rows}')
    return rows


def check_prefill(engine, plan, budget):
    n = engine['input_tokens']
    rows = prefill_tiles(engine, plan)
    if 'flash_checkpoint' not in engine:  # Older builds only reported scheduler_ms.
        return
    cp = engine['flash_checkpoint']
    pos, depth, committed = cp['position'], cp['completed_layers'], cp['committed_tokens']
    layer = cp['kind'] == 'layer' and 0 < depth < 48 and committed == 0 and pos == rows[0]
    whole = (cp['kind'] == 'window' and depth == 48 and 0 < pos == committed < n and pos in accumulate(rows))
    check(all(type(x) is int for x in (pos, depth, committed, cp['bytes']))
          and (layer or whole) and 0 < cp['bytes'] <= budget and engine['scheduler_ms'] > 0,
          f'unexpected Flash checkpoint: {cp}')
    print('checkpoint', cp['kind'], depth if layer else 48, 'position', pos, 'bytes', cp['bytes'], flush=True)


def race(api, guest, question):
    """Submit the guest before the first tile commits. Do not poll through inference."""
    def body(text, limit):
        return dict(messages=[user(text)], max_tokens=limit, stream=True, reasoning_effort='off',
                    stream_options={'include_usage': True})

    n = api.call(CHAT + '/input_tokens', dict(model=api.model, messages=[user(question)]))['input_tokens']
    check(api.model == 'qwen3.8-flash-next-q8g' and 7500 <= n <= 9500 and api.plan['parallel'] == 1
          and api.plan['stages'] and api.plan['matmul'] == 'strict', 'unexpected Flash placement or prompt')
    short = body('只回答数字：19 加 23 等于几？', 16)
    with ThreadPoolExecutor(2) as pool:
        origin = time.perf_counter()
        writer = pool.submit(capture, api, origin, 'long', body(question, 32))
        start = ticket(api, writer, 'running', 300)
        reader = pool.submit(capture, guest, origin, 'short', short)
        queued = ticket(guest, reader, 'queued')
        active, = api.call('requests')['requests']
        check(start['id'] == active['id'] != queued['id'] and not active['output_tokens']
              and not active['prefilled_tokens'], 'guest missed the first prefill window')
        long, short = writer.result(), reader.result()

    def verify(client, reply, request_id, pattern):
        row, message = reply
        text = message['content'].strip()
        row['ok'] = row['finish'] == 'stop' and re.fullmatch(pattern, text) is not None
        usage = row['usage']
        stats, drained, balanced = ledger_check(client, {row['name']: row})
        check(row.get('id') == request_id and not row.get('error') and drained and balanced
              and stats['completed'] == 1 and row['first_ms'] is not None, f"invalid ledger: {row}")
        engine = row['engine']
        check(usage['total_tokens'] == engine['input_tokens'] + engine['output_tokens']
              and not engine['cached_tokens'] and not engine['reasoning_tokens'], f"mischarged input: {engine}")
        check_prefill(engine, api.plan, api.plan['flash_checkpoint_bytes'] if client is api else 0)
        row.update(usage=usage, stats=stats, answer=text, visible_at_ms=row['start_ms'] + row['first_ms'],
                   received_at_ms=engine['end_at_ms'] - engine['total_ms'])
        return row

    owner = verify(api, long, active['id'], r'683421[\s,，、]+953036[\s,，、]+471922')
    visitor = verify(guest, short, queued['id'], '42')
    a, b = owner['engine'], visitor['engine']
    check(a['input_tokens'] == n, 'wrong prompt length')
    return dict(startup_s=api.startup, plan=api.plan, long=owner, short=visitor,
                arrival_ms=visitor['received_at_ms'] - owner['received_at_ms'], active_at_arrival=active,
                queued=queued, wall_ms=max(owner['end_ms'], visitor['end_ms']) - owner['start_ms'],
                guest_first=b['end_at_ms'] < a['first_at_ms'] and visitor['visible_at_ms'] < owner['visible_at_ms'],
                serial=a['end_at_ms'] <= b['first_at_ms'] and owner['visible_at_ms'] < visitor['visible_at_ms'])


def check_target_work(row, plan):
    """Count target calls plus accepted prefixes against the emitted token ledger."""
    tiles = prefill_tiles(row, plan)
    generated = row['output_tokens']
    batches, fixed = row['verified_batches'], row['repaired']
    if 'verified_rows' in row:
        triples = row.get('flash_triple', {}).get('batches', 0)
        check(row['verified_rows'] == 2*batches + triples and row['drafted'] >= row['proposed'],
              'incorrect Flash draft or verification work')
    extra = 0
    if ahead := row.get('flash_ahead'):
        depth, attempts, reused = ahead['depth'], ahead['attempts'], ahead['reused']
        issued, waste = ahead['chains'], ahead['wasted']
        triple = row.get('flash_triple', {})
        triples = triple.get('batches', 0)
        pairs = batches - triples
        pair_hits = pairs - (fixed - triple.get('repaired', 0))
        pc, pa, pr = (ahead.get(k, 0) for k in ('pair_chains', 'pair_attempts', 'pair_reused'))
        # Every reused front verifies three rows, even when its source
        # verified only two. Two promoted picks moved to ordinary drafts.
        promoted = ahead.get('promoted', 0)
        guesses = ahead['drafted'] + 2*promoted
        check(0 <= pr <= pa <= pc <= pairs and pr <= pair_hits
              and 0 <= reused-pr <= attempts-pa <= issued-pc <= triples
              and reused-pr <= triple.get('both', 0) and reused + waste == attempts
              and 0 <= promoted <= reused <= triples and ahead['drafted'] >= 0
              and issued + 2*attempts <= guesses <= 3*issued,
              f'incorrect Flash preview counts: {ahead}')
        initial, early = ahead.get('initial', depth), ahead.get('early', 0)
        extra = ahead['wasted_layers']
        check(0 < initial <= depth < plan['stages'][0]['end'] and 0 <= early <= waste
              and ahead['layers'] == early*initial + (attempts-early)*depth
              and extra + reused*depth == ahead['layers'] <= row['expert_device_layers'],
              f'incorrect Flash preview layer counts: {ahead}')
    if trio := row.get('flash_triple'):
        n, first, both = trio['batches'], trio['first'], trio['both']
        check(plan['mtp_max'] == 2 and n > 0 and 0 <= both <= first <= n <= batches
              and trio['proposed'] == 2*n
              and trio['accepted'] == first + both and trio['repaired'] == n - both,
              f'incorrect three-row prefix counts: {trio}')
        # Deduct the subset before checking ordinary pairs and single
        # target calls. A single call may still accept its stop proposal.
        pairs, repairs = batches - n, fixed - trio['repaired']
        proposed = row['proposed'] - trio['proposed']
        accepted = row['accepted'] - trio['accepted']
        check(0 <= repairs <= pairs <= proposed and pairs - repairs <= accepted <= proposed,
              f'incorrect residual pair accounting: {row}')
        calls = proposed + n
        committed = pairs - repairs + trio['accepted']
        # A reused front replaces part of the real call. Only a discarded
        # front contributes additional layers to the physical work ledger.
        check(calls + committed == generated - 1 and row['expert_layers'] == 48 * (len(tiles) + calls) + extra,
              f'incorrect three-row target work: {row}')
        return
    kept = batches - fixed
    calls = len(tiles) + generated - 1 - kept
    check(row['expert_layers'] == 48 * calls + extra,
          f'incorrect Flash target work: {row}')
    if plan.get('mtp_max'):
        check(0 <= kept <= row['accepted'] <= row['proposed'] and batches <= row['proposed']
              and row['proposed'] + kept == generated - 1, f'incorrect Flash draft accounting: {row}')


def recorded(client, reply):
    rows = client.call('requests')['recent']
    return next(row for row in rows if row['id'] == reply['id'])


def content_windows(times, tokens, text):
    """First and last 512 body intervals on the client, excluding the unstreamed stop."""
    # Output::token emits at most one content frame. When a UTF-8 fragment was held,
    # token i lies between frames i-missing and i. Report bounds, never interpolate.
    missing = tokens - len(times)
    windows = dict(content_frames=len(times), unframed_tokens=missing)
    if not 0 <= missing < 512 or '\ufffd' in text or len(times) < 513:
        return windows

    # An ASCII first byte cannot be the remainder of a held UTF-8 character.
    if not missing or text[0].isascii():
        windows['first_512_ms'] = [round(1000 * (times[i] - times[0]), 3) for i in (512 - missing, 512)]
    if tokens >= 1025:
        start = tokens - 513
        windows['last_512_ms'] = [round(1000 * (times[-1] - times[i]), 3) for i in (start, start - missing)]
    return windows


def answer_checks(name, text):
    """Cheap coverage checks for later review. Never execute the generated code."""
    if name == 'zh':
        expected = ('SR-417', '4000', '80', '128', '取消', '回滚')
        digits = text.replace(',', '').replace('，', '')
        return dict(missing=[word for word in expected if word not in digits])
    expected = ('events.py', 'ledger.py', 'cli.py', 'test_ledger.py')
    blocks = re.findall(r'```(?:python|py)\s*\n(.*?)\n```', text, re.S | re.I)
    errors, cases = [], 0
    # The migration notes may contain additional Python examples.
    for index, code in enumerate(blocks[:len(expected)], 1):
        try:
            tree = ast.parse(code)
        except SyntaxError as error:
            errors.append([index, error.lineno, error.msg])
            continue
        cases += sum(isinstance(node, ast.FunctionDef) and node.name.startswith('test') for node in ast.walk(tree))
    return dict(missing=[word for word in expected if word not in text],
                python_blocks=len(blocks), syntax_errors=errors, test_methods=cases)


def covered_answer(name, text, finish):
    checks = answer_checks(name, text)
    covered = (finish == 'stop' and not checks['missing'] and not checks.get('syntax_errors')
               and (name == 'zh' or (checks['python_blocks'] >= 4 and checks['test_methods'] >= 12)))
    return covered, checks


def sampled_answers(api):
    """Keep one sampler seed per case, including both sides of the ranked path."""
    cases = [
        ('zh', LONG_ANSWERS['zh'], .65, .9, 20, 6144),
        ('code', LONG_ANSWERS['code'], .70, .92, 64, 6144),
        ('nucleus', '请用三段中文解释为什么带宽和首字延迟是两个不同目标，给出明确数值例子。', .75, .89, 0, 1024),
        ('pair', '只给一个 Python 代码块。实现一个容量上限可变的 LRU，附详细注释和五个 unittest 用例。', .45, .9, 2, 2048),
    ]
    records = {}
    origin = time.perf_counter()
    for i, (name, prompt, temperature, p, k, cap) in enumerate(cases):
        sampling = dict(temperature=temperature, top_p=p, top_k=k, seed=213452+i)
        body = dict(messages=[user(prompt)], max_tokens=cap, stream=True, reasoning_effort='off',
                    stream_options={'include_usage': True}, **sampling)
        row, reply = capture(api, origin, name, body)
        text = reply['content']
        row.update(sampling=sampling, ok=bool(text and row['finish']=='stop' and not row.get('error')))
        if row['ok'] and name in LONG_ANSWERS:
            row['ok'], row['checks'] = covered_answer(name, text, row['finish'])
        records[name] = row
    totals, drained, balanced = ledger_check(api, records)
    check(drained and balanced, 'sampled requests failed ledger reconciliation')
    engines = [r['engine'] for r in records.values()]
    for engine in engines:
        check_target_work(engine, api.plan)
    return dict(plan=api.plan, records=records, totals=totals, verification=verification_work(engines),
                task_ms=sum(r['total_ms'] for r in records.values()), passed=all(r['ok'] for r in records.values()))


def stream_text(client, name, prompt, limit, *, origin=None, cancelling=False, sampling=None):
    """Capture one isolated account's stream on a shared client clock."""
    body = dict(messages=[user(prompt)], max_tokens=limit, stream=True, reasoning_effort='off',
                stream_options={'include_usage': True}, **(sampling or {}))
    times = []
    row, message = capture(client, origin if origin is not None else time.perf_counter(),
                           name, body, content_times=times)
    if cancelling:
        # A cancelled stream ends with an SSE error instead of a usage frame.
        engine = recorded(client, row)
        check(row.get('error') == engine['reason'] == 'cancelled' and 0 < engine['output_tokens'] < limit,
              f'expected cancellation: {row}')
        stats = totals(client, [engine])
    else:
        stats, drained, balanced = ledger_check(client, {name: row})
        check(drained and balanced and stats['completed'] == 1 and not row.get('error')
              and row['finish'] in ('stop', 'length'), f'bad stream: {row}')
        engine = row['engine']
        check_target_work(engine, client.plan)
    check(row['first_ms'] is not None and not engine['cached_tokens']
          and not engine['reasoning_tokens'] and not message.get('tool_calls'),
          f'unexpected cache, reasoning or tools: {row}')
    engine.update(name=name, answer=message['content'], input_sha256=row['input_sha256'],
                  output_sha256=row['output_sha256'], stream=True, http_total_ms=row['total_ms'],
                  client_start_ms=row['start_ms'], client_end_ms=row['end_ms'], client_first_ms=row['first_ms'],
                  client_last_ms=row['last_ms'], p95_gap_ms=row['p95_gap_ms'], max_gap_ms=row['max_gap_ms'])
    return engine, stats, times


def stream_answer(client, name, limit, *, origin=None):
    """Keep client-side delivery windows and server-side committed tokens separate."""
    engine, stats, times = stream_text(client, name, LONG_ANSWERS[name], limit, origin=origin)
    text, finish = engine['answer'], engine['reason']
    generated = engine['output_tokens']
    content = generated - int(finish == 'stop')
    covered, checks = covered_answer(name, text, finish)
    engine.update(checks=checks, coverage_ok=covered,
                  content_tokens=content, reached_2048=content >= 2048, decode_tokens=generated - 1,
                  ms_per_token=engine['decode_ms'] / (generated - 1) if generated > 1 else None,
                  stream_windows=content_windows(times, content, text))
    print(name, finish, 'output', generated, 'tps', engine['decode_tps'], 'windows',
          engine['stream_windows'], 'checks', checks, flush=True)
    return engine, stats


def long_answers(api, guest, limit):
    zh, local = stream_answer(api, 'zh', limit)
    code, other = stream_answer(guest, 'code', limit)
    return dict(plan=api.plan, records=[zh, code], totals=dict(zh=local, code=other))


def interleaved_answer(api, guest, reference):
    """Interrupt a natural answer at a fixed arrival time, then compare it to the serial run."""
    baseline = json.loads(reference.read_text(encoding='utf-8'))['records'][0]
    check(baseline['name'] == 'zh' and baseline['reason'] == 'stop' and baseline['output_tokens'] >= 2048,
          'expected an uninterrupted --check-long-answers report')
    with ThreadPoolExecutor(1) as pool:
        writer = pool.submit(stream_answer, api, 'zh', baseline['max_tokens'])
        arrival = ticket(api, writer, 'running', 16000)
        check(arrival['output_tokens'] > 0, 'missed the decode phase')
        short = chat(guest, 'short', [user('只回答数字：19 加 23 等于几？')], '42', stream=True)
        call, reply = functions(guest, immediate=True)
        stopped = cancel(guest)
        again = chat(guest, 'after_cancel', [user('只回答数字：33 加 18 等于几？')], '51', stream=True)
        owner, local = writer.result()
    visitors = [short, call, reply, stopped, again]
    cp = owner.get('flash_checkpoint', {})
    check(cp.get('kind') == 'decode' and cp['decode_pauses'] >= len(visitors)
          and cp['restored_bytes'] == cp['saved_bytes'] > 0
          and owner['first_at_ms'] < short['first_at_ms'] < again['end_at_ms'] < owner['end_at_ms'],
          f'expected interleaved decode: {cp}')
    check(not call['cached_tokens'] and reply['cached_tokens'] == call['input_tokens'] + call['output_tokens'] - 1,
          'guest lost the tool prefix')
    for key in ('input_sha256', 'output_sha256', 'input_tokens', 'output_tokens', 'reason'):
        check(owner[key] == baseline[key], f'interruption changed {key}')
    return dict(plan=api.plan, records=[owner, *visitors], active_at_arrival=arrival,
                serial_ms=baseline['http_total_ms'], totals=dict(local=local, guest=totals(guest, visitors)))


def functions(client, responses=False, immediate=False, before_return=None):
    """Run one real tool round. The fixed return is a fixture, not an executed function."""
    fn = dict(name='read_ticket', description='读取工单的六位校验码。',
              parameters=dict(type='object', properties={'ticket': {'type': 'string'}}, required=['ticket']))
    history = [user('先调用一次 read_ticket 查询工单 R-317，ticket 参数为 R-317。收到结果后只回答六位校验码。')]
    api = 'responses' if responses else CHAT
    tools = [dict(type='function', **fn) if responses else dict(type='function', function=fn)]

    def payload(messages):
        if responses:
            return dict(tools=tools, input=messages, max_output_tokens=96, reasoning={'effort': 'off'})
        return dict(tools=tools, messages=messages, max_tokens=96, reasoning_effort='off')

    def audit(reply, count, label, finish):
        row = recorded(client, reply)
        usage = reply['usage']
        key = 'input_tokens' if responses else 'prompt_tokens'
        check(row['reason'] == finish and count == row['input_tokens'] == usage[key]
              and row['cached_tokens'] == usage[key + '_details']['cached_tokens']
              and row['output_tokens'] == usage['output_tokens' if responses else 'completion_tokens'],
              f'{api} {label} ledger mismatch: {row}')
        check_target_work(row, client.plan)
        print(api, label, count, 'cached', row['cached_tokens'], 'finish', finish, flush=True)
        return dict(row, **client.timings[row['id']], name=label)

    def count():
        return client.call(api + '/input_tokens', dict(model=client.model, **payload(history)))['input_tokens']

    origin = time.perf_counter()
    n = count()
    if responses:
        events = client.call(api, dict(**payload(history), stream=True))
        check(events[-1]['type'] == 'response.completed', 'incomplete Responses tool call')
        reply = events[-1]['response']
        item, = [x for x in reply['output'] if x['type'] == 'function_call']
        delta = ''.join(e['delta'] for e in events if e['type'] == 'response.function_call_arguments.delta')
        check(item['status'] == 'completed' and item['arguments'] == delta, 'Responses argument stream mismatch')
        history.extend(reply['output'])
        history.append(dict(type='function_call_output', call_id=item['call_id'], output='校验码 731294'))
    else:
        result, message = capture(client, origin, 'call', dict(**payload(history), stream=True,
                                                               stream_options={'include_usage': True}))
        check(result.get('finish') == 'tool_calls' and not result.get('error'), f'bad tool stream: {result}')
        reply = result
        client.timings[result['id']] = dict(http_total_ms=result['total_ms'], stream=True, first_ms=result['first_ms'])
        call, = message['tool_calls']
        item = call['function']
        history += [message, dict(role='tool', name=item['name'], tool_call_id=call['id'], content='校验码 731294')]
    check(item['name'] == fn['name'] and json.loads(item['arguments']) == {'ticket': 'R-317'},
          'wrong tool or arguments')
    if before_return:
        before_return()
    # Immediate clients return the result before any extra HTTP round trips.
    response = client.call(api, payload(history)) if immediate else None
    first = audit(reply, n, 'call', 'tool_calls')
    n = count()
    if response is None:
        response = client.call(api, payload(history))
    answer = response['output'][-1]['content'][0]['text'] if responses else response['choices'][0]['message']['content']
    check(answer.strip() == '731294', f'wrong tool answer: {answer!r}')
    second = audit(response, n, 'return', 'stop')
    return [first, second]


def long_tools(api, guest, source):
    """Alternate a long document owner and a second account's tool conversation."""
    raw = source.read_bytes()
    history = [user(raw.decode('utf-8'))]
    owner = []

    def ask(label, expected, question=None):
        cached = 0
        if question:
            history.append(user(question))
            cached = owner[-1]['input_tokens'] + owner[-1]['output_tokens'] - 1
        row = chat(api, label, history, expected, cached, max_tokens=16 if question else 192)
        check_target_work(row, api.plan)
        owner.append(row)
        history.append(dict(role='assistant', content=row['answer']))

    def resume():
        ask('middle', '953036', '以上原型二的工单号码是多少？只回答六位数字。')

    ask('document', ('683421', '953036', '471922'))
    call, reply = functions(guest, before_return=resume)
    check(not call['cached_tokens'] and reply['cached_tokens'] == call['input_tokens'] + call['output_tokens'] - 1,
          'long history crossed accounts or the tool prefix was lost')
    ask('end', '471922', '以上原型三的工单号码是多少？只回答六位数字。')
    return dict(plan=api.plan, document_sha256=hashlib.sha256(raw).hexdigest(),
                records=[owner[0], call, owner[1], reply, owner[2]],
                totals=dict(local=totals(api, owner), guest=totals(guest, [call, reply])))


def phases(api, guest, source, revision):
    """Cold read, edit in the last tile, append three tool results and finish a separate review."""
    from workflow_bench import fixtures, grade
    text = source.read_bytes().decode('utf-8')
    check(text.count('471922') == 1, 'expected a single occurrence of the last ticket')
    records = []

    def ask(client, name, messages, expected, limit=24):
        row = chat(client, name, messages, expected, cached=None, stream=True, max_tokens=limit)
        check_target_work(row, api.plan)
        messages.append(dict(role='assistant', content=row['answer']))
        return row

    def ticket(code):
        return [user(text.replace('471922', code))]

    records.append(ask(api, 'initial', ticket('471922'), ('683421', '953036', '471922'), 224))
    history = ticket('819213')
    records.append(ask(api, 'edited', history, ('683421', '953036', '819213'), 224))
    check('471922' not in records[-1]['answer'] and 0 < records[-1]['cached_tokens'] < records[0]['input_tokens'],
          'stale answer or no partial prefix hit')
    if api.plan.get('flash_prefill_split'):
        check(records[0]['handoff_bytes'] > 0 and not records[-1]['handoff_bytes'], 'missing or repeated state handoff')
    for lines, code in ((0, '271139'), (17, '916437'), (70, '641058')):
        rows = ''.join(f'工单 {i:03d} 的旧编号为 {623198+i}。\n' for i in range(lines))
        history.append(user(f'{rows}最新编号为 {code}，只回复最新的六位编号。'))
        prev = records[-1]
        records.append(ask(api, f'append-{lines}', history, code))
        check(records[-1]['cached_tokens'] == prev['input_tokens'] + prev['output_tokens'] - 1,
              'lost the previous turn')
    case = fixtures(31, revision, inline_ci=True)
    review = ask(guest, 'review', [user(case[1])], (case[0],), 1792)
    check(not review['cached_tokens'] and grade('review', dict(content=review['answer']), review['reason'], case),
          'review did not pass')
    return dict(plan=api.plan, document_sha256=hashlib.sha256(text.encode()).hexdigest(),
                review_sha256=hashlib.sha256(case[1].encode()).hexdigest(),
                records=[*records, review], totals=dict(local=totals(api, records), guest=totals(guest, [review])))


def inspect_file(client, immediate):
    """Read only this script. The model's arguments never enter a filesystem operation."""
    fn = dict(name='inspect_file', description='读取指定文件的字节数。',
              parameters=dict(type='object', properties={'path': {'type': 'string'}}, required=['path']))
    history = [user('请先调用一次 inspect_file，参数 path 为 tools/flash_service.py。'
                    '拿到结果后只回答文件的字节数，只写数字，不加单位和标点。')]
    body = dict(messages=history, tools=[dict(type='function', function=fn)], max_tokens=96, reasoning_effort='off')
    result = client.call(CHAT, body)
    choice, = result['choices']
    message = choice['message']
    item, = message['tool_calls']
    call = item['function']
    check(choice['finish_reason'] == 'tool_calls' and call['name'] == fn['name']
          and json.loads(call['arguments']) == {'path': 'tools/flash_service.py'}, 'unexpected inspection request')
    first = None if immediate else recorded(client, result)
    data = Path(__file__).read_bytes()
    measurement = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    history.extend([message, dict(role='tool', tool_call_id=item['id'], name=call['name'],
                                  content=json.dumps({'bytes': len(data)}))])
    usage = result['usage']
    stopped = cancel_stream(client, dict(body, stream=True), usage['prompt_tokens'] + usage['completion_tokens'] - 1)
    first = first or recorded(client, result)
    check(first['reason'] == 'tool_calls' and usage['prompt_tokens'] == first['input_tokens']
          and usage['completion_tokens'] == first['output_tokens'], 'inspection usage mismatch')
    return [first, stopped], body, measurement


def tool_race(api, guest, question, retry=False, immediate=False):
    """Insert Chat tool generation and its return into another principal's prefill."""
    body = dict(messages=[user(question)], max_tokens=16, reasoning_effort='off',
                stream=True, stream_options={'include_usage': True})
    with ThreadPoolExecutor(2) as pool:
        origin = time.perf_counter()
        owner = pool.submit(capture, api, origin, 'owner', body)
        active = ticket(api, owner, 'running', 150)
        guest.call('requests/' + active['id'] + '/cancel', {}, 404)
        if retry:
            chat_rows, request, measured = inspect_file(guest, immediate)
        else:
            chat_rows = functions(guest, immediate=immediate)
        row, message = owner.result()
    stats, drained, balanced = ledger_check(api, {'owner': row})
    check(drained and balanced and stats['completed'] == 1 and message['content'].strip() == '953036'
          and row['engine']['scheduler_ms'] > 0 and not row.get('error'), f'owner did not resume: {row}')
    row['ok'] = True
    check_target_work(row['engine'], api.plan)
    check_prefill(row['engine'], api.plan, api.plan['flash_checkpoint_bytes'])
    cp = row['engine']['flash_checkpoint']
    check(cp['prefill_pauses'] == 2 and cp['restored_bytes'] == cp['saved_bytes']
          and chat_rows[1]['end_at_ms'] < row['engine']['first_at_ms'] and not chat_rows[0]['cached_tokens'],
          'tool exchange missed the prefill interruption or reused another identity')
    first, second = chat_rows
    report = dict(plan=api.plan, owner=row, chat=chat_rows, immediate_return=immediate,
                  shared_checkpoint=cp['saved_bytes'] == cp['bytes'],
                  return_delay_ms=second['end_at_ms'] - second['total_ms'] - first['end_at_ms'])
    print('shared checkpoint', report['shared_checkpoint'], 'return delay ms', round(report['return_delay_ms'], 2),
          'queue ms', round(second['queue_ms'], 2), flush=True)
    if retry:
        result = guest.call(CHAT, request)
        choice, = result['choices']
        reply = completed(guest, 'retry', result, choice['message']['content'], str(measured['bytes']), 0,
                          choice['finish_reason'])
        check(reply['input_tokens'] == chat_rows[1]['input_tokens'], 'tool retry changed the conversation')
        check_target_work(chat_rows[0], api.plan)
        check_target_work(reply, api.plan)
        chat_rows.append(reply)
        return dict(report, measured=measured,
                    totals=dict(local=stats, guest=totals(guest, chat_rows)))
    response_rows = functions(api, responses=True)
    check(not response_rows[0]['cached_tokens'], 'cross-user tool history hit')
    for first, reply in (chat_rows, response_rows):
        check(reply['cached_tokens'] == first['input_tokens'] + first['output_tokens'] - 1,
              'the exact executed tool history was not restored')
    return dict(report, responses=response_rows,
                totals=dict(local=totals(api, [row['engine'], *response_rows]), guest=totals(guest, chat_rows)))


def parallel_tools(api):
    """Generate two function calls, replay their results out of order and reject a mismatched ID."""
    fn = dict(name='read_ticket', description='查询工单的六位校验码',
              parameters=dict(type='object', properties={'ticket': {'type': 'string'}}, required=['ticket']))
    history = [user('请在同一条回复里并行调用两次 read_ticket，ticket 参数分别为 R-317 和 R-908。'
                    '拿到两个结果后，按 R-317、R-908 顺序只写两个六位校验码，用一个空格分隔。')]
    payload = dict(messages=history, tools=[dict(type='function', function=fn)], parallel_tool_calls=True,
                   max_tokens=128, reasoning_effort='off', stream=True, stream_options={'include_usage': True})
    start = time.perf_counter()
    first, message = capture(api, start, 'calls', payload)
    calls = message.get('tool_calls', [])
    check(first['finish'] == 'tool_calls' and len(calls) == 2 and len({c['id'] for c in calls}) == 2,
          f'expected two distinct calls: {first}')
    check(all(c['function']['name'] == fn['name'] for c in calls) and
          [json.loads(c['function']['arguments']) for c in calls] == [{'ticket': 'R-317'}, {'ticket': 'R-908'}],
          'wrong tool names or arguments')
    results = [dict(role='tool', name=fn['name'], tool_call_id=c['id'], content=value)
               for c, value in zip(calls, ('731294', '619052'))]
    history.extend([message, *reversed(results)])
    counter = dict(model=api.model, messages=history, tools=payload['tools'], max_tokens=128, reasoning_effort='off')
    n = api.call(CHAT + '/input_tokens', counter)['input_tokens']
    counter['messages'] = [*history[:-2], *results]
    check(n == api.call(CHAT + '/input_tokens', counter)['input_tokens'], 'reordering changed token count')
    counter['messages'] = [*history[:-2], results[0], results[0]]
    api.call(CHAT + '/input_tokens', counter, 400)
    second, reply = capture(api, start, 'return', payload)
    check(second['finish'] == 'stop' and reply['content'].strip() == '731294 619052', 'tool results crossed')
    rows = dict(calls=first, reply=second)
    stats, drained, balanced = ledger_check(api, rows)
    check(drained and balanced and stats['completed'] == 2 and second['engine']['input_tokens'] == n
          and all(not r.get('error') for r in rows.values()), 'parallel tool usage mismatch')
    first['ok'] = second['ok'] = True
    print('parallel calls', len(calls), 'ordered answer', reply['content'].strip(), 'cached', stats['cached_tokens'])
    return dict(plan=api.plan, records=rows, totals=stats)


def two_streams(api, guest):
    """Compare serial and truly interleaved decode with the same two principals."""
    numbers = {'a': '683421 953036 471922 680412', 'b': '735018 624706 318527 960241'}
    clients = {'a': api, 'b': guest}
    started = Event()
    origin = time.perf_counter()

    def issue(who, mixed):
        text = '原样抄写下列四组工单号，用一个空格分隔，不要解释，不加标点。\n' + numbers[who]
        body = dict(messages=[user(text)], max_tokens=48, reasoning_effort='off',
                    stream=True, stream_options={'include_usage': True})
        row, message = capture(clients[who], origin, who, body, (lambda _: started.set()) if mixed and who == 'a' else None)
        check(row['finish'] == 'stop' and message['content'].strip() == numbers[who], f'decode quality: {row}')
        row['ok'] = True
        return row

    def wall(rows):
        return max(r['end_ms'] for r in rows.values()) - min(r['start_ms'] for r in rows.values())

    serial = {name: issue(name, False) for name in clients}
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(issue, 'a', True)
        check(started.wait(60), 'missed the first stream')
        second = pool.submit(issue, 'b', True)
        mixed = {'a': first.result(), 'b': second.result()}

    totals = {}
    for who, client in clients.items():
        ref, row = serial[who], mixed[who]
        stats, drained, balanced = ledger_check(client, {'serial': ref, 'mixed': row})
        check(drained and balanced and not ref.get('error') and not row.get('error'), 'unbalanced streams')
        totals[who] = stats
        cp = row['engine'].get('flash_checkpoint', {})
        check(cp.get('kind') == 'decode' and cp['decode_pauses'] >= 2 and not cp['prefill_pauses']
              and cp['saved_bytes'] == cp['restored_bytes'] > 0 and cp['max_wait_ms'] > 0,
              f'expected alternating decode: {cp}')
        for task in (ref, row):
            engine = task['engine']
            check(not engine['cached_tokens'], 'reused history from the other stream')
            check_target_work(engine, api.plan)
        check(row['input_sha256'] == ref['input_sha256'] and row['output_sha256'] == ref['output_sha256']
              and row['engine']['output_tokens'] == ref['engine']['output_tokens'], 'decode differs from serial')
        print(who, 'pauses', cp['decode_pauses'], 'first_ms', row['first_ms'],
              'max_gap_ms', row['max_gap_ms'], 'total_ms', row['total_ms'], flush=True)
    check(mixed['a']['engine']['first_at_ms'] < mixed['b']['engine']['first_at_ms'] < mixed['a']['engine']['end_at_ms'],
          'streams did not overlap')
    return dict(plan=api.plan, serial=serial, mixed=mixed, totals=totals,
                serial_ms=wall(serial), interleaved_ms=wall(mixed))


def cancellation(api, guest, question):
    """Cancel each side while the other principal owns a live request."""
    records = []
    local, other = [], []
    for cancel_owner in (True, False):
        long = dict(messages=[user(question)], max_tokens=16, stream=True, reasoning_effort='off',
                    stream_options={'include_usage': True})
        short = dict(long, messages=[user('只回答数字：19 加 23 等于几？')])
        with ThreadPoolExecutor(2) as pool:
            start = time.perf_counter()
            a = pool.submit(capture, api, start, 'owner', long)
            ticket(api, a, 'running', 150)
            b = pool.submit(capture, guest, start, 'guest', short)
            paused, running = ticket(api, a, 'paused'), ticket(guest, b, 'running')
            target = paused if cancel_owner else running
            client, stranger = (api, guest) if cancel_owner else (guest, api)
            path = 'requests/' + target['id'] + '/cancel'
            stranger.call(path, {}, 404)
            before = time.perf_counter()
            client.call(path, {}, 202)
            owner, visitor = a.result(), b.result()
        expected = '42' if cancel_owner else '953036'
        stopped, completed = (owner, visitor) if cancel_owner else (visitor, owner)
        check(stopped[0].get('error') == 'cancelled' and completed[0]['finish'] == 'stop'
              and completed[1]['content'].strip() == expected, 'cancellation crossed the handoff')
        for connection, rows, call in ((api, local, owner), (guest, other, visitor)):
            row = connection.call('requests')['recent'][0]
            check(row['id'] == call[0]['id'] and not row['cached_tokens']
                  and row['reason'] == ('cancelled' if row['id'] == target['id'] else 'stop'),
                  f'unexpected cancellation ledger: {row}')
            rows.append(row)
        if not cancel_owner:
            check_prefill(local[-1], api.plan, api.plan['flash_checkpoint_bytes'])
        delay = stopped[0]['end_ms'] - (before - start) * 1000
        records.append(dict(cancel=stopped[0]['name'], cancel_ms=delay, owner=local[-1], guest=other[-1]))
        print('cancelled', stopped[0]['name'], 'terminal_ms', round(delay, 1), 'peer', expected, flush=True)

    # Both cancelled paths have now been followed by a clean independent run.
    recovered = chat(guest, 'after_cancel', [user('只回答数字：33 加 18 等于几？')], '51')
    return dict(plan=api.plan, records=records, recovered=recovered,
                totals=dict(local=totals(api, local), guest=totals(guest, [*other, recovered])))


def preemption_prompt(rev=None):
    # Keep the three retrieval anchors from tests/flash_prompts.py, without the long essay.
    doc = source('docs/architecture.md', rev)
    return (f'请阅读方案。原型一的工单号码是 683421。{doc[:6000]}\n\n原型二的工单号码是 953036。\n'
            f'{doc[6000:15100]}\n\n原型三的工单号码是 471922。请按原型一、二、三的顺序写出工单号码。'
            '只输出三组六位数字，用空格分隔，不要解释。')


def preemption(args, env, key):
    question = preemption_prompt(args.source_rev)
    report = dict(ae=identity(args.ae, True), gpu=args.gpu, context=args.context, source_rev=args.source_rev,
                  options=args.options, checkpoint_mib=args.check_preemption,
                  prompt_sha256=hashlib.sha256(question.encode()).hexdigest())
    for name, limit in (('off', 0), ('on', args.check_preemption)):
        options = [*args.options, '--flash-checkpoint-mib', str(limit)]
        with launch(argparse.Namespace(**{**vars(args), 'options': options}), env=env) as api:
            check_plan(api.plan, args, limit, report['off']['plan'] if limit else None)
            result = report[name] = race(api, api.with_token(key), question)
        print(name, 'wall_ms', result['wall_ms'], 'arrival_ms', result['arrival_ms'], flush=True)
        for who in ('long', 'short'):
            row = result[who]
            print(who, 'sample_ms', row['engine']['model_first_ms'], 'client_first_ms', row['first_ms'],
                  'answer', row['answer'], 'passed', row['ok'], flush=True)
        args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    a, b = report['off'], report['on']
    match = all(a[k]['ok'] and b[k]['ok'] and a[k]['output_sha256'] == b[k]['output_sha256']
                and a[k]['usage'] == b[k]['usage'] and a[k]['engine']['prefill_chunks'] == b[k]['engine']['prefill_chunks']
                for k in ('long', 'short'))
    report['short_first_saved_ms'] = a['short']['first_ms'] - b['short']['first_ms']
    report['wall_change_ms'] = b['wall_ms'] - a['wall_ms']
    report['passed'] = (match and a['serial'] and b['guest_first'] and not a['plan']['flash_checkpoint_bytes']
                        and b['plan']['flash_checkpoint_bytes'] > 0 and b['long']['engine']['scheduler_ms'] > 0)
    report['devices'] = report_devices(args.ae, b['plan'], env=env)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('passed', report['passed'], 'short first_ms saved', report['short_first_saved_ms'])
    return 0 if report['passed'] else 2


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ('ae', 'weights', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=16384)
    parser.add_argument('--source-rev', type=revision,
                        help='Read local files by default. Use f690ce3 to replay the historical sources.')
    parser.add_argument('--immediate-return', action='store_true',
                        help='Return Chat tool results before checking the ledger and input count')
    test = parser.add_mutually_exclusive_group()
    parser.add_argument('--repeat-isolated', action='store_true',
                        help='Run --check-long-tools again with two new accounts in the loaded service')
    test.add_argument('--check-long-answers', action='store_true', help='Stream a Chinese report and a cross-file patch')
    test.add_argument('--check-sampling', action='store_true', help='Four seeded RT requests with top-k 20, 64, 0 and 2')
    test.add_argument('--check-long-interleave', type=Path, metavar='REPORT',
                      help='Replay the Chinese answer with a guest interruption against --check-long-answers JSON')
    parser.add_argument('--long-limit', type=int, default=6144, help='Output cap per --check-long-answers request')
    test.add_argument('--check-parallel-tools', action='store_true', help='Reverse results of two generated tool calls')
    test.add_argument('--check-decode', action='store_true', help='Match two interleaved decoders to serial answers')
    test.add_argument('--check-cancel', action='store_true', help='Cancel both roles across a handoff')
    test.add_argument('--check-tools', action='store_true', help='Interleave tools, round trips and two principals')
    test.add_argument('--check-phases', type=Path, metavar='FILE',
                      help='Read and revise a long fixture, extend it and grade an independent code review')
    test.add_argument('--check-long-tools', type=Path, metavar='FILE',
                      help='Switch accounts twice around a tool call using a tests/flash_prompts.py document')
    test.add_argument('--check-tool-retry', action='store_true', help='Cancel and retry a local file size result')
    test.add_argument('--check-switch', choices=('hit', 'miss', 'swap'),
                      help='Resume the owner after a guest request, optionally swapping both ways')
    test.add_argument('--check-preemption', type=int, metavar='MIB',
                      help='Compare a serial 8K prompt with one guest interruption using MIB of Flash checkpoints')
    parser.add_argument('options', nargs=argparse.REMAINDER, help='Put additional ae serve options after --')
    args = parser.parse_args()
    if args.immediate_return and not (args.check_tools or args.check_tool_retry):
        parser.error('--immediate-return requires --check-tools or --check-tool-retry')
    if args.repeat_isolated and not args.check_long_tools:
        parser.error('--repeat-isolated requires --check-long-tools')
    key = secrets.token_hex(24)
    keys = {'guest': key}
    if args.repeat_isolated:
        keys.update(reader2=secrets.token_hex(24), guest2=secrets.token_hex(24))
    env = dict(os.environ, AE_CLIENT_KEYS=json.dumps(keys))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.check_preemption is not None:
        if args.check_preemption <= 0 or '--flash-checkpoint-mib' in args.options:
            parser.error('set the positive budget only with --check-preemption MIB')
        raise SystemExit(preemption(args, env, key))
    long_test = args.check_long_tools or args.check_phases or args.check_long_answers or args.check_long_interleave
    embedded = args.check_sampling or args.check_parallel_tools or args.check_decode
    question = None if long_test or embedded else prompt(args.source_rev)
    with launch(args, env=env) as service:
        guest = service.with_token(key)
        if args.check_sampling:
            report = sampled_answers(service)
        elif args.check_long_answers:
            report = long_answers(service, guest, args.long_limit)
        elif args.check_long_interleave:
            report = interleaved_answer(service, guest, args.check_long_interleave)
        elif args.check_parallel_tools:
            report = parallel_tools(service)
        elif args.check_decode:
            report = two_streams(service, guest)
        elif args.check_cancel:
            report = cancellation(service, guest, question)
        elif args.check_phases:
            report = phases(service, guest, args.check_phases, args.source_rev)
        elif args.check_long_tools:
            report = long_tools(service, guest, args.check_long_tools)
            if args.repeat_isolated:
                # The weights are warm but neither client has any prior KV state.
                second = long_tools(service.with_token(keys['reader2']), service.with_token(keys['guest2']),
                                    args.check_long_tools)
                check(second['document_sha256'] == report['document_sha256'], 'input changed during the run')
                report['resident'] = {k: second[k] for k in ('records', 'totals')}
        elif args.check_tools or args.check_tool_retry:
            report = tool_race(service, guest, question, args.check_tool_retry, args.immediate_return)
        else:
            report = run(service, guest, question, args.check_switch)
    report.update(ae=identity(args.ae, True), options=args.options, gpu=args.gpu, context=args.context,
                  startup_s=service.startup)
    if args.check_long_tools:
        report['document'] = args.check_long_tools.name
    elif question is not None or args.check_phases:
        report['source_rev'] = args.source_rev
    if question is not None:
        report['prompt_sha256'] = hashlib.sha256(question.encode()).hexdigest()
    report['devices'] = report_devices(args.ae, report['plan'], env=env)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['totals']))
    if args.check_sampling and not report['passed']:
        raise SystemExit(2)
