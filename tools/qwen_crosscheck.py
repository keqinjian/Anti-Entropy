"""Fixed Qwen4 HTTP holdout. Replay synthetic histories, never execute model output."""
import argparse
from pathlib import Path
import random
import time

if __package__:
    from .gguf_files import gguf_files
    from . import quality_gate as quality, qwen_holdout as holdout, workflow_bench as workflow
    from .compare_engines import identity
    from .local_service import launch
else:
    from gguf_files import gguf_files
    import quality_gate as quality, qwen_holdout as holdout, workflow_bench as workflow
    from compare_engines import identity
    from local_service import launch


LIMIT = 2048
FOLLOWUPS = ('meter/correction', 'meter/append')


def fixtures():
    tasks = {}

    def question(name, prompt, answer, history=()):
        tasks[name] = dict(messages=[*history, workflow.user(prompt)]), answer

    question('code/map', """JavaScript. Return [xs, ys] after this code as JSON only.
const xs = [4, 9, 1, 7];
const ys = xs.map((v, i, a) => {
    if (i < 3) a[i+1] -= v;
    return 2*v + i;
});""", [[4, 5, -4, 11], [8, 11, -6, 25]])

    question('code/iterator', """Python 3 の出力を JSON 配列だけで答えてください。
a = [5, 1, 4, 2, 3]
it = iter(a)
p = next(it)
a.insert(0, 9)
q = next(it)
a.pop(1)
a[2:4] = [8]
print([p, q, list(it), a])""", [5, 5, [8, 3], [9, 1, 8, 3]])

    question('logic/packs', """4、7、9 枚装的邮票共买 8 包，恰好 55 枚。每种至少一包。
列出全部 [4枚装包数,7枚装包数,9枚装包数]，按第一项递增。只返回 JSON 二维整数数组。""",
             [[1, 6, 1], [3, 1, 4]])

    question('logic/clock', """A train leaves at 23:47 local time (UTC+2). It runs for 184 minutes,
stops for 26, then runs for 93 more. At the destination (UTC-3), what is the arrival
date relative to the departure date and the local 24-hour time?
Return only the JSON array [day_difference, hour, minute] with three integers.""", [0, 23, 50])

    quote = quality.tool('quote', 'Get a fare for a route and a passenger count.',
                         route='string', passengers='integer')
    reserve = quality.tool('reserve', 'Hold seats for a route. Set notify to send a confirmation.',
                           route='string', seats='integer', notify='boolean')
    for name, text, expected in [
        ('hold', 'Haz una sola llamada para reservar tres plazas en la ruta 0042 sin enviar confirmación. '
                 'No consultes el precio ni escribas texto.',
         [['reserve', dict(route='0042', seats=3, notify=False)]]),
        ('fares', 'Only call tools. Get two independent fare quotes in parallel for route 0081 for '
                  'two adults and one child together, and route 0180 for one adult. Do not book.',
         [['quote', dict(route='0081', passengers=3)], ['quote', dict(route='0180', passengers=1)]])]:
        tasks['tool/'+name] = dict(messages=[workflow.user(text)], tools=[quote, reserve]), expected

    rng = random.Random(582361)
    fares = {f'{i:04}': rng.randrange(20, 900) for i in range(146)}
    call = dict(id='rates', type='function', function=dict(name='list_fares', arguments='{}'))
    history = [workflow.user('查各线路每人单程票价。'), dict(role='assistant', content=None, tool_calls=[call]),
               dict(role='tool', tool_call_id='rates', content=holdout.dumps(fares))]
    question('tool/result', '按线路 0137、0018、0094 的顺序，分别计算 2、3、4 人单程总价。只返回 JSON 整数数组。',
             [fares[k]*n for k, n in [('0137', 2), ('0018', 3), ('0094', 4)]], history)

    rows = [(f'P{i:03}', rng.choice('ABC'), rng.randrange(10, 100)) for i in range(172)]
    question('code/sql', 'Table readings(id, site, value) in CSV:\n' + '\n'.join(
        f'{key},{site},{value}' for key, site, value in rows) + """
SELECT id, value FROM readings WHERE site = 'B' ORDER BY value DESC, id ASC LIMIT 3;
Return only the result as a JSON array of rows [id, value].""",
             [[key, -neg] for neg, key in sorted((-v, k) for k, s, v in rows if s == 'B')[:3]])

    links = random.Random(582362)
    destinations = [links.randrange(455) for _ in range(455)]
    routes = '\n'.join(f'S{i:03} -> S{j:03}' for i, j in enumerate(destinations))
    question('routing/hops', routes + """
Partez de S412, puis suivez exactement trois flèches. Donnez les trois stations visitées,
dans l'ordre, sans la station de départ. Répondez seulement par un tableau JSON de chaînes.""",
             ['S253', 'S371', 'S019'])

    # Each turn reuses the previous prompt and a fixed assistant reply. A wrong
    # answer or different reasoning length cannot change any subsequent input.
    meters = [(rng.randrange(100, 999), rng.randrange(1, 70)) for _ in range(743)]

    def table(begin, end):
        return '\n'.join(f'M{i:03} raw={meters[i][0]} offset={meters[i][1]}' for i in range(begin, end))

    def value(i):
        raw, offset = meters[i]
        return raw - offset

    history = []
    for name, text, expected in [
        ('read', '每台仪表的校准值等于 raw 减 offset。\n' + table(0, 640) +
         '\n按 M007、M243、M619 的顺序给出校准值。只返回 JSON 整数数组。', [value(i) for i in (7, 243, 619)]),
        ('correction', 'M243 的 offset 应为 23，其他读数不变。按 M619、M243、M042 的顺序重算。只返回 JSON 整数数组。',
         [value(619), meters[243][0]-23, value(42)]),
        ('append', '追加仪表如下。\n' + table(640, 743) +
         '\n沿用上轮修正，按 M702、M243、M143、M650 的顺序返回校准值。只返回 JSON 整数数组。',
         [value(702), meters[243][0]-23, value(143), value(650)])]:
        question('meter/'+name, text, expected, history)
        history.extend([workflow.user(text), dict(role='assistant', content=holdout.dumps(expected))])
    return tasks


def run(args):
    tasks = fixtures()
    if args.structured:
        for prompt, expected in tasks.values():
            if "tools" not in prompt:
                prompt["response_format"] = {"type": "json_array" if isinstance(expected, list) else "json_object"}
    args.context = 16384
    args.options = ['--seed', '1', '--window', '4096', '--cores', '4', '--sgemm', '--mtp', '2',
                    '--lookup', '7', '--projection-cache-mib', 'auto', '--ram-mib', '24576', '--vram-mib', '45056']
    scenario = workflow.digest([list(tasks.items()), 'xhigh', LIMIT, args.context, args.options, args.gpu])
    args.options += ['--matmul', args.matmul]
    parts = gguf_files(args.weights)
    weights = list(map(identity, parts))
    if args.baseline:
        base = holdout.read_json(args.baseline)
        if scenario != base['scenario_sha256'] or weights != base['weights']:
            raise ValueError('Different workload, options or weight samples')

    records = {}
    with launch(args) as server:
        plan = server.plan
        expected_mode = plan.get('boost_matmul') if args.matmul == 'boost' else args.matmul
        if (plan.get('matmul', 'strict'), plan['mtp_max'], plan['lookup_max'], plan['prefix_cache']) != (
                expected_mode, 2, 7, True):
            raise ValueError('Requested mode, MTP, lookup or prefix cache was not applied')
        start = time.perf_counter()
        for name, (prompt, expected) in tasks.items():
            body = dict(prompt, max_tokens=LIMIT, reasoning_effort='xhigh',
                        stream=True, stream_options={'include_usage': True})
            row, message = workflow.capture(server, start, name, body)
            row['verdict'] = quality.assess(row, message, prompt, expected)
            row.pop('actual', None)
            row['ok'] = row['verdict'] == 'pass'
            records[name] = row
            print(name, row['verdict'], row['total_ms'], flush=True)
        elapsed = time.perf_counter() - start
        stats, drained, balanced = workflow.ledger_check(server, records)

    summary = quality.summarize(records, stats, drained, balanced, elapsed)
    summary['cache_misses'] = [k for k in FOLLOWUPS if not records[k].get('engine', {}).get('cached_tokens')]
    report = dict(scenario_sha256=scenario, ae=identity(args.ae, True), weights=weights, matmul=args.matmul,
                  options=args.options, gpu=args.gpu, context=args.context, plan=plan, effort='xhigh',
                  structured=args.structured,
                  max_tokens=LIMIT, startup_s=server.startup, summary=summary, requests=records)
    if args.baseline:
        comparison = report['comparison'] = quality.compare(report, base)
        rows = [dict(family=k.split('/')[0], delta=row['ok']-base['requests'][k]['ok'])
                for k, row in records.items()]
        comparison['exploratory_interval'] = holdout.paired_interval(rows, 'family', 'delta')
        print(holdout.dumps(comparison))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as out:
        out.write(holdout.dumps(report))
    print(scenario, summary['passed'], '/', len(records), summary['issues'], summary['cache_misses'])
    if (not drained or not balanced or summary['cache_misses'] or any('error' in r for r in records.values())
            or report.get('comparison', {}).get('input_changed')):
        raise SystemExit(2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ae', required=True, type=Path)
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--matmul', required=True)
    parser.add_argument('--structured', action='store_true', help='Request native JSON for all non-tool answers. Score separately.')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    run(parser.parse_args())
