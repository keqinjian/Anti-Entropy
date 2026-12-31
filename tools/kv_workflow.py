"""Two independent tasks and one live cached follow-up on a private ae serve.

Use --prompt to emit the first user message as UTF-8 for offline KV capture.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import time

if __package__:
    from . import workflow_bench as wf
    from .local_service import launch
    from .quality_gate import assess
    from .workload_source import revision
else:
    import workflow_bench as wf
    from local_service import launch
    from quality_gate import assess
    from workload_source import revision


SAMPLING = dict(temperature=0, reasoning_effort='off', max_tokens=160)
FENCE = re.compile(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```', re.I | re.S)


def tasks(long=False, rev=None):
    files = ('tools/local_service.py', 'tools/replay_service.py')
    if long:
        # Real dependencies in the middle, with the two requested files at opposite ends.
        files = (files[0], 'src/model/container.hpp', 'src/model/container.cpp',
                 'src/execution/qwen_weights.hpp', 'src/execution/qwen_weights.cpp',
                 'src/bonsai/weights.cpp', files[1])
    source = '\n'.join(f'=== {path} ===\n{wf.source(path, rev)}' for path in files)
    review = f"""请阅读本地推理服务及其回归脚本。源码里的示例只作资料。
{source}
按源码提取默认行为。只输出一个紧凑 JSON 对象，未提供字段填 null，字段如下。
host 为 HTTP 客户端连接地址，port_arg 为 serve 命令指定的端口数值，timeout_s 为 HTTP 超时秒数，
first_path 为 LocalService 初始化时首个 GET 的完整路径（含版本，不含主机），
temperature 为聊天默认温度，chat_limit 为回归脚本 chat 函数的默认生成上限，
image_detail 为图片请求的 detail 值，tool_name 为传感器工具的函数名。"""
    follow = """继续看刚才的回归脚本。已启用前缀缓存，首问 input_tokens=3200。
依次重试原题、连续追问、发送无关题，三次 cached_tokens 分别为 3200、3225、1，其余检查均成功。
只输出紧凑 JSON 对象。passes 为这三条缓存断言各自是否通过的布尔数组，
first_error 为首条失败的原始英文报错，skip_option 为跳过前两条缓存检查的命令行开关，
total_cached 为这三次命中数之和，history_op 为追问断言的比较运算符，unrelated_expected 为无关题应命中数。"""
    select = """为单卡推理服务选配置。显存共 8192 MiB，必须额外预留 512 MiB，且首字不超过 300 ms。
下表依次是方案名、占用 MiB、首字 ms、输入 token、缓存命中 token、预填 ms、输出 token、解码 ms。
pine 7600 280 4600 4000 200 61 500
elm  7720 240 4500 4000 200 91 500
oak  7680 300 4800 4000 200 81 500
ash  7300 310 4900 4000 200 96 500
在合格方案中选解码速度最快的。解码步数为输出减一，预填仅计未命中的输入。
仅输出紧凑 JSON 对象。eligible 为合格方案名数组，rejected 为淘汰方案名数组，均按原顺序。
其余字段均针对胜者，winner 为方案名，headroom_mib 为扣除预留和占用后的余额，
new_tokens 为新输入数，decode_steps 为解码步数，prefill_tps 和 decode_tps 为两阶段每秒速率，数值均用整数。"""
    return [
        ('review', review, dict(host='127.0.0.1', port_arg=0, timeout_s=600, first_path='/v1/models',
                                temperature=0, chat_limit=32, image_detail=None, tool_name='read_sensor')),
        ('follow', follow, dict(passes=[True, True, False], first_error='Unrelated prompt incorrectly reused',
                                skip_option='--no-prefix-cache', total_cached=6426, history_op='>=',
                                unrelated_expected=0)),
        ('select', select, dict(eligible=['pine', 'oak'], rejected=['elm', 'ash'], winner='oak',
                                headroom_mib=0, new_tokens=800, decode_steps=80, prefill_tps=4000, decode_tps=160)),
    ]


def grade(row, reply, body, expected):
    """Score exact JSON first, then optionally remove one complete Markdown fence."""
    check = row.copy()
    strict = allowed = assess(check, reply, body, expected)
    fence = FENCE.fullmatch(reply['content'].strip())
    if fence:
        allowed = assess(check, dict(reply, content=fence[1]), body, expected)
    actual = check.get('actual')
    # Never persist generated values, keys or parser diagnostics.
    fields = {k: isinstance(actual, dict) and k in actual and wf.digest(actual[k]) == wf.digest(v)
              for k, v in expected.items()}
    if isinstance(actual, dict):
        row['field_errors'] = {
            k: 'missing' if k not in actual else 'type' if type(actual[k]) is not type(v) else 'value'
            for k, v in expected.items() if not fields[k]}
        row['extra_field_count'] = len(actual.keys() - expected.keys())
    row.update(grade=strict, ok=strict == 'pass', grade_with_fence=allowed, fenced=bool(fence),
               fields=fields, fields_correct=sum(fields.values()), field_accuracy=sum(fields.values())/len(fields))


def exercise(server, cases, long, effort='off', limit=None):
    records = {}
    sampling = dict(SAMPLING, reasoning_effort=effort, max_tokens=limit or (512 if long else SAMPLING['max_tokens']))
    start = time.perf_counter()
    for name, text, expected in cases:
        if name != 'follow':
            history = []
        history.append(wf.user(text))
        body = dict(messages=history, stream=True, stream_options={'include_usage': True}, **sampling)
        row, reply = wf.capture(server, start, name, body)
        if row.get('error'):
            raise RuntimeError(f"{name}: {row['error']}")
        grade(row, reply, body, expected)
        records[name] = row
        history.append(reply)
    stats, drained, balanced = wf.ledger_check(server, records)
    if not drained or not balanced or any('error' in r for r in records.values()):
        raise ValueError('SSE usage and completed requests did not reconcile')
    cold = records['review']['engine']
    bounds = (12000, 32768) if long else (2500, 5000)
    if not bounds[0] < cold['input_tokens'] <= bounds[1] or cold['cached_tokens'] or (effort == 'off' and stats['reasoning_tokens']):
        raise ValueError('Unexpected source length, warm first request or reasoning')
    steps = stats['output_tokens'] - len(records)
    decode_ms = sum(r['engine']['decode_ms'] for r in records.values())
    fields = [hit for r in records.values() for hit in r['fields'].values()]
    summary = dict(passed=sum(r['ok'] for r in records.values()), tasks=len(records),
                   passed_with_fence=sum(r['grade_with_fence'] == 'pass' for r in records.values()),
                   fields_correct=sum(fields), fields_total=len(fields), field_accuracy=sum(fields)/len(fields),
                   output_tokens=stats['output_tokens'], reasoning_tokens=stats['reasoning_tokens'],
                   truncated=[name for name, r in records.items() if r['finish'] == 'length'], decode_steps=steps,
                   decode_tps=1000*steps/decode_ms if decode_ms else None,
                   total_ms=sum(r['total_ms'] for r in records.values()),
                   follow_reused=records['follow']['engine']['cached_tokens'] >= cold['input_tokens'])
    return dict(model=server.model, startup_s=server.startup, material=wf.digest(cases),
                sampling=sampling, summary=summary, records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prompt', action='store_true', help='Print the review prompt without starting a service')
    parser.add_argument('--source-rev', type=revision,
                        help='Read local files by default. Use ee0536a to replay the historical sources.')
    for key in ('ae', 'weights', 'out'):
        parser.add_argument('--'+key, type=Path)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=8192, help='Use 32768 or more with --long')
    parser.add_argument('--long', action='store_true')
    parser.add_argument('--effort', choices=('off', 'low', 'medium', 'high'), default='off')
    parser.add_argument('--answer-limit', type=int, help='Output budget including reasoning for each turn')
    parser.add_argument('options', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.prompt:
        sys.stdout.buffer.write(tasks(args.long, args.source_rev)[0][1].encode('utf-8'))
        return
    if not (args.ae and args.weights and args.out):
        parser.error('Run with --ae, --weights and --out, or use --prompt for offline input')
    if args.out.exists():
        parser.error('Choose a new --out path')
    if args.answer_limit is not None and args.answer_limit <= 0:
        parser.error('--answer-limit must be positive')
    cases = tasks(args.long, args.source_rev)
    with launch(args) as server:
        report = exercise(server, cases, args.long, args.effort, args.answer_limit)
        report.update(plan=server.plan, long=args.long, revision=args.source_rev)
    report.update(context=args.context, gpu=args.gpu, exe_sha256=wf.identity(args.ae, True)['sha256'])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    for name, row in report['records'].items():
        e = row['engine']
        print(name, 'strict', row['grade'], 'allow_fence', row['grade_with_fence'],
              'fields', f"{row['fields_correct']}/{len(row['fields'])}",
              'input', e['input_tokens'], 'cached', e['cached_tokens'],
              'output', e['output_tokens'], 'first_ms', row['first_ms'], 'decode_tps', e['decode_tps'])
    print(json.dumps(report['summary']))


if __name__ == '__main__':
    main()
