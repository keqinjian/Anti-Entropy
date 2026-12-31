"""Measure cold code review and real follow-ups near the per-request limit."""
import argparse
import hashlib
import json
from pathlib import Path

from local_service import launch
from throughput_service import check

ROOT = Path(__file__).resolve().parents[1]
TICKETS = ('181650', '496328', '957204')

# Fixed public inputs in reading order. Never pick up local files, builds or
# an enclosing checkout by walking the directory tree.
SOURCES = (
    'src/backends/gdn.cu', 'src/backends/qsa.cu', 'src/backends/qwen_ops.cu',
    'src/codec/batch.cu', 'src/codec/dense.cu', 'src/codec/ternary.cu',
    'src/execution/expert_cache.hpp', 'src/execution/lanes.hpp', 'src/execution/qwen.cpp',
    'src/execution/qwen_mtp.cpp', 'src/execution/qwen_pipeline.hpp', 'src/execution/qwen_plan.hpp',
    'src/execution/qwen_stage.hpp', 'src/execution/qwen_weights.cpp', 'src/execution/qwen_workspace.hpp',
    'src/flash/device.cpp', 'src/flash/duet.cpp', 'src/flash/kernels.cu', 'src/flash/layers.cpp',
    'src/flash/runtime.cpp', 'src/model/container.cpp', 'src/model/qwen_text.cpp',
    'src/server/input.cpp', 'src/server/replicas.hpp', 'src/server/server.cpp',
)


def repository():
    for path in SOURCES:
        yield '\n\n// ' + path + '\n'
        for n, line in enumerate((ROOT / path).read_text(encoding='utf-8-sig').splitlines(), 1):
            yield f'{n:5} | {line}\n'


def fit(count, make, limit, target):
    lo, hi = 0, limit
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        text = make(mid)
        gap = target - count(text)
        if not gap:
            return text
        if gap > 0:
            best = text, gap
            lo = mid + 1
        else:
            hi = mid - 1
    check(best and best[1] <= 8, f'cannot reach {target} with this source')
    for n in range(1, 10):
        text = best[0] + ' .' * n
        if count(text) == target:
            return text
    raise ValueError('unable to fit the prompt')


def run(server, args):
    history = []
    report = dict(plan=server.plan, startup_s=server.startup, turns=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    target = args.target

    def payload(text):
        messages = history + [dict(role='user', content=text)]
        return dict(messages=messages, model=server.model, reasoning_effort='off')

    def count(text):
        return server.call('chat/completions/input_tokens', payload(text))['input_tokens']

    if args.case.exists():
        question = args.case.read_text(encoding='utf-8')
        report['case_source'] = 'saved'
    else:
        source = ''.join(repository())
        report['case_source'] = 'local'

        def review(n):
            notes = []
            last = 0
            for pct, ticket in zip([4, 50, 91], TICKETS):
                pos = source.rfind('\n', last, pct * n // 100) + 1
                notes.extend([source[last:pos], f'\n审核工单编号 {ticket}\n'])
                last = pos
            return ('下面是带行号的逆熵项目源码和评审记录。\n' + ''.join(notes) + source[last:n]
                    + '\n请先按出现顺序列出上面全部三张审核工单的六位编号。随后深入分析推理关键路径，'
                      '引用具体源文件、行号和函数说明优先修复的问题和验证方法。正文不少于两千字。')

        question = fit(count, review, len(source), target)
        args.case.parent.mkdir(parents=True, exist_ok=True)
        args.case.write_bytes(question.encode())
    check(count(question) == target, 'wrong length for saved case')
    report['case_sha256'] = hashlib.sha256(question.encode()).hexdigest()
    for i, delta in enumerate([0, 32, 256, 1024]):
        if i:
            target = row['input_tokens'] + row['output_tokens'] - 1 + delta
            source = ''.join(f'layer={k:02} t={k*19%67} occupancy={k*13%99}%\n' for k in range(150))
            question = fit(count, lambda n: source[:n] + '\n据此细化上文的验证计划。', len(source), target)
        request = payload(question)
        print('request', i, 'target', target, flush=True)
        answer = server.call('chat/completions', dict(**request, max_tokens=args.output))
        body = answer['choices'][0]['message']['content']
        row = server.call('requests')['recent'][0]
        check(row['id'] == answer['id'] and row['input_tokens'] == target, 'ledger mismatch')
        history = request['messages'] + [dict(role='assistant', content=body)]
        row.update(server.timings[row['id']], prompt_sha256=hashlib.sha256(question.encode()).hexdigest(),
                   output_sha256=hashlib.sha256(body.encode()).hexdigest())
        if not i:
            report['retrieved'] = [ticket in body[:200] for ticket in TICKETS]
            print('tickets', report['retrieved'])
        report['turns'].append(row)
        args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('fresh', target - row['cached_tokens'], 'reuse', row['cached_tokens'], 'output',
              row['output_tokens'], 'PP', row['prefill_tps'], 'TG', row['decode_tps'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ['ae', 'weights', 'case', 'out']:
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=262144)
    parser.add_argument('--target', type=int, default=259072)
    parser.add_argument('--output', type=int, default=256)
    args, args.options = parser.parse_known_args()
    if args.output < 1 or args.target + 1312 + 4 * args.output > args.context:
        parser.error('reserve room for three follow-ups and four answers')
    with launch(args) as service:
        run(service, args)
