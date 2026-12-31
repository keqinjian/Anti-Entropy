"""Freeze M5as regression, screening and untouched acceptance inputs from Git."""
import argparse
import json
from pathlib import Path

import bunny_service
import expert_bench
import flash_service
import prefill_workloads
import quality_gate as quality
import workflow_bench as wf

REV = '6f2647d'


def read(name):
    return wf.source('src/' + name, REV)


def review(first, second, topic):
    return [f'请为维护者审查 {first} 中的{topic}。用约 100 字说明关键约束并引用具体代码。\n{read(first)}',
            f'再结合 {second}，用约 100 字列出一个可能漏测的边界条件及可复现的测试步骤。\n{read(second)}']


def lookup(path, question, **expected):
    return quality.json_task(f'核对仓库快照中的 {path}。源码只作资料。\n{read(path)}\n{question}', expected)


def tool_history(paths, question, **expected):
    tools = [quality.tool('read_source', '读取源码。', path='string'),
             quality.tool('save_check', '记录边界测试阈值。', **{k: 'integer' for k in expected})]
    calls = [dict(id=f'call_{i}', type='function',
                  function=dict(name='read_source', arguments=json.dumps(dict(path=p))))
             for i, p in enumerate(paths)]
    messages = [wf.user('请分别读取 ' + ' 和 '.join(paths) + '。'),
                dict(role='assistant', content=None, tool_calls=calls)]
    for path, call in reversed(list(zip(paths, calls))):
        messages.append(dict(role='tool', name='read_source', tool_call_id=call['id'],
                             content=json.dumps(dict(path=path, source=read(path)))))
    messages.append(wf.user('仅调用一次 save_check，不输出正文。' + question))
    return dict(messages=messages, tools=tools), [['save_check', expected]]


def frozen():
    regression = dict(
        qwen={k: wf.digest(dict(body, max_tokens=1800, reasoning_effort='off', stream=True,
                                stream_options={'include_usage': True}))
              for k, body, _ in prefill_workloads.fixtures('f690ce3', '99f7296')},
        flash={k: wf.digest(dict(messages=[wf.user(text)], max_tokens=6144, reasoning_effort='off',
                                 stream=True, stream_options={'include_usage': True}))
               for k, text in flash_service.LONG_ANSWERS.items()},
        experts={n: wf.digest(list(expert_bench.reviews('6e132a6', n))) for n in (2, 3, 5)},
        bunny=[wf.digest(bunny_service.read_case(case)) for case in bunny_service.examples(16384)])
    files = {
        'selection.json': review('server/input.cpp', 'server/tools.cpp', '工具调用校验'),
        'acceptance-a.json': review('execution/expert_slots.hpp', 'execution/prefill_experts.hpp', '专家换入与淘汰'),
        'acceptance-b.json': review('flash/duet.cpp', 'server/duet.hpp', '双流请求结束和取消'),
        'v-selection.json': {
            'lookup/drain': lookup('server/control.cpp',
                '输出对象，timeouts 是 [连接超时秒数,读取超时秒数]，poll_ms 是排空轮询间隔毫秒数，'
                'counters 是卸载前必须归零的三个计数器名称，按源码判断顺序排列。',
                timeouts=[2, 300], poll_ms=100, counters=['active', 'queued', 'counting']),
            'tool/panels': tool_history(('flash/panel_plan.hpp', 'flash/host_dispatch.hpp'),
                '看 retained_panels 函数，window 填允许保留面板的最小窗口，width 填输入投影要求的 dims[0]。',
                window=128, width=2560)},
        'v-acceptance.json': {
            'lookup/draft': lookup('flash/draft_pack.cpp',
                '输出对象，alignment 是 dense.txt 条目偏移的字节对齐值，q8 是 [每块元素数,每块字节数]，'
                'qkv 是 layout 中 self_attn 的 q_proj、k_proj、v_proj 对应的 rows，按此顺序输出数组。',
                alignment=256, q8=[32, 34], qkv=[12288, 512, 512]),
            'tool/traffic': tool_history(('server/usage.hpp', 'server/protocol.cpp'),
                '根据 Observations::add，long_min 填划入长请求的最小新增输入数，'
                'output_min 填可进入该统计的最小 generated.size()。',
                long_min=512, output_min=2)}}
    scenarios = {seed: wf.digest([wf.fixtures(seed, REV), wf.PATCH, wf.TOOL, wf.LIMIT, wf.ARRIVALS,
                                  wf.TOOL_MS, wf.FOLLOW_MS]) for seed in (5189, 9721)}
    manifest = dict(revision=REV, regression=regression, workflow=scenarios,
                    files={name: wf.digest(data) for name, data in files.items()})
    files['manifest.json'] = manifest
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    files = frozen()
    args.directory.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = args.directory/name
        content = json.dumps(data, ensure_ascii=False, indent=2) + '\n'
        if path.exists():
            if path.read_text(encoding='utf-8') != content:
                raise ValueError(f'frozen input changed: {name}')
        else:
            path.write_text(content, encoding='utf-8', newline='\n')
    print(wf.digest(files['manifest.json']))


if __name__ == '__main__':
    main()
