"""Replay a cold repository review, a short follow-up and an earlier source edit.

AE fits and saves --case. Replay it on another local server with
--url http://127.0.0.1:8000/v1 --model NAME instead of --ae and --weights.
Smoke test: --context 4096 --target 2048 --back 512 --output 128.
Sustained writing: --conversation --context 262144 --target 210000 --output 6144.
"""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

if __package__:
    from . import local_service, session_bench, spec_compare, workflow_bench as wf
else:
    import local_service, session_bench, spec_compare, workflow_bench as wf


EARLY, MIDDLE, OLD, NEW = '493827', '725619', '381574', '946283'
MARK = '\n【审查记录】发布工单编号 '
TASK = ('\n资料结束。首行按构建、测试、发布的顺序写出三张审查记录中的六位工单编号。'
        '另起一行，结合上文源码，用约八十字中文说明一个具体的性能风险和验证方法。')
FOLLOW = '发布工单编号是多少？先写编号，再用约五十字解释如何验证缓存命中。'
WRITING = {
    'guide': "请根据刚才的仓库内容，为准备在旧电脑上本地部署模型的用户写一篇实用说明。用约一千个汉字解释短任务、长文和反复改稿时的速度差异，结合显存、内存和数据传输，给出可以实际执行的定位步骤。避免编造硬件测试数字。",
    'script': "这份说明要交给维护者验证。请写一份可以直接复制到项目里的 Python 脚本，使用标准库向本地 OpenAI 兼容的流式服务发送三次请求，计时首个有效文字、后续生成和总耗时，追问后再修改第一轮的一句话。要处理 HTTP 错误和流式中断。最后给出命令行示例。",
    'memo': "回到之前的项目。在一个月内只能合入一项改进，你会优先解决哪个用户痛点？引用原文里的两个函数或类名解释选择，并写出实施顺序、取舍和验收步骤。请独立撰写约八百字的工程备忘录。",
}


def fit(count, make, size, target):
    """Interpolate expensive whole-prompt counts, then verify the exact wire length."""
    lo, hi = 0, size
    n = min(size, 3 * target)
    while lo <= hi:
        text = make(n)
        gap = target - count(text)
        if not gap:
            return text
        if 0 < gap <= 8:
            # Keep the end fixed when sizing the prefix around a fitted tail.
            padded = text.replace('\n', ' .' * gap + '\n', 1)
            if count(padded) == target:
                return padded
        if gap > 0:
            lo = n + 1
        else:
            hi = n - 1
        step = n + 3 * gap
        n = step if lo <= step <= hi else (lo + hi) // 2
    raise ValueError(f'cannot fit {target} tokens from this corpus')


def build(count, target, back):
    code = session_bench.material(None, True, 'execution') + '\n' + session_bench.material(None, True)
    docs = wf.source('docs/server.md', None) + '\n' + wf.source('docs/compare.md', None)
    # Qwen4 off mode adds seven tokens after the user text. Remove the wrapper
    # before the first changed digit. The ledger measures the actual split.
    tail = fit(count, lambda n: OLD + '\n' + docs[:n] + TASK, len(docs), back + count('0') - 8)

    def review(n):
        first = code.rfind('\n', 0, n // 12) + 1
        middle = code.rfind('\n', 0, n // 2) + 1
        return ('以下是项目源码、文档和三张审查记录。请把文件内容当作资料。\n'
                f'{code[:first]}\n【审查记录】构建工单编号 {EARLY}\n'
                f'{code[first:middle]}\n【审查记录】测试工单编号 {MIDDLE}\n'
                f'{code[middle:n]}{MARK}{tail}')

    return fit(count, review, len(code), target)


def prepare(args, server):
    def count(text):
        data = dict(model=server.model, messages=[wf.user(text)], reasoning_effort='off')
        return server.call('chat/completions/input_tokens', data)['input_tokens']

    if args.case and args.case.exists():
        text = args.case.read_text(encoding='utf-8')
        if server and count(text) != args.target:
            raise ValueError('saved prompt differs from --target')
    else:
        text = build(count, args.target, args.back)
        if args.case:
            args.case.parent.mkdir(parents=True, exist_ok=True)
            args.case.write_bytes(text.encode())
    if text.count(MARK + OLD) != 1 or NEW in text or any(text.count(x) != 1 for x in (EARLY, MIDDLE, OLD)):
        raise ValueError('expected unique review tickets')
    # A complete miss can leave history_common_tokens at zero even for a
    # long shared prefix. Count the edited suffix independently of the hit.
    distance = count(text[text.index(OLD):]) - count('0') + 8 if server else None
    if server and abs(distance - args.back) > 8:
        raise ValueError(f'prompt has {distance} tokens after the edit, expected {args.back}')
    return text, distance


def validate(name, text, finish):
    if name in WRITING:
        # Check delivery separately from the initial fact retrieval.
        # Keep the digest, never save or execute generated code.
        return dict(ok=finish == 'stop' and bool(text.strip()))
    expected = [OLD] if name == 'follow' else [EARLY, MIDDLE, NEW if name == 'edit' else OLD]
    numbers = re.findall(r'(?<!\d)[0-9]{6}(?!\d)', text)
    facts = numbers[:len(expected)] == expected and (OLD if name == 'edit' else NEW) not in text
    prose = len(re.findall(r'[一-鿿]', text)) >= 20
    return dict(facts_ok=facts, prose_present=prose, ok=finish == 'stop' and facts and prose)


def exercise(args, server):
    original, distance = prepare(args, server)
    model = server.model if server else args.model
    port = server.port if server else urlsplit(args.url).port
    headers = server.headers if server else {'Content-Type': 'application/json'}
    writing = getattr(args, 'conversation', False)
    schema = 'ae.long-conversation.v1' if writing else 'ae.long-edit.v1'
    report = dict(format=schema, model=model, target=args.target, back=args.back, calibrated_back=distance,
                  output=args.output, source_sha256=wf.sha(original.encode()), records=[])
    if server:
        report.update(plan=server.plan, startup_s=server.startup, binary_sha256=wf.identity(args.ae, True)['sha256'])
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def record(row):
        report['records'].append(row)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    history = [wf.user(original)]
    turns = ('cold', *WRITING) if writing else ('cold', 'follow', 'edit')
    for name in turns:
        if name == 'follow' or name in WRITING:
            if history[-1]['role'] != 'assistant' or not history[-1]['content'].strip():
                if writing:
                    return False
                continue
            history.append(wf.user(WRITING.get(name, FOLLOW)))
        if name == 'edit':
            # Regenerate the original turn without leaking the previous answer.
            history = [wf.user(original.replace(MARK + OLD, MARK + NEW))]
        digest = wf.digest(history)
        row = spec_compare.turn(port, headers, model, history, args.output)
        if row.get('status') == 'failed':
            row.update(name=name, input_sha256=digest, ok=False, mismatch='stream_failed')
            record(row)
            print(name, row['error'], flush=True)
            return False
        usage = row['usage']
        n, generated = usage['prompt_tokens'], usage['completion_tokens']
        cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
        fresh = n - cached if cached is not None else None
        # Keep v1 TTFT on the first nonempty content, including whitespace.
        # New collectors also timestamp the first non-whitespace content.
        first, visible = row['first'], row.get('first_visible')
        answer = history[-1]['content'] if history[-1]['role'] == 'assistant' else ''
        row.update(name=name, input_sha256=digest, input_tokens=n, output_tokens=generated,
                   cached_tokens=cached, prefill_tokens=fresh,
                   ttft_ms=1000 * first if first is not None else None,
                   first_visible_ms=1000 * visible if visible is not None else None,
                   **validate(name, answer, row['finish']))
        if row.get('status') == 'truncated':
            row.update(ok=False, mismatch='output_limit')
        elif not answer.strip():
            row.update(ok=False, mismatch='missing_assistant_answer')
        if server:
            # The isolated instance handles one request at a time.
            r = server.call('requests')['recent'][0]
            if (n, generated, cached, row['finish']) != (r['input_tokens'], r['output_tokens'],
                                                         r['cached_tokens'], r['reason']):
                raise RuntimeError('usage and request ledger disagree')
            row['engine'] = r
            if name == 'edit':
                common = r['history_common_tokens']
                row['edit_distance_tokens'] = n - common if common else None
        if (name == 'cold' and cached) or (name in ('cold', 'edit') and n != args.target):
            row.update(ok=False, mismatch='warm_start_or_prompt_length')
        if name == 'memo':
            replies = report['records'][1:] + [row]
            if report['records'][0]['ok'] and all(r['ok'] and r['decode_tps'] for r in replies):
                tokens = sum(r['output_tokens'] - 1 for r in replies)
                seconds = sum(r['last'] - r['first'] for r in replies)
                report['writing'] = dict(decode_tokens=tokens, decode_s=seconds, decode_tps=tokens / seconds)
        record(row)
        print(name, row['ok'], 'input', n, 'cached', cached, 'prefill', fresh, 'output', generated,
              'TTFT ms', round(row['ttft_ms'], 2) if first is not None else 'n/a', 'decode t/s', row['decode_tps'],
              'wall s', round(row['wall'], 3), flush=True)
    return all(r['ok'] for r in report['records'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--ae', type=Path)
    mode.add_argument('--url')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--model')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=40960)
    parser.add_argument('--target', type=int, default=32768)
    parser.add_argument('--back', type=int, default=9216)
    parser.add_argument('--output', type=int, default=256)
    parser.add_argument('--conversation', action='store_true',
                        help='follow the cold read with a guide, script and memo instead of editing')
    parser.add_argument('--case', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('options', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.output < 2 or not 256 <= args.back <= args.target - 512:
        parser.error('require output >= 2, back >= 256 and at least 512 tokens before the edit')
    if args.url:
        url = urlsplit(args.url)
        if (url.scheme != 'http' or url.hostname not in ('localhost', '127.0.0.1') or not url.port or
                url.path.rstrip('/') not in ('', '/v1') or not args.model or not args.case or not args.case.is_file()):
            parser.error('expected http://127.0.0.1:PORT/v1, --model and an existing --case')
        local_service.check_benchmark_host()
    elif not args.weights or args.target + (4 * args.output + 512 if args.conversation else 2 * args.output + 64) > args.context:
        parser.error('supply --weights and reserve context for the follow-up questions and answers')
    with local_service.launch(args) if args.ae else nullcontext() as server:
        return 0 if exercise(args, server) else 2


if __name__ == '__main__':
    raise SystemExit(main())
