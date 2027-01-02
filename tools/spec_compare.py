"""Replay M5bq tasks against a running loopback OpenAI server (optional AE_API_KEY).

python tools/spec_compare.py --port 18772 --suite records --out out/records.json
Times (seconds from request start) distinguish the first model event from the
first visible non-whitespace content. Legacy first/last still track nonempty
content. Decode is a usage-based estimate (completion tokens minus one) over
the first-to-last content arrival span, not a per-token trace. Multiple tokens
or events may arrive together. One observed content arrival, reasoning-bearing
or tool-bearing responses have no comparable rate. Failed or length-limited
turns retain their observed evidence but never contribute comparative speed
or a follow-up history.
"""
import argparse
import ast
import hashlib
import http.client
import json
import os
import re
from contextlib import closing
from pathlib import Path
from time import perf_counter

if __package__:
    from .local_service import check_benchmark_host
else:
    from local_service import check_benchmark_host


FIXTURE = json.loads(Path(__file__).with_name("fixtures").joinpath("preview-v1.json").read_bytes())
MORE = {
    "rollback": "一位同事只学过二叉树，正在用 C++ 实现支持撤销操作的并查集。用中文解释为什么不能直接沿用普通并查集的复杂度分析，给出一组具体操作，逐步画出状态变化，说明按大小合并、快照、回滚和离线动态连通性的关系。用约六百字，最后给出两条可执行的测试建议。",
    "merge": "Write a Python function merge_events(streams) that merges k finite, sorted iterators of (timestamp, payload). Yield each unique timestamp with the list of its payloads, preserving the original stream order and the iterator order within a stream. Handle empty streams and noncomparable payloads. Give complexity bounds and four runnable tests. Output a single Python code block.",
    "builds": "生成恰好24个测试任务，输出一个紧凑的 JSON 数组，不能带解释或 Markdown。第 i 个对象从 1 开始依次为三个字段 id, lane, run。id 是整数 i，lane 是 (i-1) 除以 4 的余数，run 是形如 build-01 到 build-24 的字符串。每个对象都不得省略。",
    "select": FIXTURE["question"],
}
RECORDS = {
    "dates": "按顺序列出二月的 28 个日期，用 2027-02-01,Monday 这样的 CSV 格式，每行一天，英文星期全名，不要表头或解释。",
    "squares": "Write 36 explicit Python assertions checking that square(i) == i*i, for i=1 through 36. Spell out the operands and numeric result on each line. Do not use a loop. Only output code.",
    "storage": "Write a short comparison of columnar and row-oriented data for a developer deciding how to store call traces. Include an unexpected counterexample, and keep it under 250 words.",
    "nodes": "以紧凑 JSON 数组输出 32 个对象。每个对象有三个字段，host 从 node-01 递增到 node-32，region 在 east 和 west 之间交替，port 从 9001 递增。不要解释。",
}
EXPECTED = {
    "builds": [dict(id=i, lane=(i-1)%4, run=f"build-{i:02}") for i in range(1, 25)],
    "nodes": [dict(host=f"node-{i:02}", region="east" if i%2 else "west", port=9000+i) for i in range(1, 33)],
    "select": FIXTURE["answer"],
}


def assess(name, text):
    """Keep exact checks separate from indicators. Never run generated code."""
    if name in EXPECTED:
        try:
            actual = json.loads(text)
        except ValueError:
            return "invalid_json"
        return "exact" if json.dumps(actual, sort_keys=True) == json.dumps(EXPECTED[name], sort_keys=True) else "wrong_values"
    if name == "dates":
        days = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
        rows = [f"2027-02-{i+1:02},{days[i%7]}" for i in range(28)]
        return "exact" if text.strip().splitlines() == rows else "wrong_csv"
    if name in ("merge", "squares"):
        code = re.sub(r"^\x60{3}(?:python|py)?\s*|\x60{3}$", "", text.strip())
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return "invalid_python"
        if name == "squares":
            expected = "\n".join(f"assert square({i}) == {i*i}" for i in range(1, 37))
            return "exact" if ast.dump(tree) == ast.dump(ast.parse(expected)) else "different_ast"
        return dict(generator=any(isinstance(f, ast.FunctionDef) and f.name == "merge_events"
                                  and any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(f))
                                  for f in tree.body))
    if name == "rollback":
        return dict(keywords=[w for w in ("快照", "回滚", "连通") if w in text])
    if name == "storage":
        return dict(words=len(text.split()), mentions_both=all(w in text.lower() for w in ("column", "row")))


def arrival_lines(response, start):
    """Timestamp bytes as the reader observes them, before parsing SSE.

    Complete lines delivered by one read share a timestamp. Retain partial
    UTF-8/JSON bytes until their line arrives; an HTTP read is not a token.
    """
    pending = b""
    while block := response.read1(65536):
        elapsed = perf_counter() - start
        *lines, pending = (pending + block).split(b"\n")
        for line in lines:
            yield line, elapsed
    if pending:
        yield pending, elapsed


def arrival_events(response, start):
    """Dispatch SSE data only once the terminating blank line arrives."""
    parts = []
    for line, elapsed in arrival_lines(response, start):
        line = line.removesuffix(b"\r")
        if line.startswith(b"data:"):
            parts.append(line[5:].removeprefix(b" "))
        elif not line and parts:
            yield b"\n".join(parts).strip(), elapsed
            parts.clear()


def checked_usage(usage, limit):
    if not isinstance(usage, dict):
        raise RuntimeError("invalid usage")
    for key in ("completion_tokens", "prompt_tokens", "total_tokens"):
        value = usage.get(key)
        if type(value) is not int or value < 0:
            raise RuntimeError(f"{key} must be a nonnegative integer")
    tokens, prompt = usage["completion_tokens"], usage["prompt_tokens"]
    if tokens > limit or usage["total_tokens"] != prompt + tokens:
        raise RuntimeError("usage exceeds output limit or token totals disagree")
    for key, field, cap in (("prompt_tokens_details", "cached_tokens", prompt),
                            ("completion_tokens_details", "reasoning_tokens", tokens)):
        details = usage.get(key)
        if details is None:
            continue
        if not isinstance(details, dict):
            raise RuntimeError(f"invalid {key}")
        value = details.get(field, 0)
        if type(value) is not int or not 0 <= value <= cap:
            raise RuntimeError(f"invalid {field} count")
    return bool((usage.get("completion_tokens_details") or {}).get("reasoning_tokens"))


def turn(port, headers, model, history, limit, *, sampling=None):
    body = dict(model=model, messages=history, temperature=0, max_tokens=limit, stream=True,
                stream_options=dict(include_usage=True), reasoning_effort="off",
                chat_template_kwargs=dict(enable_thinking=False))
    if sampling:
        body.update(sampling)
    chunks = []
    first = last = first_model = first_visible = finish = None
    usage = {}
    reasoning = tools = False
    start = perf_counter()
    error = None
    try:
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=180)) as conn:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"chat/completions HTTP {response.status}")
            for data, elapsed in arrival_events(response, start):
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if not isinstance(event, dict):
                    raise RuntimeError("invalid stream event")
                if "error" in event:
                    raise RuntimeError("server reported a stream error")
                if event.get("usage") is not None:
                    reported = event["usage"]
                    json.dumps(reported, ensure_ascii=False, allow_nan=False).encode()
                    if usage and usage != reported:
                        raise RuntimeError("conflicting usage")
                    usage = reported
                    reasoning |= checked_usage(usage, limit)
                choices = event.get("choices", [])
                if not isinstance(choices, list) or len(choices) > 1:
                    raise RuntimeError("expected at most one stream choice")
                for choice in choices:
                    if (not isinstance(choice, dict) or type(choice.get("index")) is not int
                            or choice["index"] != 0):
                        raise RuntimeError("invalid stream choice index")
                    prior_finish = finish
                    terminal = choice.get("finish_reason")
                    if terminal is not None:
                        if not isinstance(terminal, str) or not terminal:
                            raise RuntimeError("invalid finish reason")
                        if finish is not None and terminal != finish:
                            raise RuntimeError("conflicting finish reasons")
                        finish = terminal
                    delta = choice.get("delta")
                    if delta is None:
                        delta = {}
                    if not isinstance(delta, dict):
                        raise RuntimeError("invalid stream delta")
                    content = delta.get("content")
                    if content is not None and not isinstance(content, str):
                        raise RuntimeError("invalid content delta")
                    thought = bool(delta.get("reasoning_content") or delta.get("reasoning"))
                    call = bool(delta.get("tool_calls") or delta.get("function_call"))
                    if prior_finish is not None and (content or thought or call):
                        raise RuntimeError("model output after finish")
                    reasoning |= thought
                    tools |= call
                    if not (content or thought or call):
                        continue  # Role, finish and usage events do not deliver model output.
                    if first_model is None:
                        first_model = elapsed
                    if content:
                        content.encode()  # Reject malformed escaped Unicode before retaining text.
                        last = elapsed
                        if first is None:
                            first = elapsed
                        if first_visible is None and content.strip():
                            first_visible = elapsed
                        chunks.append(content)
            else:
                raise EOFError("missing SSE terminator")
    except (http.client.HTTPException, OSError, EOFError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
        if limit == 1:
            raise
        error = str(exc) if isinstance(exc, (EOFError, RuntimeError)) else type(exc).__name__
    wall = perf_counter() - start
    if error is None:
        if not usage:
            error = "missing usage"
        elif finish not in ("stop", "length", "tool_calls", "function_call"):
            error = "missing or unexpected finish reason"
        elif first_model is not None and usage["completion_tokens"] == 0:
            error = "model output with zero completion_tokens"
        elif first_model is None and finish == "stop" and usage["completion_tokens"] == 0:
            error = "missing model output"
        elif finish != "length" and tools != (finish in ("tool_calls", "function_call")):
            error = "finish reason disagrees with tool output"
    if limit == 1:
        if error:
            raise RuntimeError(error)
        return
    status = ("failed" if error else "truncated" if finish == "length" else "tool" if tools
              else "no_visible" if first_visible is None else "completed")
    tokens = usage.get("completion_tokens", 0) if isinstance(usage, dict) else 0
    rate = ((tokens-1)/(last-first) if status == "completed" and finish == "stop"
            and first_visible is not None and last > first and tokens > 1 and not (reasoning or tools) else None)
    text = "".join(chunks)
    if status == "completed" and finish == "stop" and first_visible is not None:
        history.append(dict(role="assistant", content=text))
    return dict(first=first, last=last, first_model=first_model, first_visible=first_visible,
                wall=wall, usage=usage, finish=finish, status=status, error=error, decode_tps=rate,
                sha=hashlib.sha256(text.encode()).hexdigest(), nchars=len(text))


def scenarios(suite):
    groups = {"more": MORE, "records": RECORDS, "all": MORE | RECORDS}
    if suite == "review":
        return [[(f"review{i}", a), (f"follow{i}", b)] for i, (a, b) in enumerate(FIXTURE["reviews"], 1)]
    return [[(k, v)] for k, v in groups[suite].items()]


def decode_rate(rows):
    if rows and all(r["decode_tps"] for r in rows):
        tokens = sum(r["usage"]["completion_tokens"] - 1 for r in rows)
        return tokens / sum(r["last"] - r["first"] for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model")
    parser.add_argument("--label", default="")
    parser.add_argument("--output", type=int, default=1024, help="maximum tokens per scored reply")
    parser.add_argument("--suite", choices=("more", "records", "all", "review"), default="all",
                        help="all combines more and records; review runs six separate multi-turn requests")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.output < 2:
        parser.error("--output must allow at least two tokens")
    check_benchmark_host()
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("AE_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    if not args.model:
        with closing(http.client.HTTPConnection("127.0.0.1", args.port, timeout=30)) as conn:
            conn.request("GET", "/v1/models", headers=headers)
            models = json.load(conn.getresponse()).get("data", [])
            if len(models) != 1:
                parser.error("expected one available model; specify --model")
            args.model = models[0]["id"]
    turn(args.port, headers, args.model, [dict(role="user", content="OK")], 1)
    tasks = scenarios(args.suite)
    rows = []
    for task in tasks:
        history = []
        for name, prompt in task:
            history.append(dict(role="user", content=prompt))
            row = turn(args.port, headers, args.model, history, args.output)
            has_answer = history[-1]["role"] == "assistant"
            row.update(name=name, check=assess(name, history[-1]["content"]) if has_answer else None)
            rows.append(row)
            rate = row["decode_tps"]
            visible = row["first_visible"]
            model_time = row["first_model"]
            print(name, "model", round(1000*model_time) if model_time is not None else "n/a", "ms",
                  "visible", round(1000*visible) if visible is not None else "n/a", "ms",
                  round(rate, 1) if rate else "n/a", "tok/s", row["status"], row["finish"], row["check"], flush=True)
            if not has_answer:
                # No visible answer, or an unhandled tool call: do not invent
                # an assistant turn simply to continue a multi-turn benchmark.
                break
    skipped = sum(map(len, tasks))-len(rows)
    speed = None if skipped else decode_rate(rows)
    summary = dict(decode_tps=speed, wall_s=sum(r["wall"] for r in rows), skipped=skipped,
                   **{status: sum(r["status"] == status for r in rows)
                      for status in ("completed", "truncated", "tool", "no_visible", "failed")})
    if args.suite == "all" and not skipped:
        # Do not mix structured records with free writing when judging draft efficiency.
        open_ended = {"rollback", "merge", "storage"}
        summary["open_tps"] = decode_rate([r for r in rows if r["name"] in open_ended])
        summary["structured_tps"] = decode_rate([r for r in rows if r["name"] not in open_ended])
    # Preserve the original scenario fingerprint with the original token limit.
    case = tasks if args.output == 1024 else (tasks, args.output)
    scenario = hashlib.sha256(json.dumps(case).encode()).hexdigest()
    result = dict(label=args.label, model=args.model, suite=args.suite, output=args.output,
                  scenario=scenario, summary=summary, records=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(summary)
    if summary["failed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
