"""Exercise a local DS41 text server across the index boundary and a cached SSE turn."""
import argparse
import json
import time

from local_service import LocalService


def run(port, rows):
    client = LocalService(port, "", 0, None)
    if client.model != "deepseek-v4.1-flash-1214":
        raise ValueError("expected the local DS41 text server")
    log = [f"部署 {i:03d} / 版本 AE-{(i*317+163)%997:03d} / 延迟 {61+i%9} ms / 状态正常" for i in range(rows)]
    target = rows//2
    prompt = "以下为部署记录。\n" + "\n".join(log)
    prompt += f"\n请原样摘录部署 {target:03d} 的完整一行，只返回该行，不要代码块。"
    messages = [dict(role="user", content=prompt)]
    started = time.perf_counter()
    result = client.call("chat/completions", dict(messages=messages, max_tokens=48))
    choice = result["choices"][0]
    answer = choice["message"]["content"].strip()
    print(json.dumps(dict(stage="extract", seconds=time.perf_counter()-started, usage=result["usage"],
                          answer=answer, expected=log[target]), ensure_ascii=False), flush=True)
    messages += [choice["message"], dict(role="user", content="只输出刚才那条记录的版本号。")]
    usage = finish = None
    chunks = []
    started = time.perf_counter()
    body = dict(messages=messages, max_tokens=24, stream=True, stream_options=dict(include_usage=True))
    with client.response("chat/completions", body) as stream:
        for line in stream:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            event = json.loads(line[6:])
            if event.get("usage"):
                usage = event["usage"]
            for part in event["choices"]:
                chunks.append(part["delta"].get("content", ""))
                finish = part["finish_reason"] or finish
        else:
            raise RuntimeError("incomplete stream")
    follow = "".join(chunks).strip()
    print(json.dumps(dict(stage="follow", seconds=time.perf_counter()-started, usage=usage,
                          answer=follow), ensure_ascii=False))
    if not usage or usage["prompt_tokens_details"]["cached_tokens"] < result["usage"]["prompt_tokens"]:
        raise ValueError("missing prefix reuse")
    if choice["finish_reason"] != "stop" or finish != "stop" or answer != log[target] or follow != log[target].split(" / ")[1][3:]:
        raise ValueError("expected exact extraction and natural stop on both turns")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--rows", type=int, choices=range(1, 61), default=25, metavar="1..60")
    args = parser.parse_args()
    run(args.port, args.rows)
