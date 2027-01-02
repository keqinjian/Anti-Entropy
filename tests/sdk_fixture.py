"""Exercise the real HTTP adapter through a pinned OpenAI SDK, without weights.

Build ae_server_test with AE_HTTP_TESTS; pass the local test executable.
This intentionally uses synthetic generation, not the live-model sdk_smoke.py.
"""
import argparse
from collections import deque
from contextlib import contextmanager
import json
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
import time

import httpx2 as httpx
import openai

SDK_VERSION = "3.22.1"
HTTPX_VERSION = "2.18.4"
KEY = "loopback-test"
MODEL = "qwen4-35b-a3b"
CODE = " " * 1000 + '中文代码 "a\\b" </parameter>\n  # next line\n'
FUNCTION = dict(name="write", parameters={
    "type": "object",
    "properties": {"code": {"type": "string"}, "n": {"type": "integer"},
                   "label": {"type": "string"}, "logs": {"type": "boolean"}},
    "required": ["code", "n", "logs"],
})


def check(ok, label):
    if not ok:
        raise RuntimeError(label)


@contextmanager
def fixture(executable):
    with subprocess.Popen([str(executable), "--sdk-fixture"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8") as child:
        lines = queue.Queue()
        diagnostics = deque(maxlen=20)

        def read():
            for line in child.stdout:
                diagnostics.append(line.rstrip())
                lines.put(line.rstrip())
            lines.put(None)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            deadline = time.monotonic() + 15
            while True:
                try:
                    line = lines.get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty:
                    raise RuntimeError("fixture startup timed out") from None
                check(line is not None, "fixture exited before listening: " + "\n".join(diagnostics))
                if line.startswith("SDK_FIXTURE_PORT="):
                    port = int(line.split("=", 1)[1])
                    check(1 <= port <= 65535, "invalid fixture port")
                    break
            yield f"http://127.0.0.1:{port}"
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                raise RuntimeError("fixture failed to stop")
            reader.join(timeout=2)
        check(child.returncode == 0, f"fixture exit code {child.returncode}")


def user(content):
    return dict(role="user", content=content)


def chat(client, **kwargs):
    return client.chat.completions.create(model=MODEL, **kwargs)


def respond(client, **kwargs):
    return client.responses.create(model=MODEL, **kwargs)


def usage_chat(u):
    return u.prompt_tokens, u.completion_tokens, u.total_tokens


def usage_response(u):
    return u.input_tokens, u.output_tokens, u.total_tokens


def text_parity(client):
    history = [user("Unicode")]
    plain = chat(client, messages=history)
    with chat(client, messages=history, stream=True,
              stream_options={"include_usage": True}) as stream:
        chunks = list(stream)
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    finishes = [c.choices[0].finish_reason for c in chunks
                if c.choices and c.choices[0].finish_reason]
    check(text == plain.choices[0].message.content == "逆熵", "Chat Unicode parity")
    check(finishes == [plain.choices[0].finish_reason] == ["stop"], "Chat finish")
    usages = [usage_chat(c.usage) for c in chunks if c.usage is not None]
    check(usages == [usage_chat(plain.usage)] == [(19, 3, 22)], "Chat usage parity")
    plain = respond(client, input="Unicode", store=False)
    with client.responses.stream(model=MODEL, input="Unicode", store=False) as stream:
        text = "".join(e.delta for e in stream if e.type == "response.output_text.delta")
        final = stream.get_final_response()
    check(text == final.output_text == plain.output_text == "逆熵", "Responses Unicode parity")
    check(final.status == plain.status == "completed", "Responses finish")
    check(usage_response(final.usage) == usage_response(plain.usage) == (19, 3, 22),
          "Responses usage parity")


def effort_aliases(client):
    # Use the existing native "profile" callback rather than a second schema.
    # Discovery, Chat, Responses and the effective request must agree after
    # the native effort parser was shared by the CLI and server.
    models = [m.model_dump() for m in client.models.list().data if m.id == MODEL]
    expected = {"none": "off", "medium": "high", "max": "xhigh"}
    check(len(models) == 1 and models[0].get("effort_aliases") == expected,
          "SDK discovery effort aliases")
    history = [dict(role="developer", content="test"), user("profile")]
    opts = dict(temperature=0.6, top_p=0.95)
    for alias, canonical in expected.items():
        extra = {"top_k": 20, "reasoning_effort": alias,
                 "chat_template_kwargs": {"reasoning_effort": canonical}}
        choice = chat(client, messages=history, max_completion_tokens=2048,
                      extra_body=extra, **opts).choices[0]
        check(choice.message.content == canonical,
              f"Chat effective effort for {alias}")
        result = respond(client, input=history, max_output_tokens=2048, store=False,
                         extra_body={"top_k": 20, "reasoning": {"effort": alias}}, **opts)
        check(result.output_text == canonical,
              f"Responses effective effort for {alias}")
    try:
        chat(client, messages=history, max_completion_tokens=2048, **opts,
             extra_body={"top_k": 20, "reasoning_effort": "none",
                         "chat_template_kwargs": {"reasoning_effort": "high"}})
    except openai.BadRequestError:
        pass
    else:
        raise RuntimeError("conflicting canonical efforts were accepted")


def tool_args(call):
    check(call.name == FUNCTION["name"], "tool function name changed")
    return json.loads(call.arguments)


def validate_args(args):
    check(len(args) == 2 and all(type(a["n"]) is int and type(a["logs"]) is bool
                                 for a in args), "tool parameter types changed")
    check(args == [{"code": CODE, "n": 0, "label": "True", "logs": True},
                   {"code": CODE, "n": 1, "label": "True", "logs": False}],
          "typed/split tool arguments changed")


def tools_parity(client):
    history = [user("tools")]
    opts = dict(messages=history, tools=[dict(type="function", function=FUNCTION)],
                reasoning_effort="high")
    plain = chat(client, **opts)
    with client.chat.completions.stream(model=MODEL, **opts,
                                        stream_options={"include_usage": True}) as stream:
        fragments = {}
        for e in stream:
            if e.type == "chunk":
                for choice in e.chunk.choices:
                    for call in choice.delta.tool_calls or []:
                        if call.function and call.function.arguments:
                            fragments.setdefault(call.index, []).append(call.function.arguments)
        final = stream.get_final_completion()
    a = plain.choices[0]
    b = final.choices[0]
    check(a.finish_reason == b.finish_reason == "tool_calls", "Chat tool finish")
    check(a.message.tool_calls and b.message.tool_calls, "Chat tools missing")
    validate_args([tool_args(c.function) for c in a.message.tool_calls])
    validate_args([tool_args(c.function) for c in b.message.tool_calls])
    check(all(len(parts) > 1 for parts in fragments.values()) and len(fragments) == 2,
          "Chat fixture did not exercise argument fragmentation")
    validate_args([json.loads("".join(fragments[i])) for i in range(2)])
    check(usage_chat(plain.usage) == usage_chat(final.usage), "Chat tool usage parity")
    check(len({c.id for c in b.message.tool_calls}) == 2, "Chat tool IDs")
    history = [*history, b.message,
               dict(role="tool", tool_call_id=b.message.tool_calls[1].id, content="second"),
               dict(role="tool", tool_call_id=b.message.tool_calls[0].id, content="first")]
    check(chat(client, **dict(opts, messages=history)).choices[0].message.content == "逆熵",
          "SDK object tool history replay")
    opts = dict(input="tools", tools=[dict(type="function", **FUNCTION)],
                reasoning={"effort": "high"}, store=False)
    plain = respond(client, **opts)
    fragments = {}
    with client.responses.stream(model=MODEL, **opts) as stream:
        for e in stream:
            if e.type == "response.function_call_arguments.delta":
                fragments.setdefault(e.item_id, []).append(e.delta)
        final = stream.get_final_response()
    calls = [c for c in final.output if c.type == "function_call"]
    check(len(calls) == 2 and len({c.call_id for c in calls}) == 2, "Responses tool IDs")
    check(all(c.status == "completed" and len(fragments[c.id]) > 1 and
              "".join(fragments[c.id]) == c.arguments for c in calls), "Responses tool fragments")
    validate_args([tool_args(c) for c in calls])
    validate_args([tool_args(c) for c in plain.output if c.type == "function_call"])
    check(usage_response(plain.usage) == usage_response(final.usage), "Responses tool usage parity")
    history = [user("tools"), *final.output,
               dict(type="function_call_output", call_id=calls[1].call_id, output="second"),
               dict(type="function_call_output", call_id=calls[0].call_id, output="first")]
    replay = respond(client, **dict(opts, input=history))
    check(replay.output_text == "逆熵", "Responses SDK object tool history replay")


def incomplete_tools(client):
    opts = dict(messages=[user("truncated")], tools=[dict(type="function", function=FUNCTION)])
    plain = chat(client, **opts)
    check(plain.choices[0].finish_reason == "length" and
          not plain.choices[0].message.tool_calls, "nonstream incomplete Chat tool")
    with chat(client, **opts, stream=True, stream_options={"include_usage": True}) as stream:
        chunks = list(stream)
    finishes = [c.choices[0].finish_reason for c in chunks
                if c.choices and c.choices[0].finish_reason]
    usages = [usage_chat(c.usage) for c in chunks if c.usage is not None]
    check(finishes == ["length"] and usages == [usage_chat(plain.usage)],
          "Chat incomplete terminal or usage")
    opts = dict(input="truncated", tools=[dict(type="function", **FUNCTION)], store=False)
    plain = respond(client, **opts)
    check(plain.status == "incomplete" and len(plain.output) == 1 and
          plain.output[0].type == "function_call" and
          plain.output[0].name == FUNCTION["name"] and
          plain.output[0].status == "incomplete", "nonstream incomplete Responses tool")
    with respond(client, **opts, stream=True) as stream:
        events = list(stream)
    check(events and events[-1].type == "response.incomplete", "Responses incomplete terminal")
    final = events[-1].response
    fragments = "".join(e.delta for e in events if e.type == "response.function_call_arguments.delta")
    check(final.status == "incomplete" and len(final.output) == 1 and
          final.output[0].type == "function_call" and
          final.output[0].name == FUNCTION["name"] and final.output[0].status == "incomplete" and
          fragments and fragments == plain.output[0].arguments == final.output[0].arguments and
          usage_response(final.usage) == usage_response(plain.usage),
          "Responses incomplete fragment or usage parity")


def stored_history(client):
    first = respond(client, input="original", instructions="old instruction", store=True)
    try:
        stored = client.responses.retrieve(first.id)
        check(stored.output_text == first.output_text == "逆熵", "stored response retrieval")
        with client.responses.stream(model=MODEL, input="continue stored",
                                     previous_response_id=first.id, instructions="new instruction",
                                     store=False) as stream:
            text = "".join(e.delta for e in stream if e.type == "response.output_text.delta")
            final = stream.get_final_response()
        check(text == final.output_text == "逆熵" and final.previous_response_id == first.id,
              "stored history continuation")
    finally:
        client.responses.delete(first.id)
    try:
        client.responses.retrieve(first.id)
    except openai.NotFoundError:
        return
    raise RuntimeError("deleted response remained retrievable")


def cancellation(client, raw):
    before = raw.get("/v1/stats").raise_for_status().json()
    events = []
    with respond(client, input="partial-cancel", stream=True, store=False) as stream:
        for e in stream:
            events.append(e)
            if e.type == "response.output_text.delta":
                peer = respond(client, input="Unicode", store=False)
                check(peer.status == "completed" and peer.output_text == "逆熵",
                      "independent short request failed during long request")
                requests = raw.get("/v1/requests").raise_for_status().json()["requests"]
                check(len(requests) == 1, "unexpected active fixture request count")
                cancelled = raw.post(f"/v1/requests/{requests[0]['id']}/cancel", json={})
                check(cancelled.status_code == 202, "request cancellation refused")
    check(events, "cancelled Responses stream emitted no events")
    terminal = events[-1]
    check(terminal.type == "response.cancelled", f"unexpected terminal: {terminal.type}")
    data = terminal.model_dump()
    check(data["response"]["status"] == "cancelled", "cancelled response status")
    usage = data["response"]["usage"]
    check((usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) ==
          (7, 1, 8), "cancelled usage")
    after = raw.get("/v1/stats").raise_for_status().json()
    check(after["active"] == after["queued"] == 0 and
          after["cancelled"] - before["cancelled"] == 1 and
          after["completed"] - before["completed"] == 1 and
          after["input_tokens"] - before["input_tokens"] == 26 and
          after["output_tokens"] - before["output_tokens"] == 4, "cancellation ledger")
    check(respond(client, input="Unicode", store=False).output_text == "逆熵",
          "fixture unusable after cancellation")


BOUNDARIES = [
    ("max_completion_tokens", 0, 400),
    ("max_completion_tokens", 1.5, 400),
    ("max_completion_tokens", 2**32, 400),
    ("max_completion_tokens", 8192, 400),
    ("seed", 0, 200), ("seed", 2**32 - 1, 200),
    ("seed", 2**32, 400), ("seed", 0.25, 400),
    ("top_k", 0, 200), ("top_k", 1.5, 400),
    ("temperature", 0, 200), ("temperature", 2, 200),
    ("temperature", 2.5, 400), ("temperature", True, 400),
    ("top_p", 0, 400), ("top_p", 0.25, 200),
    ("top_p", 1.25, 400),
]


def boundaries(client, raw):
    for endpoint, create, base, limit in [
        ("chat/completions", chat, {"messages": [user("Unicode")]}, "max_completion_tokens"),
        ("responses", respond, {"input": "Unicode", "store": False}, "max_output_tokens"),
    ]:
        cases = BOUNDARIES + ([("max_tokens", 16, 400)] if endpoint == "chat/completions" else [])
        for field, value, expected in cases:
            field = limit if field == "max_completion_tokens" else field
            opts = {limit: 16, field: value}
            http = raw.post(f"/v1/{endpoint}", json=dict(base, **opts, model=MODEL))
            try:
                create(client, **base, extra_body=opts)
                code = 200
            except openai.APIStatusError as e:
                code = e.status_code
                check(http.json()["error"]["code"] == e.response.json()["error"]["code"],
                      f"SDK changed error code: {endpoint} {field}={value!r}")
            print(f"boundary {endpoint} {field}={value!r}: raw={http.status_code}, SDK={code}")
            check(http.status_code == code == expected,
                  f"boundary mismatch: {endpoint} {field}={value!r}")


def cli_numbers(executable):
    # The empty directory stops at model discovery; lexical parsing is not
    # evidence that the native runtime has admitted a request.
    flags = {"max_completion_tokens": "max-tokens", "seed": "seed", "top_k": "top-k",
             "temperature": "temperature", "top_p": "top-p"}
    with tempfile.TemporaryDirectory(prefix="ae-cli-empty-") as empty:
        for field, value, _ in BOUNDARIES:
            spelling = str(value)
            integer = field in {"max_completion_tokens", "seed", "top_k"}
            invalid = isinstance(value, bool) or (integer and
                       (not isinstance(value, int) or not 0 <= value < 2**32))
            r = subprocess.run([str(executable), "run", empty, "--cpu", "--cores", "1",
                                "--plan", "--" + flags[field], spelling],
                               capture_output=True, text=True, encoding="utf-8", timeout=10)
            expected = "invalid number:" if invalid else "supply model files or a directory of shards"
            check(r.returncode == 2 and expected in r.stderr,
                  f"unexpected CLI probe: {field}={value!r}: {r.stderr.strip()}")
            status = "lexically_rejected" if invalid else "reached_model_discovery"
            print(f"CLI {flags[field]}={value!r}: {status}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", required=True, type=Path, help="ae_server_test executable")
    p.add_argument("--ae", type=Path, help="optional native ae for lexical number probes")
    args = p.parse_args()
    check(openai.__version__ == SDK_VERSION and httpx.__version__ == HTTPX_VERSION,
          f"install openai=={SDK_VERSION} httpx2=={HTTPX_VERSION}")
    print(f"openai {openai.__version__}, httpx2 {httpx.__version__}", flush=True)
    with fixture(args.fixture.resolve()) as url, \
            openai.OpenAI(base_url=url + "/v1", api_key=KEY,
                          max_retries=0, timeout=10,
                          http_client=openai.DefaultHttpxClient(trust_env=False, follow_redirects=False)) as client, \
            httpx.Client(base_url=url, headers={"Authorization": f"Bearer {KEY}"},
                         timeout=10, trust_env=False, follow_redirects=False) as raw:
        for test in (text_parity, effort_aliases, tools_parity, incomplete_tools, stored_history):
            test(client)
            print(f"{test.__name__}: passed", flush=True)
        for test in (cancellation, boundaries):
            test(client, raw)
            print(f"{test.__name__}: passed", flush=True)
    if args.ae:
        cli_numbers(args.ae.resolve())
    print("Offline SDK fixture passed")


if __name__ == "__main__":
    main()
