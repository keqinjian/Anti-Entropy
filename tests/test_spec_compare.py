"""Real loopback SSE arrival and usage checks without an engine or model."""
from contextlib import contextmanager, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
import hashlib
import json
from pathlib import Path
import tempfile
from threading import Thread
from time import perf_counter
import unittest
from unittest.mock import patch

from tools import spec_compare


def frame(delta=None, *, finish=None, usage=None):
    choices = [] if usage is not None else [dict(index=0, delta=delta or {}, finish_reason=finish)]
    event = dict(choices=choices)
    if usage is not None:
        event["usage"] = usage
    return b"data: " + json.dumps(event, ensure_ascii=False).encode() + b"\r\n\r\n"


ROLE = frame(dict(role="assistant", content=""))
DONE = b"data: [DONE]\r\n\r\n"


def content(value):
    return frame(dict(content=value))


def complete(tokens, *, finish="stop", details=None):
    usage = dict(prompt_tokens=10, completion_tokens=tokens, total_tokens=10+tokens)
    if details is not None:
        usage["completion_tokens_details"] = details
    return [frame(finish=finish), frame(usage=usage), DONE]


@contextmanager
def loopback(chunks):
    """Each block is a real HTTP transfer-coding chunk, not a model token."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for i, block in enumerate(chunks):
                trailer = b"0\r\n\r\n" if i == len(chunks)-1 else b""
                self.wfile.write(f"{len(block):x}\r\n".encode() + block + b"\r\n" + trailer)
                self.wfile.flush()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.01), daemon=True)
        worker.start()
        try:
            yield server.server_port, requests
        finally:
            server.shutdown()
            worker.join()


class SpecCompareTest(unittest.TestCase):
    def turn(self, chunks, limit=128):
        history = [dict(role="user", content="fixture")]
        with loopback(chunks) as (port, requests):
            result = spec_compare.turn(port, {"Content-Type": "application/json"}, "fixture", history, limit)
        self.assertEqual(len(requests), 1)
        path, body = requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertTrue(body["stream"])
        self.assertTrue(body["stream_options"]["include_usage"])
        return result, history

    def test_role_then_whitespace_and_split_unicode_then_late_usage(self):
        event = content("你好")
        split = event.index("你".encode()) + 1
        row, history = self.turn([ROLE, content(" "), event[:split], event[split:], content(" world"), *complete(19)])
        self.assertEqual(history[-1]["content"], " 你好 world")
        self.assertEqual(row["sha"], hashlib.sha256(" 你好 world".encode()).hexdigest())
        self.assertEqual(row["first_model"], row["first"])
        self.assertLess(row["first"], row["first_visible"])
        self.assertLess(row["first_visible"], row["last"])
        self.assertLessEqual(row["last"], row["wall"])
        self.assertEqual(row["usage"]["completion_tokens"], 19)
        self.assertEqual(row["finish"], "stop")
        # Usage, not the three content events or seven HTTP body chunks.
        self.assertAlmostEqual(row["decode_tps"] * (row["last"]-row["first"]), 18)

    def test_reasoning_precedes_visible_text(self):
        row, history = self.turn([ROLE, frame(dict(reasoning_content="thinking")), content("one"), content(" two"),
                                  *complete(8, details=dict(reasoning_tokens=3))])
        self.assertLess(row["first_model"], row["first_visible"])
        self.assertEqual(row["first_visible"], row["first"])
        self.assertIsNone(row["decode_tps"])
        self.assertEqual(history[-1]["content"], "one two")
        self.assertEqual(row["usage"]["completion_tokens_details"]["reasoning_tokens"], 3)

    def test_one_content_event_may_have_multiple_tokens(self):
        row, _ = self.turn([ROLE, content("many tokens at once"), *complete(7)])
        self.assertEqual(row["first_model"], row["first_visible"])
        self.assertEqual(row["first"], row["last"])
        self.assertEqual(row["usage"]["completion_tokens"], 7)
        self.assertIsNone(row["decode_tps"])

    def test_coalesced_events_are_observed_together(self):
        row, history = self.turn([ROLE, content("one") + content(" two"), *complete(3)])
        self.assertEqual(history[-1]["content"], "one two")
        # TCP may fragment even a single server write. If the reader observed
        # separate arrivals, only the usage-derived span proxy is available.
        if row["first"] == row["last"]:
            self.assertIsNone(row["decode_tps"])
        else:
            self.assertAlmostEqual(row["decode_tps"] * (row["last"]-row["first"]), 2)

        # Deterministically verify the one-read case, using real clock readings.
        lines = list(spec_compare.arrival_lines(BytesIO(content("one") + content(" two")), perf_counter()))
        observations = [arrival for line, arrival in lines if line.startswith(b"data:")]
        self.assertEqual(len(observations), 2)
        self.assertEqual(observations[0], observations[1])

    def test_tools_only_has_model_time_but_no_visible_text(self):
        chunks = [ROLE, frame(dict(tool_calls=[dict(index=0, id="fixture", type="function",
                                                  function=dict(name="example", arguments=""))])),
                  frame(dict(tool_calls=[dict(index=0, function=dict(arguments="{}"))])),
                  *complete(11, finish="tool_calls")]
        row, history = self.turn(chunks)
        self.assertIsNotNone(row["first_model"])
        self.assertLessEqual(row["first_model"], row["wall"])
        self.assertEqual(row["finish"], "tool_calls")
        for field in ("first_visible", "first", "last", "decode_tps"):
            self.assertIsNone(row[field])
        self.assertEqual(row["usage"]["completion_tokens"], 11)
        self.assertEqual(row["sha"], hashlib.sha256(b"").hexdigest())
        self.assertEqual(row["nchars"], 0)
        self.assertEqual(history, [dict(role="user", content="fixture")])

    def test_text_and_tool_call_also_have_no_comparable_rate(self):
        row, history = self.turn([ROLE, content("one"), content(" two"),
                                  frame(dict(tool_calls=[dict(index=0, function=dict(name="example", arguments="{}"))])),
                                  *complete(8, finish="tool_calls")])
        self.assertEqual(row["first_model"], row["first_visible"])
        self.assertIsNone(row["decode_tps"])
        self.assertEqual(row["nchars"], len("one two"))
        self.assertEqual(history, [dict(role="user", content="fixture")])

    def test_usage_only_reasoning_metadata_disables_rate(self):
        row, _ = self.turn([ROLE, content("one"), content(" two"),
                            *complete(6, details=dict(reasoning_tokens=2))])
        self.assertEqual(row["first_model"], row["first_visible"])
        self.assertIsNone(row["decode_tps"])

    def test_reported_token_count_must_be_a_nonnegative_integer(self):
        for tokens in (-1, 2.5, True, "2", None):
            with self.subTest(tokens=tokens), self.assertRaisesRegex(RuntimeError, "nonnegative integer"):
                self.turn([ROLE, content("one"), frame(finish="stop"), frame(usage=dict(completion_tokens=tokens)), DONE])
        with self.assertRaisesRegex(RuntimeError, "missing.*usage"):
            self.turn([ROLE, content("one"), frame(finish="stop"), DONE])

    def test_warmup_still_requires_terminator(self):
        self.assertEqual(self.turn([ROLE, content("OK"), *complete(1)], limit=1),
                         (None, [dict(role="user", content="fixture")]))
        with self.assertRaisesRegex(EOFError, "missing SSE terminator"):
            self.turn([ROLE, content("OK"), *complete(1)[:-1]], limit=1)

    def run_cli(self, chunks, tasks):
        with (loopback(chunks) as (port, requests), tempfile.TemporaryDirectory() as folder,
              patch.object(spec_compare, "scenarios", return_value=tasks),
              patch.object(spec_compare, "check_benchmark_host"),
              patch.object(spec_compare, "assess", side_effect=AssertionError("no visible answer")),
              redirect_stdout(StringIO())):
            output = Path(folder) / "result.json"
            with patch("sys.argv", ["spec_compare", "--port", str(port), "--model", "fixture", "--out", str(output)]):
                spec_compare.main()
            result = json.loads(output.read_text(encoding="utf8"))
        return result, requests

    def test_cli_does_not_grade_or_continue_tool_only_turn(self):
        chunks = [ROLE, frame(dict(tool_calls=[dict(index=0, function=dict(name="example", arguments="{}"))])),
                  *complete(2, finish="tool_calls")]
        result, requests = self.run_cli(chunks, [[("merge", "first"), ("follow", "later")]])
        self.assertEqual(len(requests), 2)  # One warmup, one measured turn; no follow-up.
        self.assertEqual(len(result["records"]), 1)
        self.assertIsNone(result["records"][0]["check"])
        self.assertIsNone(result["summary"]["decode_tps"])

    def test_cli_no_measured_turns_has_no_rate(self):
        result, requests = self.run_cli([ROLE, content("OK"), *complete(1)], [])
        self.assertEqual(len(requests), 1)
        self.assertEqual(result["records"], [])
        self.assertIsNone(result["summary"]["decode_tps"])
        self.assertEqual(result["summary"]["wall_s"], 0)
