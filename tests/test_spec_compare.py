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
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            blocks = chunks(body) if callable(chunks) else chunks
            for i, block in enumerate(blocks):
                trailer = b"0\r\n\r\n" if i == len(blocks)-1 else b""
                try:
                    self.wfile.write(f"{len(block):x}\r\n".encode() + block + b"\r\n" + trailer)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    break  # A rejected stream may close before all fixture bytes are sent.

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
        self.assertEqual(row["status"], "tool")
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
            usage = dict(prompt_tokens=10, completion_tokens=tokens, total_tokens=12)
            with self.subTest(tokens=tokens):
                row, history = self.turn([ROLE, content("one"), frame(finish="stop"), frame(usage=usage), DONE])
                self.assertEqual(row["status"], "failed")
                self.assertIn("nonnegative integer", row["error"])
                self.assertEqual(row["usage"], usage)
                self.assertIsNone(row["decode_tps"])
                self.assertEqual(history[-1]["role"], "user")
        row, _ = self.turn([ROLE, content("one"), frame(finish="stop"), DONE])
        self.assertEqual(row["status"], "failed")
        self.assertIn("missing usage", row["error"])

    def test_done_requires_a_complete_event_but_no_read_after_it(self):
        prefix = [content("one"), content(" two"), *complete(4)[:-1]]
        for tail in (b"data: [DONE]", b"data: [DONE]\n", b"data: [DONE]\r\n"):
            with self.subTest(tail=tail):
                row, history = self.turn(prefix + [tail])
                self.assertEqual(row["status"], "failed")
                self.assertIsNone(row["decode_tps"])
                self.assertEqual(history[-1]["role"], "user")
        row, history = self.turn(prefix + [b"data: [DONE]\n", b"\ndata: invalid\n\n"])
        self.assertEqual(row["status"], "completed")
        self.assertEqual(history[-1]["content"], "one two")

    def test_multiline_event_arrives_at_blank_line(self):
        blocks = [b'data: {"choices":\r\n', b'data: []}\r\n', b'\r\n']
        with patch.object(spec_compare, "perf_counter", side_effect=[1., 2., 3.]):
            reader = unittest.mock.Mock()
            reader.read1.side_effect = blocks + [b""]
            events = list(spec_compare.arrival_events(reader, 0))
        self.assertEqual(events, [(b'{"choices":\n[]}', 3.)])

    def test_terminal_status_and_partial_evidence(self):
        prefix = [ROLE, content("one"), content(" two")]
        stream_error = b'data: {"error":{"message":"fixture error"}}\r\n\r\n'
        cases = [(complete(4, finish="length"), "truncated", "length"),
                 (complete(4, finish="content_filter"), "failed", "content_filter"),
                 (complete(4)[:-1], "failed", "stop"), ([stream_error, DONE], "failed", None)]
        for suffix, status, finish in cases:
            with self.subTest(status=status, finish=finish):
                row, history = self.turn(prefix+suffix)
                self.assertEqual((row["status"], row["finish"]), (status, finish))
                self.assertIsNotNone(row["first_model"])
                self.assertIsNotNone(row["first_visible"])
                self.assertEqual(row["sha"], hashlib.sha256(b"one two").hexdigest())
                self.assertEqual(row["nchars"], 7)
                self.assertIsNone(row["decode_tps"])
                self.assertEqual(history[-1]["role"], "user")

    def test_usage_conservation_and_conflicting_terminal_evidence(self):
        good = dict(prompt_tokens=10, completion_tokens=4, total_tokens=14)
        bad = [dict(good, completion_tokens=129, total_tokens=139),
               dict(good, completion_tokens=0, total_tokens=10), dict(good, prompt_tokens=True),
               dict(good, total_tokens=15), dict(good, prompt_tokens_details={"cached_tokens":11}),
               dict(good, completion_tokens_details={"reasoning_tokens":5}),
               dict(good, prompt_tokens_details={"cached_tokens":True}),
               dict(good, completion_tokens_details={"reasoning_tokens":2.5})]
        prefix = [ROLE, content("one"), content(" two"), frame(finish="stop")]
        for usage in bad:
            with self.subTest(usage=usage):
                row, history = self.turn(prefix+[frame(usage=usage), DONE])
                self.assertEqual(row["status"], "failed")
                self.assertEqual(row["usage"], usage)
                self.assertIsNone(row["decode_tps"])
                self.assertEqual(history[-1]["role"], "user")
        row, _ = self.turn(prefix+[frame(usage=good), frame(usage=dict(good, completion_tokens=3, total_tokens=13)), DONE])
        self.assertEqual(row["status"], "failed")
        self.assertIn("conflicting usage", row["error"])
        self.assertEqual(row["usage"], good)

    def test_role_only_and_eos_only_are_not_comparable(self):
        row, history = self.turn([ROLE, *complete(0)])
        self.assertEqual(row["status"], "failed")
        self.assertIsNone(row["first_model"])
        row, history = self.turn([ROLE, *complete(1)])
        self.assertEqual(row["status"], "no_visible")
        self.assertIsNone(row["decode_tps"])
        self.assertEqual(history[-1]["role"], "user")
        self.assertEqual(self.turn([ROLE, *complete(1)], limit=1), (None, history))

    def test_unexpected_choice_or_content_cannot_be_compared(self):
        multiple = b'data: {"choices":[{"index":0,"delta":{"content":"one"}},{"index":1,"delta":{"content":"two"}}]}\r\n\r\n'
        wrong_index = b'data: {"choices":[{"index":1,"delta":{"content":"one"}}]}\r\n\r\n'
        invalid_unicode = b'data: {"choices":[{"index":0,"delta":{"content":"\\ud800"}}]}\r\n\r\n'
        cases = [[multiple], [wrong_index], [content("one"), frame(dict(content=1))],
                 [content("one"), invalid_unicode], [content("one"), frame(finish="stop"), content(" two")],
                 [content("one"), frame(finish="length"), frame(finish="stop")]]
        for middle in cases:
            with self.subTest(middle=middle):
                row, history = self.turn([ROLE, *middle, *complete(4)])
                self.assertEqual(row["status"], "failed")
                self.assertIsNone(row["decode_tps"])
                self.assertEqual(history[-1]["role"], "user")

    def test_warmup_still_requires_terminator(self):
        self.assertEqual(self.turn([ROLE, content("OK"), *complete(1)], limit=1),
                         (None, [dict(role="user", content="fixture")]))
        with self.assertRaisesRegex(EOFError, "missing SSE terminator"):
            self.turn([ROLE, content("OK"), *complete(1)[:-1]], limit=1)

    def run_cli(self, chunks, tasks, expected_exit=None):
        with (loopback(chunks) as (port, requests), tempfile.TemporaryDirectory() as folder,
              patch.object(spec_compare, "scenarios", return_value=tasks),
              patch.object(spec_compare, "check_benchmark_host"),
              patch.object(spec_compare, "assess", side_effect=AssertionError("no visible answer")),
              redirect_stdout(StringIO())):
            output = Path(folder) / "result.json"
            with patch("sys.argv", ["spec_compare", "--port", str(port), "--model", "fixture", "--out", str(output)]):
                if expected_exit is None:
                    spec_compare.main()
                else:
                    with self.assertRaises(SystemExit) as exc:
                        spec_compare.main()
                    self.assertEqual(exc.exception.code, expected_exit)
            result = json.loads(output.read_text(encoding="utf8"))
        return result, requests

    def test_decode_rate_counts_only_tokens_after_first_and_weights_by_time(self):
        def row(tokens, seconds):
            return dict(usage=dict(completion_tokens=tokens), first=0.2, last=0.2+seconds,
                        decode_tps=(tokens-1)/seconds)
        rows = [row(11, 1), row(61, 4)]
        self.assertAlmostEqual(spec_compare.decode_rate(rows), 14.0)
        rows[1]["decode_tps"] = None
        self.assertIsNone(spec_compare.decode_rate(rows))

    def test_cli_does_not_grade_or_continue_tool_only_turn(self):
        def chunks(body):
            if body["max_tokens"] == 1:
                return [ROLE, *complete(1)]
            return [ROLE, frame(dict(tool_calls=[dict(index=0, function=dict(name="example", arguments="{}"))])),
                    *complete(2, finish="tool_calls")]
        result, requests = self.run_cli(chunks, [[("merge", "first"), ("follow", "later")]])
        self.assertEqual(len(requests), 2)  # One warmup, one measured turn; no follow-up.
        self.assertEqual(len(result["records"]), 1)
        self.assertIsNone(result["records"][0]["check"])
        self.assertEqual(result["summary"]["tool"], 1)
        self.assertIsNone(result["summary"]["decode_tps"])

    def test_cli_no_measured_turns_has_no_rate(self):
        result, requests = self.run_cli([ROLE, content("OK"), *complete(1)], [])
        self.assertEqual(len(requests), 1)
        self.assertEqual(result["records"], [])
        self.assertIsNone(result["summary"]["decode_tps"])
        self.assertEqual(result["summary"]["wall_s"], 0)

    def test_cli_failure_and_truncation_do_not_send_follow_up(self):
        for finish, status, code in (("length", "truncated", None), ("content_filter", "failed", 2)):
            with self.subTest(finish=finish):
                def chunks(body):
                    if body["max_tokens"] == 1:
                        return [ROLE, *complete(1)]
                    return [ROLE, content("one"), content(" two"), *complete(4, finish=finish)]
                result, requests = self.run_cli(chunks, [[("merge", "first"), ("follow", "later")]], code)
                self.assertEqual(len(requests), 2)
                self.assertEqual(len(result["records"]), 1)
                self.assertEqual(result["records"][0]["status"], status)
                self.assertIsNone(result["records"][0]["check"])
                self.assertEqual(result["summary"][status], 1)
                self.assertEqual(result["summary"]["skipped"], 1)
                self.assertIsNone(result["summary"]["decode_tps"])
