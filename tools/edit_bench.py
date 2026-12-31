"""Compare HTTP source edits with open generation. Expected content never enters inference."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from local_service import launch, report_devices
import workflow_bench as wf


def cases(rev, multi_token=False):
    for name, path, before, after in (
        ("cpp", "examples/embed/main.cpp", "settings", "options"),
        ("python", "tools/local_service.py", "conn", "connection"),
    ):
        text = wf.source(path, rev).rstrip("\n")
        if name == "python":
            text = text[text.index("class LocalService:"):].split("\n\n@contextmanager")[0].rstrip()
        prompt = (f"请把下列程序中的标识符 {before} 全部改名为 {after}，除此以外每一个字符都保持不变，"
                  "包括所有缩进和空行。输出完整修改后源码，不要解释、Markdown 代码围栏或额外换行。\n\n" + text)
        yield name, prompt, re.sub(r"\b" + before + r"\b", after, text)
        if multi_token:
            # Changing the identifier width can shift every later BPE boundary.
            expanded = "inference_options" if name == "cpp" else "transport_channel"
            instruction = prompt.split("\n\n", 1)[0].replace(after, expanded)
            yield name + "_expand", instruction + "\n\n" + text, re.sub(r"\b" + before + r"\b", expanded, text)
    # Same fresh generation control as the end-to-end serving benchmark.
    review = wf.fixtures(31, rev, inline_ci=True)
    yield "review", review[1], review


def benchmark(args):
    report = dict(format="ae.edit.v1", source_rev=args.source_rev, options=args.options, runs=[])
    report["binary_sha256"] = hashlib.sha256(args.ae.read_bytes()).hexdigest()
    with launch(args) as s:
        report.update(plan=s.plan, startup_s=s.startup)
        for name, text, expected in cases(args.source_rev, args.multi_token):
            payload = dict(messages=[wf.user(text)], max_tokens=1792, stream=True, reasoning_effort="off",
                           stream_options=dict(include_usage=True))
            row, msg = wf.capture(s, time.perf_counter(), name, payload)
            if "error" in row:
                raise RuntimeError(row["error"])
            stats = next(r for r in s.call("requests")["recent"] if r["id"] == row["id"])
            if (stats["cached_tokens"] or stats["input_tokens"] != row["usage"]["prompt_tokens"] or
                    stats["output_tokens"] != row["usage"]["completion_tokens"]):
                raise RuntimeError("unexpected prefix hit or usage mismatch")
            content = msg["content"]
            if name == "review":
                passed = wf.grade("review", msg, row["finish"], expected)
            else:
                passed = row["finish"] == "stop" and content == expected
            row.update(ok=passed, engine=stats, payload=wf.digest(payload),
                       answer_sha256=hashlib.sha256(content.encode()).hexdigest())
            report["runs"].append(row)
            print(name, passed, row["finish"], row["answer_sha256"][:10],
                  stats["input_tokens"], stats["output_tokens"],
                  "decode %.1f t/s, first %.1f ms, total %.1f ms" %
                  (stats["decode_tps"], row["first_ms"], row["total_ms"]),
                  f"lookup {stats['lookup_accepted']}/{stats['lookup_proposed']}", flush=True)
    report["devices"] = report_devices(args.ae, s.plan)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return all(r["ok"] for r in report["runs"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--ae", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source-rev")
    p.add_argument("--multi-token", action="store_true", help="also test variable-length identifier substitutions")
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("options", nargs=argparse.REMAINDER)
    args = p.parse_args()
    args.options += ["--no-prefix-cache", "--seed", "1", "--temperature", "0", "--max-tokens", "1792"]
    raise SystemExit(0 if benchmark(args) else 2)
