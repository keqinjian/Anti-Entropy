"""Replay the spec_compare workloads against a resident ae_stq JSONL process.

Replay diagnostics describe finish, format and content independently; legacy
checks and timing (including truncated rows) retain their original meaning.
"""
import argparse
import hashlib
import json
import math
import re
from itertools import zip_longest
from pathlib import Path
import subprocess

if __package__:
    from . import local_service
    from .spec_compare import EXPECTED, assess, scenarios
else:
    import local_service
    from spec_compare import EXPECTED, assess, scenarios


def run(proc, **request):
    proc.stdin.write(json.dumps(request).encode() + b"\n")
    proc.stdin.flush()
    reply = proc.stdout.readline()
    if not reply:
        raise RuntimeError(f"ae_stq exited with {proc.wait()}")
    row = json.loads(reply)
    if "error" in row:
        raise RuntimeError(row["error"])
    return row


def finish_status(row, limit):
    """Native stop excludes EOS from both ids and tokens."""
    n, ids, stop = row.get("tokens"), row.get("ids"), row.get("stop")
    if type(n) is not int or not 0 <= n <= limit or not isinstance(ids, list) or len(ids) != n:
        return "unknown"
    if stop is True and n < limit:
        return "stop"
    if stop is False and n == limit:
        return "length"
    return "unknown"


def strict_json_check(name, text):
    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key")
        return result

    def finite_number(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("nonfinite number")
        return number

    try:
        actual = json.loads(text, object_pairs_hook=unique_object, parse_float=finite_number, parse_constant=finite_number)
    except (ValueError, RecursionError):
        return None
    return "exact" if json.dumps(actual, sort_keys=True) == json.dumps(EXPECTED[name], sort_keys=True) else "wrong_values"


def answer_checks(name, text, check):
    """Keep the historical grade; separately diagnose format and assessable content."""
    if name in EXPECTED:
        if (content := strict_json_check(name, text)) is not None:
            return "bare_json", content, False
        # Only one complete, standalone fence, not a fragment or extra prose.
        fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)(?<=\n)```", text.strip(), re.S)
        if fenced and not any(line.lstrip().startswith("```") for line in fenced[1].splitlines()):
            content = strict_json_check(name, fenced[1])
            return ("fenced_json" if content is not None else "invalid_json"), content, True
        return "invalid_json", None, False
    if name in ("merge", "squares"):
        form, content = ("invalid_python", None) if check == "invalid_python" else ("python_syntax", check)
        return form, content, None
    return None, check, None


def replay(proc, suite, args):
    tasks = scenarios(suite)
    rows = []
    for task in tasks:
        history = []
        for name, prompt in task:
            history.append(dict(role="user", content=prompt))
            limit = 1024
            row = run(proc, messages=history, max_tokens=limit, draft=args.draft, reuse=args.reuse,
                      verify_rows=args.verify_rows, draft_backoff=args.draft_backoff, confidence=args.confidence,
                      variable=args.variable)
            text = row.pop("text")
            history.append(dict(role="assistant", content=text))
            finish = finish_status(row, limit)
            row.pop("ids")
            check = assess(name, text)
            form, content, fenced = answer_checks(name, text, check)
            row.update(name=name, check=check, sha=hashlib.sha256(text.encode()).hexdigest(),
                       max_tokens=limit, finish=finish, format_check=form, content_check=content, json_fenced=fenced)
            rows.append(row)
            print(name, round(row["ttft_ms"]), "ms", round(row["decode"], 1), "tok/s", row["finish"], row["check"],
                  row["format_check"], row["content_check"], flush=True)
    elapsed = sum(r["wall_ms"]-r["ttft_ms"] for r in rows)
    tokens = sum(max(0, r["tokens"]-1) for r in rows)
    summary = dict(decode_tps=1000*tokens/elapsed if elapsed else None, wall_s=sum(r["wall_ms"] for r in rows)/1000)
    print(suite, summary, flush=True)
    return dict(scenario=hashlib.sha256(json.dumps(tasks).encode()).hexdigest(), summary=summary, records=rows)


def schedule_check(row, width):
    # The scheduler's per-width counts record DFlash windows only; column
    # proposals are counted separately and are disabled by a forced width.
    counts = row["width_counts"]
    windows = row["windows"]
    if row["columns"] or sum(counts) != windows or windows != counts[width]:
        return "unexpected"
    if width and not windows:
        return "insufficient"
    if not width and windows:
        return "unexpected"
    return "match"


def prefix_check(proc, limit, sampled=False):
    """Compare identical sampler draws without reusing request state."""
    sampling = dict(temperature=0.65, top_k=20, top_p=0.9, seed=4721) if sampled else {}
    rows = []
    prompts = dict(task[0] for task in scenarios("all"))
    for name in ("merge", "rollback"):
        messages = [dict(role="user", content=prompts[name])]
        for width in (0, *range(2, 9)):
            request = dict(messages=messages, reuse=False, draft=bool(width), verify_rows=width,
                           draft_backoff="off", confidence=False, **sampling)
            if name == "merge":
                run(proc, max_tokens=16, **request)  # Capture each graph before timing it.
            row = run(proc, max_tokens=limit, **request)
            finish = finish_status(row, limit)
            ids = row.pop("ids")
            row.pop("text")
            if not width:
                reference = ids
            mismatch = next((i for i, (a, b) in enumerate(zip_longest(reference, ids)) if a != b), None)
            windows = row["windows"] + row["columns"]
            elapsed = row["target_ms"] / windows if windows else None
            row.update(name=name, width=width, finish=finish, max_tokens=limit,
                       first_divergence=mismatch, target_ms_per_window=elapsed,
                       schedule_check=schedule_check(row, width),
                       ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
            rows.append(row)
            print(name, width or "AR", len(ids), "tokens", "first_diff", mismatch,
                  "schedule", row["schedule_check"], "target_ms/window", round(elapsed, 3) if elapsed is not None else "-", flush=True)
    return dict(prefix_check=limit, records=rows, reuse=False, draft_backoff="off", confidence=False, sampling=sampling)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sampled", action="store_true", help="compare seeded top-k / top-p with --prefix-check")
    parser.add_argument("--draft", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--confidence", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--variable", action=argparse.BooleanOptionalAction, default=True,
                        help="adapt trial width beyond the 4/8 baseline")
    parser.add_argument("--draft-backoff", choices=("adaptive", "legacy", "off"), default="adaptive",
                        help="when to pause unprofitable draft windows")
    parser.add_argument("--chunk", type=int, default=1024, help="prefill rows per window")
    parser.add_argument("--prefix-check", type=int, metavar="TOKENS",
                        help="compare widths 2–8 with greedy decoding instead of running the suites")
    parser.add_argument("--verify-rows", type=int, choices=(0, *range(2, 9)), default=0,
                        help="DFlash2 target rows, 0 selects by measured cost")
    args = parser.parse_args()
    if args.sampled and not args.prefix_check:
        parser.error("--sampled requires --prefix-check")
    if args.prefix_check is not None and args.prefix_check < 16:
        parser.error("--prefix-check requires at least 16 tokens")
    local_service.check_benchmark_host()
    with subprocess.Popen([args.exe, args.model, str(args.chunk)], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        run(proc, prompt="OK", max_tokens=1)
        if args.prefix_check:
            result = prefix_check(proc, args.prefix_check, args.sampled)
        else:
            result = {s: replay(proc, s, args) for s in ("all", "review")}
            result.update(draft=args.draft, reuse=args.reuse, verify_rows=args.verify_rows,
                          draft_backoff=args.draft_backoff, confidence=args.confidence, variable=args.variable)
    result.update(model=args.model.name, timing="engine_ms", chunk=args.chunk)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    if args.prefix_check:
        failures = []
        if any(r["finish"] == "unknown" for r in result["records"]):
            failures.append("invalid termination evidence")
        if any(r["first_divergence"] is not None for r in result["records"]):
            failures.append("verification diverged")
        if any(r["schedule_check"] == "unexpected" for r in result["records"]):
            failures.append("unexpected verification schedule")
        if any(r["schedule_check"] == "insufficient" for r in result["records"]):
            failures.append("insufficient verification windows")
        if failures:
            raise SystemExit(f"{'; '.join(failures)}, see {args.out}")


if __name__ == "__main__":
    main()
