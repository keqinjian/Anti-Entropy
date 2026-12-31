"""Measure expert movement over three-turn reviews or a simultaneous cold burst."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier
import time

if __package__:
    from . import bunny_service as service, workflow_bench as workflow
else:
    import bunny_service as service, workflow_bench as workflow


def reviews(revision, count, chars=6600):
    files = ("execution/expert_panels.hpp", "model/container.cpp", "flash/slots.hpp",
             "codec/residency.hpp", "execution/qwen_workspace.hpp", "execution/draft_policy.hpp")
    texts = [workflow.source("src/" + name, revision) for name in files[:count + 1]]
    for a, b, length in zip(texts, texts[1:], (340, 1830, 3200, 7260, 1350)):
        yield [f"请审查这段代码，给我一句话的总结（最多40字）。\n{a[:chars]}",
               f"下面这个模块的职责有什么不同？列出一点重要区别，最多40字。\n{b[:length]}",
               f"针对第二段提一个容易遗漏的边界测试。写一句。\n{b[900:1845]}"]


def totals(rows):
    def total(key):
        return sum(t.get(key, 0) for t in rows)
    return dict(requests=len(rows), new_tokens=total("input_tokens") - total("cached_tokens"),
                output_tokens=total("output_tokens"), prompt_ms=total("prompt_ms"),
                decode_ms=total("decode_ms"), total_ms=total("total_ms"),
                **{key: total(key) for key in ("expert_h2d_bytes", "expert_prefill_bytes", "expert_cpu_wire_bytes",
                                              "expert_host_hit_bytes", "expert_cpu_rows", "expert_cpu_single")})


def burst(client, cases, limit):
    ready = Barrier(len(cases))
    origin = time.perf_counter()

    def submit(i):
        body = dict(messages=[workflow.user(cases[i][0])], max_tokens=limit, stream=True,
                    reasoning_effort="off", stream_options={"include_usage": True})
        times = []
        ready.wait()
        stream, _ = workflow.capture(client, origin, f"x{i}", body, content_times=times)
        # Frames can combine several tokens or contain only whitespace.
        stream["content_gaps_ms"] = [workflow.ms(b-a) for a, b in zip(times, times[1:])]
        return stream

    with ThreadPoolExecutor(len(cases)) as pool:
        streams = {r["name"]: r for r in pool.map(submit, range(len(cases)))}
    _, drained, balanced = workflow.ledger_check(client, streams)
    if not drained or not balanced:
        raise service.Incomplete("concurrent reviews did not reconcile")
    rows = []
    for name, stream in streams.items():
        if stream.get("error") or stream["first_ms"] is None or stream["finish"] not in ("length", "stop"):
            raise service.Incomplete(f"{name}: incomplete stream")
        engine = stream["engine"]
        # Both timestamps use the server clock. The first emit immediately
        # follows sampling, so subtract model latency to estimate entry
        # into prefill without client-side buffering or network jitter.
        admitted = engine["end_at_ms"] - engine["total_ms"] + engine["queue_ms"]
        prefill = engine["first_at_ms"] - engine["model_first_ms"]
        fields = ("input_tokens", "cached_tokens", "output_tokens", "reason", "prompt_ms", "decode_ms",
                  "expert_demand_bytes", "decode_warmup_steps", "decode_warmup_bytes", "decode_warmup_ms")
        rows.append(dict(case=name, index=0, answer=stream["output_sha256"], **service.counters(engine),
                         admitted_at_ms=admitted, estimated_prefill_at_ms=prefill,
                         **{k: engine[k] for k in fields},
                         **{k: stream[k] for k in ("start_ms", "first_ms", "end_ms", "total_ms",
                                                   "max_gap_ms", "p95_gap_ms", "content_gaps_ms")}))
    return rows


def span(rows):
    # Client intervals overlap. Use the last first token for burst prefill
    # and the last completed stream for throughput, both from the first send.
    start = min(r["start_ms"] for r in rows)
    first = max(r["start_ms"] + r["first_ms"] for r in rows) - start
    wall = max(r["end_ms"] for r in rows) - start
    new = sum(r["input_tokens"] - r["cached_tokens"] for r in rows)
    def skew(field):
        values = [r[field] for r in rows]
        return round(max(values) - min(values), 3)

    return dict(requests=len(rows), new_tokens=new, output_tokens=sum(r["output_tokens"] for r in rows),
                start_skew_ms=skew("start_ms"), admission_skew_ms=skew("admitted_at_ms"),
                estimated_prefill_skew_ms=skew("estimated_prefill_at_ms"), all_first_ms=first, total_ms=wall,
                max_gap_ms=max(r["max_gap_ms"] or 0 for r in rows), input_per_s_to_first=1000*new/first,
                **service.activity(rows))


def run(args):
    cases = list(reviews(args.source_rev, args.reviews, args.burst_chars or 6600))
    rows = []
    with service.launch(args) as client:
        if args.burst_chars:
            cases = [case[:1] for case in cases]
            rows = burst(client, cases, args.limit)
        else:
            for i, case in enumerate(cases):
                history = []
                for j, text in enumerate(case):
                    history.append(workflow.user(text))
                    turn = service.read_turn(client, history, args.limit, "follow" if j else "fresh")
                    rows.append(dict(turn, case=f"x{i}", index=j))
    signature = [[t[k] for k in ("input_tokens", "cached_tokens", "output_tokens", "reason", "answer")]
                 for t in rows]
    summary = (dict(burst=span(rows)) if args.burst_chars else
               dict(all=totals(rows), follow=totals([t for t in rows if t["index"]])))
    report = dict(material=workflow.digest(cases), answers=workflow.digest(signature),
                  plan=client.plan, options=args.options, startup=client.startup, rows=rows, **summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for phase, metrics in summary.items():
        print(phase, metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--ae", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source-rev", help="Read the same project files for both engines")
    p.add_argument("--reviews", type=int, choices=range(1, 6), default=5)
    p.add_argument("--burst-chars", type=int, metavar="N",
                   help="Send only first turns concurrently, using N source characters per review")
    p.add_argument("--limit", type=int, default=512)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("options", nargs=argparse.REMAINDER, help="Pass engine flags after --")
    run(p.parse_args())
