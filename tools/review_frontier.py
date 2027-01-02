"""Find the lowest measured setup + N * batch time under interactive latency limits.

Each input is a review_batch.py record of the same workload. N counts independent
waves on a warm service. No model starts, policy changes, or speed extrapolation
to unseen hardware. Cache reuse *between* waves is deliberately excluded.
"""
import argparse
import json
import math
from pathlib import Path


def insertion_context(run):
    """Client-visible long answers at send time, and what the chosen replica saw later."""
    rows = run["requests"]
    short = run["summary"].get("short", {})
    result = {}
    for name in short:
        row = rows[name]
        engine = row.get("engine", {})
        target = engine.get("replica", 0)
        sent = row["start_ms"]
        visible = [r.get("engine", {}).get("replica", 0) for key, r in rows.items()
                   if key not in short and r.get("first_ms") is not None
                   and r["start_ms"] + r["first_ms"] <= sent < r["end_ms"]]
        result[name] = dict(replica=target, visible=len(visible), visible_here=visible.count(target),
                            decoding_here=engine.get("decoding_on_arrival"))
    return result


def sample(name, run):
    summary, requests = run["summary"], run["requests"]
    rows = list(requests.values())
    if not rows:
        raise ValueError(f"{name}: no observed requests to measure")
    plan = run["plan"]
    # Insertions follow the first answer. Their absolute launch time depends on
    # the engine. Match the trigger, not that measured timestamp.
    delay = summary.get("delay_after_first_ms")
    fixed = (plan["model_id"], plan.get("matmul", "strict"), run["context"], delay,
             summary.get("json_object", False) if delay is not None else None)
    short = summary.get("short", {})
    # On a failed mixed run, no visible review means the two insertion jobs
    # were never submitted. Other failed streams may lack the engine input
    # count used in scenario_sha256. Do not claim a full identity for either.
    # review_batch always schedules six review jobs and these two named
    # insertions in mixed mode; a partial insertion record cannot identify
    # the requested eight-lane workload.
    short_complete = (isinstance(short, dict) and short.keys() == {"config", "budget"}
                      and short.keys() <= requests.keys() and len(rows) == 8)
    signature = run.get("scenario_sha256")
    complete = ((delay is None or short_complete)
                and isinstance(signature, str) and bool(signature)
                and all(isinstance(r.get("engine"), dict)
                        and type(r["engine"].get("input_tokens")) is int
                        and r["engine"]["input_tokens"] >= 0 for r in rows))
    workload = (signature, tuple(requests),
                tuple(None if delay is not None and k in short else r["scheduled_ms"]
                      for k, r in requests.items())) if complete else None
    lead = min(rows, key=lambda r: r["start_ms"])
    origin = lead["start_ms"]
    wall = round(1000 * (max(r["end_ms"] for r in rows) - origin))
    bad = not (complete and summary["balanced"] and summary["drained"] and not summary["failed"]
               and summary["passed"] == len(rows) and all(r["ok"] for r in rows))
    measured = dict(
        label=name, binary=run["ae"]["sha256"][:16], valid=not bad,
        workload_identity_complete=complete,
        gpus=[d["gpu"] for d in run["devices"]],
        groups=[p["parallel"] for p in plan.get("replicas", [plan])],
        startup_us=round(run["startup_s"] * 1_000_000), wave_us=wall,
        first_request_ms=round(lead["end_ms"] - origin, 2),
        max_ttft_ms=summary["max_ttft_ms"], max_gap_ms=summary["max_gap_ms"],
        max_p95_ms=summary["max_p95_ms"], qualified_tps=summary["qualified_tps"],
        qualified_tokens=summary["qualified_tokens"],
        max_slip_ms=round(max(abs(r["start_ms"] - r["scheduled_ms"]) for r in rows), 2),
    )
    if delay is not None:
        measured["insertion"] = insertion_context(run) if complete else {}
    return (fixed, workload), measured


def envelope(samples):
    """Integer intervals where a measured plan minimizes total time, ties included."""
    spans = []
    for trial in samples:
        lo, hi = 1, None
        for other in samples:
            # N * (trial.wall - other.wall) <= other.setup - trial.setup
            slope = trial["wave_us"] - other["wave_us"]
            room = other["startup_us"] - trial["startup_us"]
            if slope > 0:
                hi = room // slope if hi is None else min(hi, room // slope)
            elif slope < 0:
                lo = max(lo, -(room // -slope))
            elif room < 0:
                hi = 0
        if hi is None or lo <= hi:
            spans.append(dict(label=trial["label"], first=lo, last=hi))
    return sorted(spans, key=lambda x: x["first"])


def compare(records, limits):
    rows = []
    fixed = workload = None
    for key, bound in limits.items():
        if bound is not None and (type(bound) not in (int, float) or
                                  not math.isfinite(bound) or bound < 0):
            raise ValueError(f"{key}: expected a finite nonnegative limit")
    for name, record in records:
        (scope, identity), point = sample(name, record)
        if ((fixed is not None and fixed != scope) or
                (workload is not None and identity is not None and workload != identity)):
            raise ValueError(f"{name}: model, precision, context, tasks or arrival policy changed")
        fixed = scope
        # An incomplete input signature never qualifies or replaces the
        # reference for other records. Complete failed records still have
        # their full input identity checked just like successful records.
        if identity is not None:
            workload = identity
        point["excluded"] = [] if point["valid"] else ["incomplete_or_failed"]
        for key, bound in limits.items():
            value = len(point["gpus"]) if key == "gpu_count" else point[key]
            if bound is not None and (type(value) not in (int, float) or
                                      not math.isfinite(value) or value < 0 or value > bound):
                point["excluded"].append(key)
        rows.append(point)
    return dict(limits=limits, samples=rows, waves=envelope([p for p in rows if not p["excluded"]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("specimens", nargs="+", type=Path)
    for item in ("max_ttft_ms", "first_request_ms", "max_p95_ms", "max_gap_ms", "gpu_count"):
        parser.add_argument("--" + item.replace("_", "-"), type=float)
    parser.add_argument("--max-slip-ms", type=float, default=50)
    limits = vars(parser.parse_args())
    runs = [(str(p), json.loads(p.read_text(encoding="utf-8-sig"))) for p in limits.pop("specimens")]
    result = compare(runs, limits)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["waves"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
