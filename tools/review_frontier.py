"""Find the lowest measured setup + N * batch time under interactive latency limits.

Each input is a review_batch.py record of the same workload. N counts independent
waves on a warm service. No model starts, policy changes, or speed extrapolation
to unseen hardware. Cache reuse *between* waves is deliberately excluded.
"""
import argparse
import json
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
    plan = run["plan"]
    # Insertions follow the first answer. Their absolute launch time depends on
    # the engine. Match the trigger, not that measured timestamp.
    delay = summary.get("delay_after_first_ms")
    workload = (
        plan["model_id"], plan.get("matmul", "strict"), run["context"], run["scenario_sha256"],
        tuple(requests), delay,
        tuple(None if delay is not None and k in summary["short"] else r["scheduled_ms"]
              for k, r in requests.items()),
    )
    lead = min(rows, key=lambda r: r["start_ms"])
    origin = lead["start_ms"]
    wall = round(1000 * (max(r["end_ms"] for r in rows) - origin))
    bad = not (summary["balanced"] and summary["drained"] and not summary["failed"]
               and summary["passed"] == len(rows) and all(r["ok"] for r in rows))
    measured = dict(
        label=name, binary=run["ae"]["sha256"][:16], valid=not bad,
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
        measured["insertion"] = insertion_context(run)
    return workload, measured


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
    workload = None
    for name, record in records:
        identity, point = sample(name, record)
        if workload is not None and workload != identity:
            raise ValueError(f"{name}: model, precision, context, tasks or arrival policy changed")
        workload = identity
        point["excluded"] = [] if point["valid"] else ["incomplete_or_failed"]
        for key, bound in limits.items():
            value = len(point["gpus"]) if key == "gpu_count" else point[key]
            if bound is not None and value > bound:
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
