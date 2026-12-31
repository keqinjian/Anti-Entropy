"""Offline task costs. Compare completed trials or two serial prefill_workloads reports.

Only client task_ms measures end-to-end time. Request counters can overlap.
The two-plan oracle sees each task's winner in advance and switches for free.
It bounds *additional* routing opportunity on this sample, never release eligibility.
"""
import argparse
import json
from math import ceil
from pathlib import Path

if __package__:
    from .bunny_economy import adoption
    from .bunny_service import activity, issues
    from .verification_work import verification_work
else:
    from bunny_economy import adoption
    from bunny_service import activity, issues
    from verification_work import verification_work


def ledger(row):
    steps = row.get("turns") or list((row.get("workflow") or row.get("session", {})).get("steps", {}).values())
    counters = row.get("activity") or (activity(steps) if steps else {})
    stats = row["stats"]
    entry = dict(case=row["case"], profile=row["profile"], ok=not issues(row),
                 task_ms=stats.get("total_ms"), first_ms=stats.get("ttft_ms"))
    if "repeat" in row:
        entry["repeat"] = row["repeat"]
    if "startup_s" in row:
        entry["startup_ms"] = 1000 * row["startup_s"]
        entry["reused"] = row.get("reused", False)
    by_depth = {}
    for step in steps:
        for sample in step.get("draft_cost", ()):
            depth = sample["depth"]
            bucket = by_depth.setdefault(depth, dict(depth=depth))
            for key in ("batches", "verified", "accepted", "elapsed_ms", "skipped"):
                bucket[key] = bucket.get(key, 0) + sample[key]
    if by_depth:
        entry["draft_cost"] = [by_depth[d] for d in sorted(by_depth)]
    if row.get("history", {}).get("shortfall_tokens"):
        entry["history"] = row["history"]
    # One verified batch per participating request, not per GPU launch.
    work = row.get("verification") or verification_work(steps)
    if work:
        entry.update({k: work[k] for k in ("rows", "batches", "rejected", "decode_tokens") if k in work})
    else:
        for key, label in (("verified_rows", "rows"), ("verified_batches", "batches")):
            if key in counters:
                entry[label] = counters[key]
    for k in ("prompt_ms", "decode_ms"):
        if steps and all(s.get(k) is not None for s in steps):
            entry[k] = sum(s[k] for s in steps)
    for k in ("queue_ms", "scheduler_ms", "handoff_ms", "expert_prefill_bytes", "expert_h2d_bytes",
              "kv_evicted_tokens"):
        if k in counters:
            entry[k] = counters[k]
    if "expert_h2d_bytes" in counters and "expert_prefill_bytes" in counters:
        entry["expert_decode_bytes"] = counters["expert_h2d_bytes"] - counters["expert_prefill_bytes"]
    if "prompt_ms" in entry and "decode_ms" in entry:
        entry["longer_request_phase"] = "prefill" if entry["prompt_ms"] > entry["decode_ms"] else "decode"
    if n := entry.get("decode_tokens"):
        for key in ("rows", "batches", "decode_ms"):
            if key in entry:
                entry[key + "_per_step"] = entry[key] / n
    return entry


def matched(a, b):
    return (all(a.get(k) is not None and a[k] == b.get(k) for k in ("input", "output")) and
            all(a["stats"].get(k) is not None and a["stats"][k] == b["stats"].get(k)
                for k in ("sampled_tokens", "finish")))


COST_FIELDS = ("task_ms", "prompt_ms", "decode_ms", "decode_tokens", "batches", "rows", "rejected",
               "startup_ms", "expert_decode_bytes")


def task_pair(first, repeat):
    """Average elapsed costs within a task so a repeated task still gets one vote."""
    if not repeat:
        return first
    return [dict(ok=a["ok"] and b["ok"], **{k: (a[k] + b[k]) / 2 for k in COST_FIELDS if k in a and k in b})
            for a, b in zip(first, repeat)]


def opportunity(pairs, elapsed, tasks, probe_ms):
    """Equal task weights. Do not add already sunk calibration cost to the next probe."""
    def totals(entries):
        return {key: sum(e[key] for e in entries) for key in COST_FIELDS if all(key in e for e in entries)}

    n = len(pairs)
    a, b = map(totals, zip(*pairs))
    best = min(a["task_ms"], b["task_ms"])
    oracle = sum(min(x["task_ms"], y["task_ms"]) for x, y in pairs)
    extra = best - oracle
    gain = (a["task_ms"] - b["task_ms"]) / n
    result = dict(tasks=n, baseline=a, candidate=b, mean_saved_ms=gain,
                  best_static_ms=best, free_switch_ms=oracle, routing_headroom_ms=extra,
                  failed_pairs=sum(not (x["ok"] and y["ok"]) for x, y in pairs))
    if result["failed_pairs"]:
        return dict(result, signal="timing_only")
    result["signal"] = "stop_routing_search" if not extra else "measure_switch_cost"
    if elapsed and gain > 0:
        result["trial_payback_hot_tasks"] = ceil(elapsed / gain)
    if "startup_ms" in a and "startup_ms" in b:
        # Both initial placements are free. A change pays the measured startup
        # of the destination, without teardown, cache refill or misprediction.
        # Carry the best path ending in each placement, not a greedy switch.
        left, right = 0., 0.
        for x, y in pairs:
            left, right = (x["task_ms"] + min(left, right + x["startup_ms"]),
                           y["task_ms"] + min(right, left + y["startup_ms"]))
        result["reload_routing_headroom_ms"] = max(0., best - min(left, right))
        extra_load = (b["startup_ms"] - a["startup_ms"]) / n
        if gain > 0:
            result["startup_payback_tasks"] = max(1, ceil(extra_load / gain))
        if tasks:
            net = tasks * gain - extra_load
            result.update(tasks_per_load=tasks, estimated_saved_ms_per_load=net,
                          trial_payback_loads=ceil(elapsed / net) if elapsed and net > 0 else None)
    if probe_ms:
        # Reference only: the fastest measured process, not a cost floor.
        result["one_run_reference_ms"] = probe_ms
        result["routing_probe_payback_tasks"] = ceil(n * probe_ms / extra) if extra else None
    return result


def report_cost(report, *, horizon=None, load_span=None):
    """Report measured costs and project usage only after independent review."""
    rows = report["runs"]
    costs = [ledger(r) for r in rows]
    base = report["baseline"]["profile"]
    anchor = {(r["case"], r.get("repeat", 0)): (r, e) for r, e in zip(rows, costs) if r["profile"] == base}
    elapsed = 1000 * report["elapsed"] if "elapsed" in report else None
    result = dict(elapsed_ms=elapsed, runs=costs)
    if rows and all("startup_s" in r for r in rows):
        result["launches"] = sum(not r.get("reused") for r in rows)
        result["load_ms"] = sum(r["startup_s"] for r in rows if not r.get("reused")) * 1000
    decision = report.get("decision", {})
    winner = decision.get("challenger")
    required = {(1, 0), (2, 0)} | {(i, 1) for i in decision.get("paired_check", {}).get("cases", ())}
    pairs = {}
    for r, e in zip(rows, costs):
        i, repeat = r["case"], r.get("repeat", 0)
        if r["profile"] == base or (i, repeat) not in anchor or (i, 0) not in anchor:
            continue
        a, x = anchor[i, repeat]
        e["matched"] = matched(a, r) and (not repeat or matched(anchor[i, 0][0], a))
        if not e["matched"] or not x["task_ms"] or not e["task_ms"]:
            continue
        e["saved_ms"] = x["task_ms"] - e["task_ms"]
        if r["profile"] == winner and i in (1, 2):
            pairs[i, repeat] = x, e
    # Screening picks a challenger; only independent material measures its value.
    if pairs.keys() == required and not report.get("aborted"):
        probe = min((r["seconds"] * 1000 for r in rows if r.get("seconds")), default=None)
        tasks = report.get("policy", {}).get("tasks_per_load")
        held = [task_pair(pairs[i, 0], pairs.get((i, 1))) for i in (1, 2)]
        summary = result["holdouts"] = opportunity(held, elapsed, tasks, probe)
        if (decision.get("status") == "eligible" and not summary["failed_pairs"]
                and elapsed is not None and all("startup_ms" in e for pair in held for e in pair)):
            summary["adoption"] = adoption(report, held, horizon, load_span)
    return result


def warm_comparison(base, candidate):
    """Diagnostic only. Exclude the cold request exactly as prefill_workloads does."""
    left, right = base["requests"], candidate["requests"]
    if (not base.get("weights") or base["weights"] != candidate.get("weights")
            or base["plan"]["matmul"] != candidate["plan"]["matmul"] or list(left) != list(right)):
        raise ValueError("different weights, arithmetic or task order")
    pairs = []
    for name in left:
        if name == "cold":
            continue
        a, b = left[name], right[name]
        if (not all(a[k] == b[k] for k in ("input_sha256", "new_tokens", "output_sha256", "finish"))
                or a["engine"]["output_tokens"] != b["engine"]["output_tokens"]):
            raise ValueError("warm inputs or answers differ")
        pairs.append([ledger(dict(case=len(pairs), profile=label, turns=[r["engine"]],
                                  stats=dict(total_ms=r["total_ms"]), failures=not r["ok"]))
                      for label, r in (("baseline", a), ("candidate", b))])
    if len(pairs) < 2:
        raise ValueError("need two or more paired tasks")
    return opportunity(pairs, None, None, None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    args = parser.parse_args()
    before = json.loads(args.baseline.read_bytes())
    result = warm_comparison(before, json.loads(args.candidate.read_bytes())) if args.candidate else report_cost(before)
    print(json.dumps(result, indent=2, allow_nan=False))
