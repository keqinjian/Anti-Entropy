"""Portable service preferences and local scheduling. No engine flags or release authority."""
import json
import math

if __package__:
    from . import bunny_placement as memory
else:
    import bunny_placement as memory


FORMAT = "bunny-policy-v1"
MAX_BYTES = 4096
MAX_TASKS = 1_000_000


def read(path, profiles, goals, workflow_names=()):
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("duplicate policy field")
        return data

    with path.open("rb") as source:
        raw = source.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("policy exceeds 4096 bytes")
    try:
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)
    except RecursionError:
        raise ValueError("nested policy objects are not supported") from None
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"expected {FORMAT}")
    if data.keys() - {"format", "profiles", "goal", "tasks_per_load", "resident_experts", "workflow_first_ms"}:
        raise ValueError("unknown policy field")
    if "profiles" in data:
        names = data["profiles"]
        if (not isinstance(names, list) or not names or not all(name in profiles for name in names)
                or len(names) != len(set(names))):
            raise ValueError("use distinct registered service profiles")
    if "goal" in data and data["goal"] not in goals:
        raise ValueError("unsupported policy goal for this mode")
    if type(data.get("resident_experts", False)) is not bool:
        raise ValueError("resident_experts must be boolean")
    count = data.get("tasks_per_load", 1)
    if type(count) is not int or not 1 <= count <= MAX_TASKS:
        raise ValueError("tasks_per_load must be a positive integer up to 1000000")
    if "workflow_first_ms" in data:
        limits = data["workflow_first_ms"]
        if (not isinstance(limits, dict) or not limits or limits.keys() - set(workflow_names)
                or any(type(x) is not int or not 0 < x < 2**31 for x in limits.values())):
            raise ValueError("workflow_first_ms needs --workflow request names and positive integer milliseconds")
    return data


def costs(base, candidate, tasks):
    """Report hot vs cold separately. No extrapolated time counts as measured."""
    a, b = (row["stats"]["total_ms"] for row in (base, candidate))
    x, y = (1000 * row["startup_s"] for row in (base, candidate))
    result = dict(hot_saved_ms=a-b, extra_startup_ms=y-x, cold_ratio=(x+a)/(y+b),
                  break_even_tasks=max(1, math.ceil((y-x)/(a-b))) if a > b else None)
    if tasks:
        result.update(tasks_per_load=tasks, amortized_ratio=(x+tasks*a)/(y+tasks*b))
    return result


def placement(plan):
    return dict(resident_layers=plan.get("resident_expert_layers"),
                expert_h2d_limit=plan.get("max_expert_h2d_per_step", 0),
                ssd_bytes=plan.get("ssd_backing_bytes", 0),
                helper_minimum=plan.get("prefill_helper", {}).get("minimum_tokens"),
                window=plan["prefill_window"])


def resident(plan):
    return memory.resident(plan)


def workflow_sample(row, limits):
    """Only executed requests and observed handoffs. A plan isn't a transfer."""
    steps = row["workflow"]["steps"]
    return dict(cold_tokens={n: t["new_tokens"] for n, t in steps.items() if not t["cached_tokens"]},
                first_ms={n: t["first_ms"] for n, t in steps.items()},
                missed=sorted(n for n in limits if steps[n]["first_ms"] > limits[n]),
                review_overlap_ms={n: t["review_overlap_ms"] for n, t in steps.items() if "review_overlap_ms" in t},
                scheduler_ms={n: t["scheduler_ms"] for n, t in steps.items() if "scheduler_ms" in t},
                handoff_bytes={n: t["handoff_bytes"] for n, t in steps.items() if t.get("handoff_bytes")})


def first_budget(row, limits):
    """The largest fraction of a per-request budget determines the worst wait."""
    steps = row["workflow"]["steps"]
    actual = {name: steps[name]["first_ms"] for name in limits}
    return dict(actual_ms=actual, missed=sorted(name for name in limits if actual[name] > limits[name]),
                worst_fraction=max(actual[name]/limit for name, limit in limits.items()))


def workflow_coverage(info, baseline, prior, targets, goal):
    """Predict which user-visible waits could involve this helper."""
    eligible = sorted(n for n, count in baseline["cold_tokens"].items() if count >= info["helper_minimum"])
    info["workflow_eligible"] = eligible
    if prior:
        actual = prior["handoff_bytes"]
        info["history_handoffs"] = sorted(actual)
        eligible = [n for n in eligible if n in actual]
    # First try to address the baseline's missed deadlines. A cold read that
    # already meets its target cannot substitute for a late overlapping one.
    relevant = baseline["missed"] or targets or ({"review"} if goal == "ttft" else eligible)
    covered = info["workflow_targeted"] = [n for n in eligible if n in relevant]
    waits = [baseline["first_ms"][n]/targets.get(n, 1) for n in covered]
    return max(waits, default=0) if targets else sum(waits)


def order(report, fresh=None, *, explicit=False):
    """Rank only admitted plans. No holdout data is read here."""
    base = report["baseline"]["profile"]
    policy = report.get("policy", {})
    previous = report.get("history", {}).get("screening", {})
    samples = report.get("history", {}).get("workflow", {})
    targets = policy.get("workflow_first_ms", {})
    # Use the new baseline once it is available. Never consult a holdout.
    baseline = next((workflow_sample(r, targets) for r in report["runs"]
                     if r["case"] == 0 and r["profile"] == base and "workflow" in r), samples.get(base))
    context = report["scope"].get("limits", {}).get("context")
    reasons, scores = {}, {}
    for name, plan in report["plans"].items():
        if name == base:
            continue
        info = placement(plan)
        budget = memory.allocation(report["plans"][base], plan)
        if budget:
            limits = report["scope"].get("limits", {})
            if "vram_mib" in limits:
                caps = (limits["vram_mib"], limits.get("helper_vram_mib", 0))
                budget["grant_remaining_bytes"] = [(caps[s["gpu"]] << 20) - s["bytes"] for s in plan["stages"]]
            info["allocation"] = budget
        reasons[name] = info
        minimum = info["helper_minimum"]
        if minimum and not explicit and ((fresh is not None and fresh < minimum) or
                                         (context and context <= minimum)):
            info["skip"] = "below_helper_minimum"
            continue
        # Avoid trading away expert residency for a larger window on small GPUs.
        # Explicit --candidate order always takes precedence over heuristics.
        prior = previous.get(name)
        if prior is not None:
            info["prior_score"] = prior
        timing = report.get("history", {}).get("timing", {}).get(name)
        if timing:
            info["prior_timing"] = timing
        prefer_helper = (minimum and fresh is not None and fresh >= minimum and
                         policy.get("tasks_per_load") != 1 and report["goal"] != "decode")
        coverage = 0
        if minimum and baseline:
            coverage = workflow_coverage(info, baseline, samples.get(name), targets, report["goal"])
            prefer_helper = coverage > 0 and (prefer_helper or bool(baseline["missed"]))
            if info.get("history_handoffs") == []:
                prior = 0.  # Don't infer a helper advantage from a primary-only execution.
        # Keep the operator's order. In automatic previews prefer a genuine
        # residency crossover, then the least disruptive KV representation.
        joint = ()
        if budget and report.get("search") == "active":
            joint = (-budget["residency_change"], budget["kv_risk"] or 0, budget["kv_i8_layers"], budget["kv_fp16_layers"],
                     budget["expert_gap_bytes"], -budget["projection_delta_bytes"])
        scores[name] = () if explicit else (
            prior is not None and prior <= 1,
            bool(timing and timing["deprioritize"]),
            -(prior or 0), *joint, info["ssd_bytes"], info["expert_h2d_limit"], -(info["resident_layers"] or 0),
            not prefer_helper, -coverage if prefer_helper else 0, bool(baseline and minimum),
        )
    report["selection"] = dict(fresh_tokens=fresh, profiles=reasons)
    if baseline:
        report["selection"]["workflow_baseline"] = baseline
    ranked = sorted(scores, key=scores.get)
    if not explicit and len(ranked) > 2:
        choices = ((p, reasons[p].get("allocation")) for p in ranked[1:])
        paired = memory.complement(report, reasons[ranked[0]].get("allocation"), choices)
        if paired:
            ranked.remove(paired)
            ranked.insert(1, paired)
    return ranked


def forecast(report, pending):
    """Seconds for complete process lifetimes, including loading and teardown."""
    known = dict(report.get("history", {}).get("seconds", {}))
    for row in report["runs"]:
        p = row["profile"]
        known[p] = max(known.get(p, 0), row["seconds"])
    if not known:
        return None
    slowest = max(known.values())
    return round(1.1 * sum(known.get(p, slowest) for p in pending), 3)


def batch_forecast(report, profiles, previous):
    seconds = forecast(report, profiles)
    if report.get("reuse"):
        startup = {r["profile"]:r["startup_s"] for r in report["runs"] if not r.get("reused")}
        for p in profiles:
            if previous == p:
                seconds -= 1.1 * startup[p]
            previous = p
    return seconds


def schedule(report, fresh, *, explicit, available):
    """Keep an independent pair of unseen tasks available for one challenger."""
    selection = {**report, "runs": [r for r in report["runs"] if r["case"] == 0]}
    base = report["baseline"]["profile"]
    ranked = order(report, fresh, explicit=explicit)
    validate = report["max_runs"] >= 6
    limit = report["max_runs"] - (4 if validate else 0)
    if report.get("paired_check"):
        limit -= 4 if report["max_runs"] >= 12 else 2 if report["max_runs"] >= 8 else 0
    source = report.get("split_source")
    reserved = "history" not in report and (base == source or source in ranked)
    if source:
        first = report.get("proposal", {}).get("profile", source)
        if first in ranked:
            ranked.remove(first)
            ranked.insert(0, first)
    # Give a real placement comparison priority over two variants of the same topology.
    if "workflow" in report and not explicit and limit - int(reserved) >= 3:
        primary = ("primary", "primary-cache")
        options = [base, *ranked]
        single = next((p for p in options if p in primary), None)
        helper = next((p for p in options if "prefill_helper" in report["plans"][p]), None)
        if single and helper:
            ranked.sort(key=lambda p: p not in (single, helper))
    order_now = [base, *ranked][:limit - int(reserved)]

    # Use both the rerun and its two holdout pairs for a conservative estimate.
    def estimate():
        nominees = order_now[1:] + ([None] if reserved else [])
        if not nominees:
            return None
        pending = [base, *nominees]
        if validate:
            slow = max(nominees, key=lambda p: forecast(selection, [p]) or 0)
            pending.extend((slow, base, base, slow))
        estimate_s = forecast(selection, pending)
        if estimate_s and validate and report.get("reuse") and selection["runs"]:
            # Adjacent controls always share a process. Only count the
            # challenger saving when there is just one possible winner.
            startup = selection["runs"][0].get("startup_s", 0)
            estimate_s -= 1.1 * startup * (1 + (len(nominees) == 1))
        return estimate_s

    seconds = estimate()
    while seconds and seconds > available and len(order_now) > 2:
        report["selection"]["profiles"][order_now.pop()]["skip"] = "time_budget"
        seconds = estimate()
    report["screening_order"] = order_now
    report["selection"].update(estimated_seconds=seconds,
                               fits_time_budget=seconds <= available if seconds is not None else None)
    return order_now
