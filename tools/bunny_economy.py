"""Lifetime economics for optional active search. All costs are wall-clock ms.

A task is one complete benchmark case (two requests for a dialogue).
Spend decisions see no holdouts. A retrospective never changes approval.
"""
from math import ceil


def cadence(report, observed):
    span = report.get("load_span") or report.get("policy", {}).get("tasks_per_load")
    if span:
        return dict(span=span, source="owner")
    if observed.get("loads", 0) >= 2:
        # One load may be shared by many requests. One cold session alone
        # gives no evidence that the owner regularly unloads.
        return dict(span=max(1., observed["requests_per_load"]/2), source="observed")
    return dict(span=None, source="resident")


def projection(horizon, span, saved, extra_load, cost):
    """Compare against staying on the baseline over the same future sessions."""
    result = dict(saved_ms=saved, extra_load_ms=extra_load, cost_ms=cost)
    if span:
        per_task = saved - extra_load/span
        result["net_per_task_ms"] = per_task
        if per_task > 0:
            result["payback_loads"] = max(1, ceil(cost/(span*per_task)))
    elif saved > 0:
        result["payback_tasks"] = max(1, ceil((cost+extra_load)/saved))
    if horizon:
        n = ceil(horizon/span) if span else 1
        result.update(horizon=horizon, loads=n, net_ms=horizon*saved - n*extra_load - cost)
    return result


def screening(report, saved, extra_load, cost=0):
    """Price a selection run under this trial's usage, even for a screening-only budget."""
    span = report.get("economy", {}).get("span") or cadence(report, {})["span"]
    return projection(report.get("horizon"), span, saved, extra_load, cost)


def begin(report, observed):
    """Preflight before the probe or any model load. No dependency on candidate scores."""
    if report.get("search") != "active" or report["max_runs"] < 6:
        return
    report["economy"] = dict(**cadence(report, observed), stages=[])
    if observed.get("mean_load_ms") and observed.get("mean_request_ms"):
        price(report, "daily", 2*observed["mean_request_ms"], observed["mean_load_ms"])


def quote(task, startup, loads=4):
    full = loads*startup + 6*task
    return dict(task_ms=task, startup_ms=startup, trial_ms=full,
                tasks_at_ten_percent=ceil((full-.3*task)/(.1*task)))


def price(report, stage, task, startup):
    """One challenger, three tasks. Quote the saving needed to pay for both sides.

    With equal startups, H*t*g = loads*l + (6 - 3*g)*t. To stop early,
    give the challenger free loads AND free answers instead. Charge only the
    remaining baseline work. This deliberately favours exploration.
    """
    eco = report.get("economy")
    if not eco or task <= 0:
        return
    paired = report.get("reuse")
    loads = 4 if paired else 6
    row = dict(stage=stage, **quote(task, startup, loads))
    eco["stages"].append(row)
    if h := report.get("horizon"):
        n = ceil(h/eco["span"]) if eco["span"] else 1
        paid = int(stage == "anchor")
        remaining = (loads//2-paid)*startup + (3-paid)*task
        ceiling = h*task + n*startup
        row.update(min_saving=row["trial_ms"]/((h+3)*task), remaining_base_ms=remaining, ceiling_ms=ceiling)
        if ceiling <= remaining:
            report["stop_reason"] = "short_horizon"
            eco["deferred"] = stage


def screen(report, anchor, winner):
    """Pay only for remaining validation. Sunk costs must not stop a useful run."""
    eco = report.get("economy")
    if not eco:
        return True
    hot = anchor["stats"]["total_ms"]
    saved = hot - winner["stats"]["total_ms"]
    startup = 1000*anchor["startup_s"]
    extra = 1000*winner["startup_s"] - startup
    # The last selected service can serve the first holdout. Both middle
    # controls share one process. Do not budget for optional rechecks here.
    adjacent = report.get("reuse") and report["runs"][-1]["profile"] == winner["profile"]
    load_cost = (1 if report.get("reuse") else 2)*startup + (1 if adjacent else 2)*(startup+extra)
    cost = load_cost + 2*(2*hot - saved)
    h = report.get("horizon")
    row = projection(h, eco["span"], saved, extra, cost)
    eco["stages"].append(dict(stage="screen", **row))
    if h:
        # Leave room for a one-margin timing error on BOTH hot and cold estimates.
        headroom = .03*(h*hot + row["loads"]*startup)
        row["optimistic_ms"] = row["net_ms"] + headroom
        if row["optimistic_ms"] <= 0:
            report["stop_reason"] = "unprofitable_validation"
            eco["deferred"] = "screen"
            return False
    return True


def settle(report, holdouts):
    """Report actual calibration time, never a forecast of unpaid validation."""
    eco = report.get("economy")
    if not eco or not holdouts or holdouts["failed_pairs"]:
        return
    a, b = holdouts["baseline"], holdouts["candidate"]
    extra = (b["startup_ms"] - a["startup_ms"]) / holdouts["tasks"]
    eco["realized"] = projection(report.get("horizon"), eco["span"], holdouts["mean_saved_ms"],
                                 extra, 1000 * report["elapsed"])


def adoption(report, pairs, horizon, span):
    """Price a qualified recipe from equally weighted holdouts, including fixed proposals."""
    horizon = horizon or report.get("horizon")
    span = span or report.get("economy", {}).get("span") or cadence(report, {})["span"]
    cases = [dict(case=i, saved_ms=a["task_ms"] - b["task_ms"],
                  extra_load_ms=b["startup_ms"] - a["startup_ms"])
             for i, (a, b) in enumerate(pairs, 1)]
    saved = sum(c["saved_ms"] for c in cases) / len(cases)
    extra = sum(c["extra_load_ms"] for c in cases) / len(cases)
    result = projection(horizon, span, saved, extra, 1000 * report["elapsed"])
    # A full load must cover its own overhead on both tasks. A short final
    # load still counts in the finite-horizon estimate below.
    minimum = None
    if all(c["saved_ms"] > 0 for c in cases):
        minimum = max(1, ceil(max(c["extra_load_ms"] / c["saved_ms"] for c in cases)))
    result.update(span=span, cases=cases, min_span=minimum)
    if horizon:
        for c in cases:
            c["direct_ms"] = horizon * c["saved_ms"] - result["loads"] * c["extra_load_ms"]
        result["direct_ms"] = horizon * saved - result["loads"] * extra
        if result["direct_ms"] <= 0:
            result["advice"] = "keep_baseline"
        elif any(c["direct_ms"] <= 0 for c in cases):
            result["advice"] = "varies_by_task"
        elif result["net_ms"] < 0:
            result["advice"] = "use_existing"
        else:
            result["advice"] = "pays_back"
    return result
