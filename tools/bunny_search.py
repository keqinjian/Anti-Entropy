"""Choose the next experiment. Only selection runs may update this model."""
from copy import copy
import json
import time

if __package__:
    from . import bunny_economy as economy, bunny_model as model, bunny_transfer as transfer
else:
    import bunny_economy as economy
    import bunny_model as model
    import bunny_transfer as transfer


def probe_path(ae):
    return ae.resolve().with_name("ae_calibrate" + ae.suffix)


def _matches(rows, scope):
    devices = [scope[k] for k in ("device", "helper") if k in scope]
    return (isinstance(rows, list) and len(rows) == len(devices) and
            all(isinstance(row, dict) and row.get("sm") == card["sm"] for row, card in zip(rows, devices)))


def _measure(session, report):
    a = session.a
    exe = probe_path(a.ae)
    limits = report["scope"]["limits"]
    cap = min(limits["vram_mib"], limits.get("helper_vram_mib", limits["vram_mib"]))
    mib = min(cap - 8, 128)
    if mib < 4 or not exe.is_file():
        raise ValueError("physical calibration needs ae_calibrate beside ae and 12 MiB of device budget")
    started = time.monotonic()
    command = [str(exe), str(mib), str(min(mib, a.pinned_mib, a.ram_mib))]
    base = report["plans"][report["baseline"]["profile"]]
    if base.get("expert_probe") and limits["cores"] >= 4 and a.ram_mib >= 128:
        command.extend([base["expert_probe"], str(limits["cores"])])
    rows = json.loads(session.invoke(command).stdout)
    if not _matches(rows, report["scope"]):
        raise ValueError("calibration device order differs from the plan")
    report.update(calibration=rows, calibration_source="probe", probe_ms=1000*(time.monotonic()-started))


def probe(session, report):
    if not getattr(session.a, "quick", False):
        return _measure(session, report)

    # Keep the owner's deadline for inference. Give this optional process at
    # most 10% of the remaining time and protect any measured trial forecast.
    started = time.monotonic()
    remaining = session.end - started
    forecast = report["selection"].get("estimated_seconds") or 0
    seconds = min(10, remaining * .1, remaining - forecast)
    if seconds < 2:
        report.update(calibration_source="fallback", calibration_reason="time_budget", probe_ms=0)
        return
    short = copy(session)
    short.end = started + seconds
    # The controller imports this module before defining BudgetEnd.
    if __package__:
        from .bunny import BudgetEnd
    else:
        from bunny import BudgetEnd
    try:
        return _measure(short, report)
    except BudgetEnd as exc:
        if str(exc) != "timeout" or time.monotonic() >= session.end:
            raise
        reason = "timeout"
    except (OSError, ValueError, RuntimeError):
        reason = "probe_failed"
    report.update(calibration_source="fallback", calibration_reason=reason,
                  probe_ms=1000*(time.monotonic()-started))


def features(report):
    """Decision fields suitable for a local UI or an external planner."""
    return {k: report[k] for k in ("search", "reuse", "calibration", "calibration_source",
                                   "calibration_reason", "probe_ms", "experiments",
                                   "stop_reason", "prior", "horizon", "paired_check", "paired_skip", "workload",
                                   "economy", "load_span") if k in report}


def prepare(report, args):
    report["search"] = "fixed" if args.proposal else args.search
    if report["search"] == "active" and hasattr(args, "calibration"):
        # Studio already checked device identity. Recheck CUDA order after
        # remapping and expose the same rows to workload prediction and rank.
        rows = args.calibration
        if rows and _matches(rows, report["scope"]):
            # Studio's host microbenchmark is Q6. Its GPU measurements
            # transfer to other formats, but its CPU throughput does not.
            if report["plans"][report["baseline"]["profile"]].get("expert_probe") != "q6":
                rows = [{k: v for k, v in row.items() if k != "expert_gbps"} for row in rows]
            report.update(calibration=rows, calibration_source="cache", probe_ms=0)
            args.probe = False
        elif not args.probe and args.action == "trial":
            report.update(calibration_source="fallback", calibration_reason="unavailable", probe_ms=0)
    if args.horizon:
        report["horizon"] = args.horizon
    if getattr(args, "load_span", None):
        report["load_span"] = args.load_span


def select(report, decision, available):
    """Rank every feasible placement, not just the first N from the preview."""
    rows = report["runs"]
    base = rows[0]
    ranked = model.rank(dict(report, decision=decision), hints=report.get("prior", {}))
    candidates = report["selection"]["profiles"]
    names = [n for n in model.order(ranked) if n in candidates and candidates[n].get("skip") != "below_helper_minimum"]
    if not names:
        report["stop_reason"] = "exhausted"
        return None
    best = decision.get("challenger")
    best_row = next((r for r in rows if r["profile"] == best), base)
    remaining = available * 1000
    if report["max_runs"] >= 6:
        # Reserve the complete crossover. Only the controls are guaranteed
        # adjacent if we spend another trial on a new challenger.
        keep = (base["seconds"] + best_row["seconds"]) * 2
        if report["reuse"]:
            keep -= base["startup_s"]
        remaining -= 1100 * keep
    reason = "diminishing_returns"
    repeated = [n for n in names if ranked[n]["stop_reason"] == "repeated_window"]
    for name in repeated:
        candidates[name].update(skip="repeated_window", previous_trial=ranked[name]["previous_trial"])
    if len(repeated) == len(names):
        reason = "repeated_window"
    selected = None
    for name in names:
        m = ranked[name]
        if m["stop"]:
            continue
        cost = m["cost_ms"] or 1000 * base["seconds"]
        if m.get("allocation") and report["max_runs"] >= 6:
            # If this candidate wins, the first validation is adjacent.
            # A displaced incumbent has to reload before its crossover.
            reserve = 2 * (1000 * base["seconds"] + cost)
            if report["reuse"]:
                reserve -= 1000 * base["startup_s"] + max(0, 1000 * base["startup_s"] + m["extra_load_ms"])
            if best:
                reserve = max(reserve, 1000 * keep)
            m["holdout_reserve_ms"] = round(1.1 * reserve)
            if 1.1 * (cost + reserve) > available * 1000:
                reason = "reserve_holdouts"
                continue
        elif len(rows) > 1 and cost > remaining:
            reason = "reserve_holdouts"
            continue
        if report.get("horizon") and len(rows) > 1:
            # A further screening run also displaces a warm challenger.
            if report["reuse"] and best == rows[-1]["profile"] and report["max_runs"] >= 6:
                cost += 1000 * best_row["startup_s"]
            gain = best_row["stats"]["total_ms"] - m["predicted_ms"]
            extra = m["extra_load_ms"] - 1000 * (best_row["startup_s"] - base["startup_s"])
            quote = economy.screening(report, gain, extra, cost)
            m["additional_cost_ms"] = cost
            m["net_ms"] = quote["net_ms"]
            m["loads"] = quote["loads"]
            m["additional_load_ms"] = extra
            if m["net_ms"] <= 0:
                reason = "payback"
                continue
        selected = name
        candidates[name].pop("skip", None)
        break
    report.setdefault("experiments", []).append(dict(after=rows[-1]["profile"], choose=selected,
                                                       remaining_ms=round(remaining), estimates=ranked))
    if not selected:
        report["stop_reason"] = reason
    return selected


def replay(report):
    """Replay selection within a measured slate. Never infer unseen outcomes."""
    base = report["baseline"]["profile"]
    measured = {r["profile"]: r for r in report["runs"] if r["case"] == 0}
    rows = [measured[base]]
    sample = dict(report, runs=rows, plans={k: report["plans"][k] for k in measured})
    pairs = report["decision"]["screening"]
    seen = {}
    while len(rows) < len(measured):
        ranked = model.rank(dict(sample, decision=dict(screening=seen)), hints=report.get("prior", {}))
        choices = [p for p in model.order(ranked) if not ranked[p]["stop"]]
        if not choices:
            break
        name = choices[0]
        rows.append(measured[name])
        seen[name] = pairs[name]
    best, winner = model.challenger(seen)
    score, full = model.challenger(pairs)
    return dict(screened=list(seen), selected=winner or base, full_selection=full or base,
                omitted=len(pairs)-len(seen), score_gap=score-best)
