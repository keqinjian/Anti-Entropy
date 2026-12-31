"""Replay local phase_trial JSON without a GPU or a Bunny state.

Defaults to the recorded workload. Use --requests 9196:720 31792:720
to estimate one launch serving two independent uncached requests.
Reports may name a measured reference (e.g. mapped) in place of baseline.
"""
import argparse
import json
from math import ceil, floor, isfinite
from pathlib import Path
from statistics import mean

if __package__:
    from .bunny_placement import resident_via_embedding
else:
    from bunny_placement import resident_via_embedding


WARMUP_STEPS = 32
LONG_PROBE = 96


def probe_tokens(explicit, task, expected, holdout):
    if explicit is not None:
        return explicit
    if expected is not None:
        return min(LONG_PROBE, max(32, expected))
    return LONG_PROBE if task in ("review", "generate") or (holdout or 0) > 32 else 32


def request_shape(value):
    try:
        new, output = map(int, value.split(":"))
        if min(new, output) > 0:
            return new, output
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("use positive NEW:OUTPUT token counts, e.g. 9196:720")


def workload_options(parser):
    parser.add_argument("--horizon", type=int, help="Independent requests per cold start (default 4)")
    parser.add_argument("--task", choices=("bounded", "extract", "review", "generate"),
                        help="Open-ended reviews and generation need an estimate if the probe hit its limit")
    parser.add_argument("--expected-output", type=int, help="Expected total generated tokens, including the first")
    parser.add_argument("--requests", type=request_shape, nargs="+", metavar="NEW:OUTPUT",
                        help="Ordered independent requests per launch, replacing --horizon and --expected-output")
    parser.add_argument("--launches", type=int, help="Require calibration to pay back in this many launches")


def workload(args, saved=None):
    """Replay the declared workload, never the observed output length of a holdout."""
    saved = saved or {}
    values = {k: saved.get(k, default) if getattr(args, k) is None else getattr(args, k)
              for k, default in dict(task="bounded", horizon=4, expected_output=None, launches=None).items()}
    if args.task in ("review", "generate") and saved.get("task") not in ("review", "generate"):
        values["expected_output"] = args.expected_output
    if args.horizon is not None or args.expected_output is not None:
        if args.requests:
            raise ValueError("--requests replaces --horizon and --expected-output")
    elif requests := args.requests or saved.get("requests"):
        values.update(requests=requests, horizon=len(requests), expected_output=None)
    return values


def same_answer(base, trial):
    def signature(run, fields):
        return [tuple(row[k] for k in fields) for row in run["rows"]]

    inputs = ("input_tokens", "prompt_sha256")
    outputs = ("output_tokens", "output_sha256", "reason")
    if signature(base, inputs) != signature(trial, inputs):
        raise ValueError("input mismatch")
    return signature(base, outputs) == signature(trial, outputs)


def budget(common, primary, context):
    """Read the caller's per-device caps in argument order, independent of execution order."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--gpu", type=int, action="append", default=[])
    parser.add_argument("--vram-mib", type=int, action="append", default=[])
    parser.add_argument("--ram-mib", type=int)
    parser.add_argument("--pinned-mib", type=int)
    args, _ = parser.parse_known_args([s for s in common if s != "--"])
    devices = [primary, *args.gpu]
    if (not args.ram_mib or args.pinned_mib is None or len(args.vram_mib) != len(devices)
            or len(devices) != len(set(devices))):
        raise ValueError("supply explicit RAM, pinned memory and one VRAM cap per GPU for shadow ranking")
    return dict(vram={g: m << 20 for g, m in zip(devices, args.vram_mib)},
                ram=args.ram_mib << 20, pinned=args.pinned_mib << 20, context=context)


def trial_options(common, name):
    """An explicit policy@goal changes only the goal. Keep every resource grant."""
    policy, sep, goal = name.partition("@")
    options = list(common)
    if sep:
        if goal not in ("balanced", "decode", "prefill", "throughput", "ttft"):
            raise ValueError("unknown trial goal: " + goal)
        if "--goal" in options:
            options[options.index("--goal") + 1] = goal
        else:
            options += ["--goal", goal]
    return [*options, "--codec-policy", policy, "--no-prefix-cache"]


def layout_applied(name, plan):
    policy, sep, goal = name.partition("@")
    full = policy in ("elastic", "mapped") and resident_via_embedding(plan)
    return (plan["codec_policy"] == policy and (not sep or plan.get("goal") == goal)
            and "unchanged:" not in plan["codec_decision"]
            and (policy != "elastic" or full or plan.get("elastic_slots", 0) > 0)
            and (policy not in ("mapped", "adaptive") or full or plan.get("mapped_expert_bytes", 0) > 0)
            and (policy != "adaptive" or plan.get("adaptive_layers", 0) > 0))


def candidates(plan, devices=()):
    """Streaming banks can live on either side of a cut. Let the planner check each budget."""
    if not plan["model_id"].startswith("qwen4") or plan.get("prefill_helper"):
        return ["phase"]
    if plan.get("expert_cache_slots"):
        return ["phase", "elastic", "mapped"] + (["adaptive"] if "adaptive_layers" in plan else [])
    # Resident chains can change their split, Volta its Q6_K projection layout.
    return ["phase"] if len(plan["stages"]) > 1 or any(d.get("sm") == 70 for d in devices) else []


def same_residency_setup(base, plan):
    fixed = ("prefill_window", "sgemm", "matmul", "mtp_max", "adaptive_mtp", "lookup_max", "batch_verify")
    return (all(plan.get(k) == base.get(k) for k in fixed)
            and [s["gpu"] for s in plan["stages"]] == [s["gpu"] for s in base["stages"]])


def residency_candidates(base, resolve):
    """Keep direct lookup on small banks. Ask the engine for at most two alternative layouts."""
    accepted, skipped = {}, {}
    if "adaptive_layers" not in base:
        return accepted, {"adaptive": "planner has no adaptive panels"}
    for name in ("adaptive", "adaptive@decode"):
        plan = resolve(name)
        if not layout_applied(name, plan):
            skipped[name] = plan["codec_decision"]
        elif plan["adaptive_layers"] < 2:
            skipped[name] = "no double buffering"
        elif not same_residency_setup(base, plan):
            skipped[name] = "window, compute, drafts or execution order changed"
        # The goal is a planner input. Keep the entire resolved path, including
        # stage order, layer cuts, sweep, graph, panels and host mapping.
        elif accepted and dict(plan, goal=None) == dict(accepted["adaptive"], goal=None):
            skipped[name] = "same resolved plan as adaptive"
        else:
            accepted[name] = plan
        if not accepted or base.get("goal") == "decode":
            break
    return accepted, skipped


def inadmissible(name, run, base, limits):
    plan = run["plan"]
    if plan["matmul"] != "strict" or plan.get("flash_fused_fp32") or plan["codec_policy"] == "phase-fused":
        return "experimental compute"
    if (plan["model_id"] != base["plan"]["model_id"] or run["policy"] != name or not layout_applied(name, plan)
            or ("@" not in name and plan.get("goal") != base["plan"].get("goal"))):
        return "requested layout not applied"
    if not run["devices"] or run["devices"] != base["devices"]:
        return "device identity changed"
    stages = plan["stages"]
    if base["plan"]["codec_policy"] == "mapped" and not same_residency_setup(base["plan"], plan):
        return "window, compute, drafts or execution order changed"
    pinned = max(plan["pinned_bytes"], plan["peak_pinned_bytes"])
    if (plan["parallel"] != 1 or plan["prefix_cache"] or plan["context_per_lane"] != limits["context"]
            or {d["gpu"] for d in run["devices"]} != limits["vram"].keys()
            or {s["gpu"] for s in stages} != limits["vram"].keys()
            or len(stages) != len(limits["vram"])
            or sum(s["bytes"] for s in stages) != plan["vram_bytes"]
            or any(not 0 < s["bytes"] <= limits["vram"][s["gpu"]] for s in stages)
            or min(plan.get("mapped_expert_bytes", 0), plan.get("mapped_embedding_bytes", 0)) < 0
            or not (plan.get("mapped_expert_bytes", 0) + plan.get("mapped_embedding_bytes", 0)
                    + plan.get("embedding_staging_bytes", 0) <= plan["pinned_bytes"] <= pinned <= limits["pinned"])
            or plan.get("embedding_staging_bytes", 0) < 0
            or not 0 <= plan.get("file_embedding_bytes", 0) <= plan.get("ssd_backing_bytes", 0)
            or max(plan.get("peak_host_bytes", 0),
                   plan["host_weights"] + plan["ple_mapping_bytes"] + pinned) > limits["ram"]):
        return "plan outside budget or not an independent stream"
    if not same_answer(base, run):
        return "output changed"


def check_ledger(row):
    stats = row["metrics"]
    if (stats["cached_tokens"] or not 0 <= stats["decode_ms"] < row["wall_ms"] < float("inf")
            or (row["output_tokens"] > 1 and not stats["decode_ms"])
            or row["reason"] not in ("stop", "length") or min(row["input_tokens"], row["output_tokens"]) < 1
            or any(stats[k] != row[k] for k in ("id", "input_tokens", "output_tokens", "reason"))):
        raise ValueError("inconsistent request ledger")


def sample(row):
    check_ledger(row)
    stats = row["metrics"]
    steps = row["output_tokens"] - 1
    elapsed = stats["decode_ms"]
    uploads = stats["expert_h2d_bytes"] - stats["expert_prefill_bytes"]
    if steps < 1 or uploads < 0:
        raise ValueError("incomplete decode or inconsistent request ledger")
    # W6 marks the first completed block of decode steps with expert uploads.
    # Earlier reports and fully resident plans have only whole-request counters.
    warm = stats.get("decode_warmup_steps", 0)
    warm_ms = stats.get("decode_warmup_ms", 0)
    warm_bytes = stats.get("decode_warmup_bytes", 0)
    if (not 0 <= warm <= steps or not 0 <= warm_ms <= elapsed or not 0 <= warm_bytes <= uploads
            or (warm == 0 and (warm_ms or warm_bytes)) or (warm and not warm_ms)
            or (warm < steps and warm_ms == elapsed)):
        raise ValueError("inconsistent decode warmup counters")
    if warm == steps:
        warm, warm_ms, warm_bytes = 0, 0, 0
    return dict(fixed=row["wall_ms"] - elapsed, input=row["input_tokens"], prompt_ms=stats.get("prompt_ms"),
                prefill=stats["expert_prefill_bytes"],
                loan=stats.get("expert_shadow_bytes", 0), ahead=stats.get("expert_prefetch_bytes", 0),
                panel=stats.get("expert_panel_bytes"), reuse=stats.get("expert_panel_reuse_bytes"),
                promoted=stats.get("expert_promoted_bytes"),
                warmup=warm, warmup_ms=warm_ms, warmup_bytes=warm_bytes,
                step=(elapsed - warm_ms) / (steps - warm), transfer=(uploads - warm_bytes) / (steps - warm))


def decode_total(row, steps, warm, steady):
    if steps < row["warmup"]:
        return row[warm] * steps / row["warmup"]
    return row[warm] + (steps - row["warmup"]) * row[steady]


def decode_ms(row, steps):
    return decode_total(row, steps, "warmup_ms", "step")


def request_ms(row, steps, new=None):
    fixed = row["fixed"]
    if new is not None and new != row["input"]:
        # Only the engine's pure prefill time scales with uncached tokens.
        if not row["prompt_ms"] or not 0 < row["prompt_ms"] <= fixed:
            raise ValueError("changing input length needs a measured prompt_ms")
        fixed += row["prompt_ms"] * (new / row["input"] - 1)
    return fixed + decode_ms(row, steps)


def needs_probe(probe, output, rows):
    start = max(WARMUP_STEPS, *(r["warmup"] for r in rows))
    return output > probe and output - 1 > WARMUP_STEPS and probe - 1 - start < WARMUP_STEPS


def crossover(paired, saving, penalty):
    """Find the first break-even point, allowing the relative speed to switch after warmup."""
    start, gain = 0, saving(0)
    for end in sorted({row["warmup"] for pair in paired for row in pair if row["warmup"]}):
        after = saving(end)
        if after != gain and gain * after <= 0:
            return 1 + start + (end - start) * gain / (gain - after)
        start, gain = end, after
    if penalty and gain / penalty >= 0:
        return 1 + start + gain / penalty


def forecast(rows, schedule):
    """Charge the first request cold and the rest hot, keeping the caller's order."""
    for i, (new, output, count) in enumerate(schedule):
        if i == 0:
            yield request_ms(rows[0], output - 1, new)
            count -= 1
        if count:
            yield count * mean(request_ms(r, output - 1, new) for r in rows[1:])


def guarded_tail(pairs):
    """Estimate net time saved per unseen step, without billing the same upload twice."""
    tail = min(a["step"] - b["step"] for a, b in pairs)
    # A cold/hot reversal does not establish a persistent traffic increase.
    extra = min(b["transfer"] - a["transfer"] for a, b in pairs)
    if extra <= 0:
        return tail, "paired_steady"
    # Stress the excess at the fastest observed effective upload rate.
    # Early overlap cannot establish a limit on the cost of a longer answer.
    stress = -extra / max(r["transfer"] / r["step"] for pair in pairs for r in pair)
    return (tail, "paired_steady") if tail <= stress else (stress, "whole_step_upload_stress")


def profitable_outputs(probe, saved, tail, limit):
    """Integer output range with a strictly positive gain after the measured probe."""
    if saved <= 0 and tail <= 0:
        return None
    first = probe if saved > 0 else probe + floor(-saved / tail) + 1
    last = min(limit, probe + ceil(saved / -tail) - 1) if tail < 0 else limit
    if first <= last:
        return dict(first=first, last=last)


def measured_gain(a, b, steps, new):
    gain = request_ms(a, steps, new) - request_ms(b, steps, new)
    if new > a["input"]:
        # One prefill length cannot establish additional savings at larger shapes.
        return min(gain, request_ms(a, steps) - request_ms(b, steps))
    return gain


def guarded_gain(reference, rows, extra_load, schedule, probe, context):
    """Stress unseen work using only paired probes. All units are milliseconds."""
    pairs = list(zip(reference, rows))
    tail, source = guarded_tail(pairs)
    payoffs, shorter = [], []
    longest = max(output for _, output, _ in schedule)
    hot_total, worst = 0., float("inf")
    for i, (new, output, count) in enumerate(schedule):
        measured = min(output, probe) - 1
        gains = [measured_gain(a, b, measured, new) for a, b in pairs]
        hot = min(gains[1:])
        cold = gains[0] - extra_load
        if output >= probe and reference is not rows:
            payoffs.append(dict(input_tokens=new, expected_output=output,
                                warm=profitable_outputs(probe, hot, tail, context - new),
                                cold_with_load=profitable_outputs(probe, cold, tail, context - new)))
        if i == 0:
            startup = min(0., cold - hot)
        hot += max(0, output - probe) * tail
        if output < longest:
            shorter.append(hot)
        hot_total += count * hot
        worst = min(worst, hot)
    return dict(guarded_saved_ms=hot_total + startup, worst_warm_saved_ms=worst,
                worst_short_warm_saved_ms=min(shorter, default=None),
                warm_sequence_saved_ms=hot_total, guarded_tail_ms_per_step=tail, guarded_tail_source=source,
                profitable_outputs_after_probe=payoffs)


def pinned_frontier(details, veto, samples, schedule, probe, reference, context):
    """Show alternatives among measured layouts under progressively larger pinned peaks."""
    eligible = sorted((k for k in details if k not in veto),
                      key=lambda k: (-details[k]["guarded_saved_ms"], details[k]["pinned_peak_bytes"], k))
    frontier = []
    extrapolate = any(output > probe for _, output, _ in schedule)
    for peak in sorted({details[k]["pinned_peak_bytes"] for k in eligible}):
        pool = [k for k in eligible if details[k]["pinned_peak_bytes"] <= peak]
        # Two challengers can both upload less than baseline. Test the leader
        # against every consistently lighter alternative within this peak.
        for pick in pool:
            if not extrapolate:
                break
            checks = []
            for rival in pool:
                if rival == reference or any(a["transfer"] >= b["transfer"] for a, b in zip(samples[rival], samples[pick])):
                    continue
                extra_load = details[pick]["extra_load_ms"] - details[rival]["extra_load_ms"]
                gain = guarded_gain(samples[rival], samples[pick], extra_load, schedule, probe, context)
                checks.append(dict(policy=rival, **gain))
            if not checks:
                break
            worst = details[pick]["vs_lower_traffic"] = min(checks, key=lambda c: c["guarded_saved_ms"])
            if worst["guarded_saved_ms"] > 0:
                break
        if not frontier or frontier[-1]["selected"] != pick:
            frontier.append(dict(pinned_peak_bytes=peak, selected=pick, guarded_saved_ms=details[pick]["guarded_saved_ms"]))
    return frontier


def advice(trials, limits, horizon=4, task="bounded", expected_output=None, launches=None, requests=None,
           reference_policy="baseline"):
    """Use calibration rows only. There is deliberately no holdout argument."""
    if reference_policy not in trials:
        raise ValueError("missing calibration for the reference policy")
    base = trials[reference_policy]
    first, *warm = base["rows"]
    if not warm or horizon < 1 or (launches is not None and launches < 1):
        raise ValueError("need cold and warm probes and a positive horizon and launch count")
    if requests is None and expected_output is None and task in ("review", "generate") and first["reason"] == "length":
        raise ValueError("truncated probe: specify --expected-output for an open-ended task")
    probe = first["output_tokens"]
    target = probe if expected_output is None else expected_output
    schedule = [(first["input_tokens"], target, horizon)]
    if requests is not None:
        if not requests or expected_output is not None:
            raise ValueError("use an ordered sequence of NEW:OUTPUT requests instead of --expected-output")
        schedule = [(new, output, 1) for new, output in requests]
        horizon, target = len(schedule), max(output for _, output, _ in schedule)
    if any(min(new, output) < 1 or new + output > limits["context"] for new, output, _ in schedule):
        raise ValueError("estimated workload outside context budget")
    if any(row[k] != first[k] for row in warm for k in
           ("prompt_sha256", "input_tokens", "output_sha256", "output_tokens", "reason")):
        raise ValueError("calibration must repeat one deterministic task")
    if any(not isfinite(t["load_ms"]) or t["load_ms"] < 0 for t in trials.values()):
        raise ValueError("invalid startup time")
    # V2 reports predate process lifetime accounting. Charge at least startup and every probe.
    calibration = sum(max(run.get("calibration_ms", 0), run["load_ms"] + sum(r["wall_ms"] for r in run["rows"]))
                      for run in trials.values())
    reference = list(map(sample, base["rows"]))
    estimates, details, veto, samples = {}, {}, {}, {}
    baseline_ms = base["load_ms"] + sum(forecast(reference, schedule))

    def amortize(values):
        first, *rest = values
        return first + (horizon - 1) * mean(rest)

    def per_request(rows, key):
        if any(row[key] is None for row in rows):
            return None
        return amortize(r[key] for r in rows) / horizon

    for name, run in trials.items():
        if reason := inadmissible(name, run, base, limits):
            if name == reference_policy:
                raise ValueError(reason)
            veto[name] = reason
            continue
        rows = samples[name] = reference if name == reference_policy else list(map(sample, run["rows"]))
        extra_load = run["load_ms"] - base["load_ms"]
        paired = list(zip(reference, rows))
        slope = per_request(rows, "step")
        penalty = (slope - per_request(reference, "step")) * horizon
        traffic = per_request(rows, "transfer") - per_request(reference, "transfer")
        info = details[name] = dict(extra_load_ms=extra_load, fixed_ms_per_request=per_request(rows, "fixed"),
                                    decode_ms_per_step=slope, expert_bytes_per_step=per_request(rows, "transfer"),
                                    extra_expert_bytes_per_step=traffic,
                                    expert_prefill_bytes_per_request=per_request(rows, "prefill"),
                                    loan_hit_bytes_per_request=per_request(rows, "loan"),
                                    prefetched_bytes_per_request=per_request(rows, "ahead"),
                                    ple_mapping_bytes=run["plan"]["ple_mapping_bytes"],
                                    expert_cache_slots=run["plan"].get("expert_cache_slots", 0),
                                    panel_bytes_per_request=per_request(rows, "panel"),
                                    panel_reuse_bytes_per_request=per_request(rows, "reuse"),
                                    promoted_bytes_per_request=per_request(rows, "promoted"),
                                    pinned_peak_bytes=max(run["plan"]["pinned_bytes"], run["plan"]["peak_pinned_bytes"]),
                                    warmup_steps=per_request(rows, "warmup"),
                                    warmup_ms=per_request(rows, "warmup_ms"),
                                    warmup_bytes=per_request(rows, "warmup_bytes"),
                                    decode_rate_source="post_warmup" if all(r["warmup"] for r in rows) else "whole_probe")
        # Do not extrapolate a cold route sample into a sustained generation rate.
        # Keep it in the holdout comparison so abstaining is charged like any other choice.
        if needs_probe(probe, target, reference + rows):
            estimates[name] = None
            info.update(saved_ms=None, guarded_saved_ms=0, payback_launches=None, crossover_output=None)
            if name != reference_policy:
                veto[name] = "insufficient steady decode"
            continue

        def saving(steps):
            new = schedule[0][0]
            return amortize(request_ms(a, steps, new) - request_ms(b, steps, new) for a, b in paired) - extra_load

        times = list(forecast(rows, schedule))
        estimates[name] = run["load_ms"] + sum(times)
        if requests:
            info["forecast_request_ms"] = times
        info.update(guarded_gain(reference, rows, extra_load, schedule, probe, limits["context"]))
        guarded = info["guarded_saved_ms"]
        payback = ceil(calibration / guarded) if guarded > 0 else None
        info.update(crossover_output=crossover(paired, saving, penalty) if len(schedule) == 1 else None,
                    saved_ms=baseline_ms - estimates[name], payback_launches=payback)
        if name == reference_policy:
            continue
        if info["warm_sequence_saved_ms"] <= 0:
            veto[name] = "no repeatable warm saving"
        elif reference_policy == "mapped" and (info["worst_short_warm_saved_ms"] or 0) < 0:
            veto[name] = "predicted regression on shorter requests"
        elif guarded <= 0:
            veto[name] = "startup not amortized"
        elif launches is not None and launches < payback:
            veto[name] = "calibration not amortized"
    frontier = pinned_frontier(details, veto, samples, schedule, probe, reference_policy, limits["context"])
    pick = frontier[-1]["selected"]
    chosen = trials[pick]["plan"]
    return dict(shadow_only=True, reference=reference_policy, task=task, horizon=horizon, launches=launches,
                input_tokens=first["input_tokens"],
                selected_layout=dict(codec_policy=chosen["codec_policy"], goal=chosen.get("goal")),
                suggested_probe_tokens=LONG_PROBE if None in estimates.values() else None,
                prefill_source="linear_prompt_ms" if any(n != first["input_tokens"] for n, _, _ in schedule) else "probe",
                requests=requests, pinned_frontier=frontier, probe_output=probe, expected_output=target,
                forecast_ms=estimates, vs_baseline=details,
                veto=veto, selected=pick, calibration_ms=calibration, payback_launches=details[pick]["payback_launches"])


def conditional_error(calibration, held, cold):
    """Post hoc actual minus estimated milliseconds at each observed length, excluding startup."""
    rows = list(map(sample, calibration["rows"]))
    probe = calibration["rows"][0]["output_tokens"]
    errors = []
    for i, row in enumerate(held):
        new, output, stats = row["input_tokens"], row["output_tokens"], row["metrics"]
        samples = rows[:1] if cold and i == 0 else rows[1:]
        if (not stats.get("prompt_ms") or any(not r["prompt_ms"] for r in samples)
                or needs_probe(probe, output, samples)):
            errors.append(None)
            continue
        error = dict(
            prefill_ms=stats["prompt_ms"] - mean(r["prompt_ms"] * new / r["input"] for r in samples),
            decode_ms=stats["decode_ms"] - mean(decode_ms(r, output - 1) for r in samples),
            wall_ms=row["wall_ms"] - mean(request_ms(r, output - 1, new) for r in samples))
        if "expert_panel_bytes" in stats:
            actual = stats["expert_h2d_bytes"] - stats["expert_prefill_bytes"]
            expected = mean(decode_total(r, output - 1, "warmup_bytes", "transfer") for r in samples)
            error["decode_upload_bytes"] = actual - expected
        errors.append(error)
    return errors


def request_losses(durations, pick, loads, shorter=()):
    """One locked plan per launch. Different per-request winners are only a lower bound."""
    costs = {name: [ms[0] + loads.get(name, 0), *ms[1:]] for name, ms in durations.items()}
    winners = [min(costs, key=lambda k: costs[k][i]) for i in range(len(costs[pick]))]
    best = [costs[name][i] for i, name in enumerate(winners)]
    by_policy = {}
    for name, times in costs.items():
        loss = [observed - fastest for observed, fastest in zip(times, best)]
        by_policy[name] = dict(total_ms=sum(times), request_regret_ms=loss, regret_ms=sum(loss))
        if shorter:
            by_policy[name]["worst_short_saved_ms"] = min(times[i] - costs[pick][i] for i in shorter)
    selected = by_policy[pick]["regret_ms"]
    for row in by_policy.values():
        row["avoided_ms"] = row["regret_ms"] - selected
        if row["regret_ms"]:
            row["avoided_pct"] = 100 * row["avoided_ms"] / row["regret_ms"]
    return dict(selected=pick, startup_in_first=bool(loads), fastest=winners, fastest_ms=best,
                regret_ms=selected, by_policy=by_policy)


def score(trials, decision, *, cold=False, calibration=None):
    """Charge the locked choice for every miss against all legal, answer-matched arms."""
    reference = decision.get("reference", "baseline")
    base = trials[reference]
    held = base["rows"]
    first = held[0]
    if calibration:
        probes = [row for t in calibration.values() for row in t["rows"]]
        ids = {r["id"] for r in probes}
        prompts = {r["prompt_sha256"] for r in probes}
        if any(r["id"] in ids or r["prompt_sha256"] in prompts for t in trials.values() for r in t["rows"]):
            raise ValueError("evaluation must use independent requests and prompts")
    times, durations, mismatches = {}, {}, []
    for k in decision["forecast_ms"]:
        trial = trials[k]
        if not same_answer(base, trial):
            mismatches.append(k)
            continue
        rows = trial["rows"]
        for row in rows:
            check_ledger(row)
        durations[k] = [row["wall_ms"] for row in rows]
        if cold and not 0 <= trial["load_ms"] < float("inf"):
            raise ValueError("invalid evaluation startup time")
        times[k] = trial["load_ms"] + sum(durations[k]) if cold else mean(durations[k])
    pick = decision["selected"]
    if pick not in times:
        raise ValueError("selected policy changed the holdout answer")
    requests = decision.get("requests") or []
    for i, row in enumerate(held):
        expected = requests[i][1] if len(requests) == len(held) else decision["expected_output"]
        if row["reason"] == "length" and (row["output_tokens"] < expected or decision.get("task") in ("review", "generate")):
            return dict(status="truncated", selected=pick, request=i, output_tokens=row["output_tokens"],
                        expected_output=expected)
    best = min(times.values())
    loads = {k: trials[k]["load_ms"] for k in times} if cold else {}
    shorter = [i for i, (_, size) in enumerate(requests)
               if len(requests) == len(held) and size < decision["expected_output"]]
    result = dict(input_tokens=first["input_tokens"], output_tokens=first["output_tokens"], reason=first["reason"],
                  basis="cold_sequence_with_load" if cold else "warm_request_mean",
                  reference=reference, selected=pick, saved_ms=times[reference] - times[pick], output_mismatch=mismatches,
                  vs_baseline_ms={k: times[reference] - x for k, x in times.items()},
                  baseline_regret_ms=times[reference] - best, regret_ms=times[pick] - best,
                  regret_pct=100 * (times[pick] / best - 1),
                  request_losses=request_losses(durations, pick, loads, shorter))
    if len(held) > 1:
        result.update(requests=[(row["input_tokens"], row["output_tokens"]) for row in held],
                      request_ms=durations, sequence_ms={k: sum(v) for k, v in durations.items()},
                      worst_request_saved_ms=min(a - b for a, b in zip(durations[reference], durations[pick])))
    if requests:
        result["matches_requested_inputs"] = [n for n, _ in requests] == [r["input_tokens"] for r in held]
    if calibration:
        result["error_at_actual_lengths"] = {
            k: conditional_error(calibration[k], trials[k]["rows"], cold) for k in times}
    if cold:
        result.update(first_request_ms={k: v[0] for k, v in durations.items()},
                      with_load_ms=times, with_load_saved_ms=result["saved_ms"])
    else:
        result["warm_ms"] = times
    return result


def scope(data):
    # The service default output limit can differ only if every resolved plan stayed identical.
    flags = list(data["common"])
    if "--max-tokens" in flags:
        index = flags.index("--max-tokens")
        del flags[index:index+2]
    return [flags, data.get("gpu", 0), *(data[k] for k in ("binary", "weights", "driver", "context", "layout_revision"))]


def replay(data, args, other=None):
    trials = data["trials"]
    limits = budget(data["common"], data.get("gpu", 0), data["context"])
    saved = data.get("advice", {})
    decision = advice(trials, limits, reference_policy=data.get("reference", "baseline"),
                      **workload(args, data.get("workload", saved)))
    result = dict(advice=decision)
    if "selected" in saved:
        result["recorded_selected"] = saved["selected"]
    if other is not None:
        tests = other["trials"]
        if (not data["driver"] or scope(other) != scope(data)
                or any(k not in tests or tests[k][key] != trials[k][key]
                       for k in decision["forecast_ms"] for key in ("devices", "plan", "policy"))):
            raise ValueError("different build, devices, limits or resolved plan")
    elif "holdout" in data:
        tests = data["holdout"]
    else:
        return result
    cold = other is not None
    result["cold_score" if cold else "warm_score"] = score(tests, decision, cold=cold, calibration=trials)
    if saved.get("selected") in decision["forecast_ms"] and saved["selected"] != decision["selected"]:
        # A newer rule or workload must not erase the actual cost of the old choice.
        original = dict(decision, selected=saved["selected"], task=saved.get("task", "bounded"),
                        expected_output=saved.get("expected_output", decision["probe_output"]), requests=saved.get("requests"))
        result["recorded_score"] = score(tests, original, cold=cold)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("report", type=Path)
    parser.add_argument("--evaluate", type=Path, help="Independent cold trial with the same plans and grants")
    workload_options(parser)
    args = parser.parse_args()
    data = json.loads(args.report.read_text(encoding="utf8"))
    other = json.loads(args.evaluate.read_text(encoding="utf8")) if args.evaluate else None
    try:
        result = replay(data, args, other)
    except ValueError as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
