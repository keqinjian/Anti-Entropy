"""Replay a frozen CPU 0/4 comparison. Durations in ms, rates in decimal GB/s.

python tools/bunny_replay.py history.json
python tools/bunny_replay.py history.json --blind blind.json --pairs g2.json g3.json

Only historical anchors enter the ranking. Optional paired trials are opened
after replay. No service launch, deployment or change to Bunny's approval.
"""
import argparse
import hashlib
import json
from math import ceil
from pathlib import Path
from statistics import mean

if __package__:
    from . import bunny_cost, bunny_model, bunny_placement, bunny_service
else:
    import bunny_cost
    import bunny_model
    import bunny_placement
    import bunny_service


def replay(turn, stage, device, ram_gbps, activation_per_row):
    """One streaming stage. Bound overlap by the residual non-DMA work.

    The no-offload wall includes both DMA and other work. Its residual after
    serial DMA is a lower bound on non-DMA time. Keep unassigned time fixed
    when replaying both queues. CPU and DMA read the same host memory. Only
    previously cached experts participate. Count activation round trips once.
    """
    demand = turn["expert_demand_bytes"]
    traffic = turn["expert_prefill_bytes"]
    eligible = min(traffic, turn["expert_host_hit_bytes"])
    if not traffic or not eligible or not sum(demand):
        return dict(saved_ms=0, cpu_bytes=0)
    link = device["copy_gbps"]
    rates = device["expert_gbps"][:3]
    dma = traffic / (1e6 * link)
    bins = [n * eligible / sum(demand) for n in demand[:3]]
    _, offload = bunny_placement._service(dma, bins, rates, link)
    # Match the eligibility and bin order of the existing placement model.
    per_expert = stage["host_cache_bytes"] / stage["host_slots"] / (stage["end"] - stage["begin"])
    host = wire = 0.
    left = offload
    for rate, size, rows in sorted(zip(rates, bins, (2, 4, 8)), reverse=True):
        taken = min(size, left)
        host += taken / (1e6 * rate)
        wire += taken / per_expert * rows * activation_per_row
        left -= taken
    # This is a bound on other work, not a GPU timestamp. Count the
    # input and output transfer once, outside the parallel readers.
    other = max(0., turn["prompt_ms"] - dma)
    dma_ready = (traffic - offload) / (1e6 * link)
    ram_ready = traffic / (1e6 * ram_gbps)
    join = max(host, dma_ready, ram_ready) + wire / (1e6 * link)
    saved = max(dma, other, ram_ready) - max(join, other)
    return dict(saved_ms=saved, cpu_bytes=round(offload), activation_bytes=round(wire),
                cpu_ms=host, dma_ms=dma_ready, other_floor_ms=other, ram_floor_ms=ram_ready)


def check_layout(base, candidate):
    different = {k for k in base.keys() | candidate.keys() if base.get(k) != candidate.get(k)}
    if (different - {"codec_decision", "cpu_gate_slots", "cpu_gate_workers"}
            or len(base["stages"]) != 1 or base.get("expert_probe") != "iq3"
            or base["cpu_gate_slots"] or candidate["cpu_gate_slots"] != 4):
        raise ValueError("expected a fixed single-stage IQ3 layout with CPU 0/4")


def physical(candidate, device):
    """Retrospective check for the initial M5ar split, before online feedback."""
    workers = candidate["cpu_gate_workers"]
    link = device.get("copy_gbps")
    rates = device.get("expert_gbps")
    if not (workers and link and rates and rates[0]):
        return None
    # ExpertBalance::take charges 0.9 * 6/workers for one visit pair.
    # For byte fraction x on CPU the two times, relative to all DMA, are
    # x*link/rate and 1-x. The ideal fraction equalizes them.
    initial = 1 / (1 + .9*6/workers)
    relative = max(1-initial, initial*link/rates[0])
    return dict(initial_share=initial, ideal_share=rates[0]/(rates[0]+link),
                first_batch_ratio=relative, slots=4 if relative < 1 else 0)


def rank(base, candidate, row, device, ram_gbps, activation_per_row):
    """Ask Bunny to quote one challenger, keeping the baseline as an option."""
    check_layout(base, candidate)
    # A single GPU service may report its global ID. Calibration is local.
    plans = [dict(p, stages=[dict(p["stages"][0], gpu=0)]) for p in (base, candidate)]
    trial = dict(baseline=dict(profile="base"), plans=dict(base=plans[0], cpu=plans[1]),
                 calibration=[device], goal="prefill", runs=[dict(row, case=0, profile="base")])
    estimate = bunny_model.rank(trial)["cpu"]
    total = row["stats"]["total_ms"]
    # S0 sees the same residency and link and keeps the running plan on ties.
    def choice(prefer_cpu, task_ms):
        return dict(order=[4, 0] if prefer_cpu else [0, 4], baseline_ms=total, assisted_ms=task_ms)

    result = dict(S0=choice(False, total), S1=choice(estimate["estimated_gain"] > 0, estimate["predicted_ms"]))
    rates = device.get("expert_gbps", ())[:3]
    if (not estimate["placement"] or not ram_gbps or not activation_per_row
            or len(rates) < 3 or min(rates) <= 0
            or not all("expert_host_hit_bytes" in t and t.get("expert_demand_bytes") for t in row["turns"])):
        return dict(result, S2=dict(result["S1"], fallback="missing queue data"))
    trace = [replay(t, base["stages"][0], device, ram_gbps, activation_per_row) for t in row["turns"]]
    saved = sum(t["saved_ms"] for t in trace)
    # Require a whole-dialogue gain above the existing Bunny review margin.
    result["S2"] = dict(choice(total > (total - saved) * (1 + bunny_model.MARGIN), total - saved),
                        turns=trace)
    return result


def economics(cost_ms, task_saving, extra_load):
    """One calibration, then a repeating workload. Negative net is a loss."""
    rows = {}
    for span in (1, 2, 10):
        gain = span * task_saving - extra_load
        rows[span] = dict(net_first_load_ms=gain - cost_ms, saved_per_load_ms=gain,
                          payback_loads=ceil(cost_ms / gain) if gain > 0 else None)
    return rows


def trial_summary(report):
    """Only matched, completed crossover tasks enter the cost ledger."""
    cost = bunny_cost.report_cost(report)
    held = cost["holdouts"]
    if held["failed_pairs"] or report["decision"]["status"] != "eligible":
        raise ValueError("trial did not clear the independent review")
    base, winner = held["baseline"], held["candidate"]
    extra = (winner["startup_ms"] - base["startup_ms"]) / held["tasks"]
    elapsed = cost["elapsed_ms"]
    run = sum(r["task_ms"] for r in cost["runs"])
    return dict(probe_ms=report["probe_ms"], loads=cost["launches"], startup_ms=cost["load_ms"],
                run_ms=run, other_ms=elapsed - cost["load_ms"] - run - report["probe_ms"],
                calibration_ms=elapsed, extra_load_ms=extra, mean_saved_ms=held["mean_saved_ms"],
                switch_headroom_ms=held["routing_headroom_ms"],
                economics=economics(elapsed, held["mean_saved_ms"], extra))


def forecast(case, ram, activation):
    """Replay both M5ar analogs. Their range is sensitivity, not confidence."""
    def scale(t, size, old):
        factor = size / old
        return dict(prompt_ms=t["prompt_ms"] * factor, decode_ms=t["decode_ms"] * 100/40,
                    expert_prefill_bytes=t["expert_prefill_bytes"] * factor,
                    expert_host_hit_bytes=t["expert_host_hit_bytes"] * factor,
                    expert_demand_bytes=[n * factor for n in t["expert_demand_bytes"]])

    # Source lengths and answer limits were fixed before the two blind runs.
    fresh, follow = case["characters"]
    estimates = []
    for anchor in case["fresh"]:
        turns = [scale(anchor, fresh, 6600), scale(case["follow"], follow, 1830)]
        total = sum(t["prompt_ms"] + t["decode_ms"] for t in turns)
        row = dict(turns=turns, stats=dict(total_ms=total))
        estimates.append(rank(case["base"], case["candidate"], row, case["calibration"], ram, activation))
    result = {}
    for method in ("S0", "S1", "S2"):
        first, second = (x[method] for x in estimates)
        order = first["order"] if first["order"] == second["order"] else estimates[0]["S1"]["order"]
        result[method] = dict(order=order)
        for field in ("baseline_ms", "assisted_ms"):
            values = sorted((round(first[field]), round(second[field])))
            result[method][field] = dict(mean=round(mean(values)), range=values)
    return result


def measured(report, case, methods):
    """Recompute costs from the two dialogues. Ignore a report's own score."""
    a, b = [report["trials"][i] for i in ("0", "4")]
    check_layout(a["plan"], b["plan"])
    for run, layout in ((a, "base"), (b, "candidate")):
        if any(run["plan"].get(k) != v for k, v in case[layout].items()):
            raise ValueError("measured layout differs from historical preview")
    keys = ("input_tokens", "cached_tokens", "output_tokens", "reason", "answer")
    x, y = a["answer"], b["answer"]
    def signature(row):
        if (row["input"] != case["digest"] or len(row["turns"]) != 2
                or any(t["reason"] != "stop" for t in row["turns"]) or bunny_service.issues(row)):
            raise ValueError("incomplete dialogue or different input")
        return [tuple(t[k] for k in keys) for t in row["turns"]]
    if signature(x) != signature(y) or x["output"] != y["output"]:
        raise ValueError("different answers or cache lengths")
    times = {i: sum(t["total_ms"] for t in row["turns"]) for i, row in ((0, x), (4, y))}
    saved = times[0] - times[4]
    extra = b["load_ms"] - a["load_ms"]
    regret = {k: times[v] - min(times.values()) for k, v in methods.items()}
    cost = report["elapsed_ms"]
    loads = a["load_ms"] + b["load_ms"]
    sign = 1 if methods["S2"] == 4 else -1
    return dict(cpu0_ms=times[0], cpu4_ms=times[4], saved_ms=saved, extra_load_ms=extra,
                trial_ms=cost, preflight_ms=report["preflight_ms"], loads_ms=loads,
                other_ms=cost - loads - sum(times.values()) - report["preflight_ms"],
                regret_ms=regret, selected_slots=methods["S2"],
                selected_vs_other=economics(cost, sign*saved, sign*extra))


def audit(history, predictions, blind, pairs):
    frozen = json.loads(blind)
    results = {}
    build = None
    for report in pairs:
        key = str(report["gpu"])
        case = history["cases"][key]
        expected = frozen["cases"][key]
        if (key in results or report["blind_sha256"] != hashlib.sha256(blind).hexdigest()
                or expected["calibration"] != case["calibration"]
                or expected["digest"] != case["digest"] or report["frozen"] != expected["frozen"]
                or predictions[key]["frozen"] != expected["frozen"]):
            raise ValueError("duplicate, changed prediction or different registration")
        identity = report["ae"], report["weights"]
        if build and build != identity:
            raise ValueError("different executable or weights")
        build = identity
        choices = {k: v["order"][0] for k, v in expected["frozen"].items()}
        if rule := predictions[key]["posthoc"]:
            choices["posthoc"] = rule["slots"]
        results[key] = measured(report, case, choices)
    if results.keys() != frozen["cases"].keys():
        raise ValueError("incomplete pair set")
    common = set.intersection(*(set(r["regret_ms"]) for r in results.values()))
    regret = {k: sum(r["regret_ms"][k] for r in results.values()) for k in sorted(common)}
    reference = min(regret["S0"], regret["S1"])
    return dict(cases=results, regret_ms=regret, saved_ms=reference-regret["S2"],
                reduction=1-regret["S2"]/reference if reference else None,
                note="Single paired observations. The physical comparator was added after disclosure.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("history", type=Path)
    p.add_argument("--blind", type=Path)
    p.add_argument("--pairs", type=Path, nargs="+")
    args = p.parse_args()
    if bool(args.pairs) != bool(args.blind):
        p.error("provide both --blind and --pairs to score a completed trial")
    history = json.loads(args.history.read_bytes())
    predictions = {
        k: dict(frozen=forecast(case, history["ram_read_gbps"], history["activation_bytes_per_row"]),
                posthoc=physical(case["candidate"], case["calibration"]))
        for k, case in history["cases"].items()
    }
    result = dict(predictions=predictions)
    if args.pairs:
        result["audit"] = audit(history, predictions, args.blind.read_bytes(),
                                [json.loads(path.read_bytes()) for path in args.pairs])
    print(json.dumps(result, indent=2, allow_nan=False))
