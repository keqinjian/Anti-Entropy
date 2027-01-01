"""Account-local demand estimates. Accepted requests only, no request identifiers or content."""
if __package__:
    from . import bunny_model as model
else:
    import bunny_model as model


BUCKETS = ("cold_short", "cold_long", "follow_short", "follow_long")
COUNTERS = ("requests", "fresh_tokens", "cached_tokens", "decode_steps", "prompt_ms", "model_first_ms",
            "decode_ms", "proposed", "accepted", "lookup_proposed", "lookup_accepted", "verified_batches",
            "verified_rows", "expert_h2d_bytes", "expert_prefill_bytes")
LOAD_COUNTERS = ("loads", "load_ms", "initial_first_ms", "initial_decode_ms")
HOST_COUNTERS = ("expert_cpu_prefill", "expert_cpu_wire_bytes")
VERIFY = ("verify_two", "verify_three")
LIFETIME = ("requests", "model_first_ms", "decode_ms")
DEMAND = "expert_demand_bytes"
EMPTY = (0, 0, 0, 0, 0)


def count(buckets):
    return sum(b["requests"] for b in buckets.values())


def delta(current, previous):
    """Native counters span an unload/load. Charge each request exactly once."""
    rows = {}
    for name in BUCKETS:
        if name not in current:
            continue
        new, old = current[name], previous.get(name, {})
        if new["requests"] > old.get("requests", 0):
            fields = COUNTERS + LOAD_COUNTERS if "loads" in new else COUNTERS
            if "expert_cpu_prefill" in new:
                fields += HOST_COUNTERS
            if "verify_two" in new:
                fields += VERIFY
            rows[name] = {k: new[k] - old.get(k, 0) for k in fields}
            if DEMAND in new:
                rows[name][DEMAND] = [x-y for x,y in zip(new[DEMAND], old.get(DEMAND, EMPTY))]
    return rows


def lifecycle(row):
    # Keep real load counts apart from the decaying workload. A pre-M5ap
    # observation carries no information about how often the model loaded.
    if "loads" not in row:
        return {}
    counters = {k:row[k] for k in LOAD_COUNTERS}
    for k in LIFETIME:
        counters["lifetime_" + k] = row.get("lifetime_" + k, row[k])
    return counters


def combine(history, fresh):
    # Give the last ~256 requests most of the influence, without retaining a trace.
    retain = min(1., 256 / max(1, count(history) + count(fresh)))
    result = {}
    for name in BUCKETS:
        if name not in history and name not in fresh:
            continue
        old, new = history.get(name, {}), fresh.get(name, {})
        fields = COUNTERS + HOST_COUNTERS if "expert_cpu_prefill" in old or "expert_cpu_prefill" in new else COUNTERS
        if "verify_two" in old or "verify_two" in new:
            fields += VERIFY
        row = result[name] = {k:old.get(k, 0)*retain + new.get(k, 0) for k in fields}
        if "verify_two" in row:
            # Older snapshots have no window counters. Don't turn those
            # requests into evidence for zero verification work.
            row["verify_requests"] = sum(r.get("verify_requests", r["requests"])*scale
                                         for r, scale in ((old, retain), (new, 1)) if "verify_two" in r)
        if DEMAND in old or DEMAND in new:
            row[DEMAND] = [x*retain+y for x,y in zip(old.get(DEMAND, EMPTY), new.get(DEMAND, EMPTY))]
        left, right = lifecycle(old), lifecycle(new)
        row.update({k:left.get(k, 0) + right.get(k, 0) for k in left.keys() | right.keys()})
    return result


def load_summary(buckets):
    rows = [lifecycle(row) for row in buckets.values()]
    def total(k):
        return sum(r.get(k, 0) for r in rows)

    loads = total("loads")
    if not loads:
        return {}
    n = total("lifetime_requests")
    first = total("initial_first_ms")
    steps = total("initial_decode_ms")
    ttft = total("lifetime_model_first_ms")
    elapsed = ttft + total("lifetime_decode_ms")
    stats = dict(loads=loads, requests_per_load=n/loads, first_request_fraction=loads/n,
                 first_request_ttft_ms=first/loads, first_request_ms=(first+steps)/loads,
                 mean_request_ms=elapsed/n)
    if total("load_ms"):
        stats["mean_load_ms"] = total("load_ms")/loads
    if n > loads:
        stats.update(steady_ttft_ms=(ttft-first)/(n-loads), steady_request_ms=(elapsed-first-steps)/(n-loads))
    return stats


def summary(buckets):
    if not buckets:
        return {}
    sums = {k: sum(r[k] for r in buckets.values()) for k in COUNTERS}
    n = sums["requests"]
    measured = [r for r in buckets.values() if "verify_two" in r]
    samples = sum(r.get("verify_requests", r["requests"]) for r in measured)
    widths = {k:sum(r[k] for r in measured)/samples for k in VERIFY} if samples else {}
    return dict(**load_summary(buckets), **widths, mean_fresh=sums["fresh_tokens"]/n, mean_steps=sums["decode_steps"]/n,
                follow_fraction=count({k:v for k,v in buckets.items() if k.startswith("follow")})/n,
                prompt_fraction=sums["prompt_ms"]/(sums["prompt_ms"] + sums["decode_ms"]),
                mean_first_ms=sums["model_first_ms"]/n, decode_tps=1000*sums["decode_steps"]/sums["decode_ms"])


def predict(report, buckets):
    """Use the same cost function for each observed request class and the live trial."""
    plans = report["plans"]
    base = report["baseline"]["profile"]
    goal = report["goal"]
    # A cached-only workload cannot tell us how slow a cold read will be.
    target = {"ttft":"cold", "prefill":"follow"}.get(goal, "")
    demand = sum(b["requests"] for name,b in buckets.items() if name.startswith(target))
    if not demand:
        return {}
    forecasts = {}
    for name, p in plans.items():
        if name == base:
            continue
        gain = weight = saved = 0.
        for bucket, b in buckets.items():
            n = b["requests"]
            total = b["prompt_ms"] + b["decode_ms"]
            # Per-request lengths determine live KV space. Keep traffic and
            # milliseconds at the same aggregate scale for the link model.
            turn = dict(new_tokens=b["fresh_tokens"]/n, input_tokens=(b["fresh_tokens"]+b["cached_tokens"])/n,
                        output_tokens=1+b["decode_steps"]/n, prompt_ms=b["prompt_ms"], decode_ms=b["decode_ms"],
                        expert_h2d_bytes=b["expert_h2d_bytes"], expert_prefill_bytes=b["expert_prefill_bytes"],
                        expert_demand_bytes=b.get(DEMAND, ()))
            turn.update((k, b[k]) for k in HOST_COUNTERS if k in b)
            sample = dict(turns=[turn], activity=b,
                          stats=dict(total_ms=total, sampled_tokens=b["decode_steps"]+n))
            cost = model.estimate(plans[base], p, sample, report.get("calibration", ()), goal, None)
            # Payback covers every request, even if only one class defines the goal.
            saved += total * cost["saved"]
            if not bucket.startswith(target):
                continue
            exposure = {"ttft":b["model_first_ms"], "prefill":b["prompt_ms"],
                        "decode":b["decode_ms"]}.get(goal, total)
            gain += exposure * cost["gain"]
            weight += exposure
        forecasts[name] = dict(gain=gain/weight, saved_ms=saved/count(buckets))
    return dict(**summary(buckets), weight=min(.5, demand/32), predictions=forecasts)
