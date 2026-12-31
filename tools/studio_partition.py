"""Rank fixed Qwen4 stage boundaries for a second native preview."""
from functools import cache
from itertools import combinations
from math import isfinite

if __package__:
    from . import studio_runtime as native
else:
    import studio_runtime as native


LAYERS = 40
EXPERT_LAYER = 3 * 210 * 2048 * 512  # 256 Q6_K experts, 630 MiB
RESIDUAL = 8192 * 4  # FP32 bytes per row crossing a host bridge


def eligible(config, plan):
    """Same strict execution contract for the native, fixed and single-card layouts."""
    return bool(plan and plan.get("model_id") == native.QWEN and 3 <= len(config["gpus"]) <= 4
                and config["context"] >= 4096 and config["max_tokens"] >= 128
                and config["parallel"] == 1 and config["codec_policy"] == "baseline"
                and config.get("kv_format", "f32") == "f32" and config["goal"] == "balanced"
                and (not config["inference"] or (config["inference"].get("stage_cuts")
                     and config["inference"].get("mtp") == "engine" and config["inference"].get("lookup") is None)))


def preserves(base, candidate):
    """Check the realized layout, including any fallback chosen by the allocator."""
    def cold(plan):
        return sum(s.get("cold_bytes", 0) for s in plan["stages"])

    return (candidate.get("matmul", "strict") == base.get("matmul", "strict")
            and candidate.get("codec_policy", "baseline") == base.get("codec_policy", "baseline")
            and candidate["resident_expert_layers"] >= base["resident_expert_layers"]
            and candidate["prefill_window"] >= base["prefill_window"]
            and candidate.get("mtp_max") == base.get("mtp_max")
            and candidate.get("lookup_max") == base.get("lookup_max")
            and candidate.get("ssd_backing_bytes", 0) <= base.get("ssd_backing_bytes", 0)
            and cold(candidate) <= cold(base))


def fixed(config, cuts):
    opts = dict(model_id=native.QWEN, mtp="engine", lookup=None) | config.get("inference", {})
    return dict(config, inference=dict(opts, stage_cuts=cuts))


def _cards(config, devices, measurements):
    grants = config["gpus"]
    order = [g["gpu"] for g in grants]
    if (not measurements or len(measurements) != len(order) or len(set(order)) != len(order)
            or not all(isinstance(m, dict) for m in measurements)):
        return
    # CUDA_VISIBLE_DEVICES gives the calibrator local ordinals in grant order.
    ids = [m.get("gpu") for m in measurements]
    if ids not in (order, list(range(len(order))), [None] * len(order)):
        return
    inventory = {d["gpu"]: d for d in devices}
    cards = {}
    for grant, sample in zip(grants, measurements):
        gpu = grant["gpu"]
        card = inventory.get(gpu)
        if not card or sample.get("sm", card.get("sm")) != card.get("sm"):
            return
        rates = [sample.get(k) for k in ("fp32_tflops", "device_gbps", "copy_gbps")]
        if not all(type(x) in (int, float) and isfinite(x) and x > 0 for x in rates):
            return
        available = native.gpu_budget_mib(card, config["reserve_mib"])
        cap = min(available, grant["vram_mib"]) << 20
        cards[gpu] = (cap, *rates)
    return cards


def _cost(config, plan, cards):
    """Return time in ms for the selected goal, calibrated by local rates."""
    goal = config["goal"]
    window = min(plan["prefill_window"], config["context"] - config["max_tokens"])
    # The native balanced prior prices fill/drain and up to two more waves.
    tiles = min(3, (config["context"] - config["max_tokens"]) // window)
    coverage = 1 - (1 - 8 / 256) ** window
    tail = 2 if plan.get("mtp_max") and plan.get("sgemm") and window >= 512 else .5

    def score(order, ends, cold):
        fill = peak = decode = bridge = 0.
        for i, (gpu, a, b, missing) in enumerate(zip(order, (0, *ends), ends, cold)):
            _, compute, memory, copy = cards[gpu]
            # Qwen4 A3B roofline: one multiply-add per active parameter in
            # prefill, about one byte per weight in decode. Mirror the native
            # attention work premium every fourth layer and the draft tail.
            work = b - a + .25 * (b // 4 - a // 4) + (tail if b == LAYERS else 0)
            params = 3e9 * work / (LAYERS + .25 * (LAYERS // 4) + tail)
            # cold_bytes is capacity, not traffic. Price uniform 8-of-256
            # routing separately for a cold tile and for one generated token.
            transfer = missing / (copy * 1e6)
            tile = window * 2 * params / (compute * 1e9) + transfer * coverage
            fill += tile
            peak = max(peak, tile)
            decode += params / (memory * 1e6) + transfer * (8 / 256)
            # Each boundary makes two host transfers. H2D is a proxy for D2H.
            bridge += ((i > 0) + (b < LAYERS)) * RESIDUAL / (copy * 1e6)
        if goal == "decode":
            return decode + bridge
        # qwen_pipeline overlaps a resident pair with two issuers, or a
        # resident longer chain. A streamed pair runs the two stages in turn.
        if any(cold) or (len(order) == 2 and config["cores"] < 2):
            peak = fill
        if goal in ("prefill", "throughput"):
            return peak + window * bridge
        if goal == "ttft":
            return fill + window * bridge
        prompt = fill + (tiles - 1) * peak + tiles * window * bridge
        return prompt + (config["max_tokens"] - 1) * (decode + bridge)

    workload = {"decode": "每个词元的生成", "ttft": "首个预填窗口",
                "prefill": "连续预填", "throughput": "连续预填"}
    return score, workload.get(goal, f"输入 {tiles * window:,}、输出 {config['max_tokens']:,} 个词元的请求")


def _estimate(order, cuts, before, after, workload, min_gain):
    gain = 1 - after / before
    if not cuts or gain < min_gain:
        return
    routes = "、".join(f"GPU {gpu} 分配 {b - a} 层"
                      for gpu, a, b in zip(order, (0, *cuts), (*cuts, LAYERS)))
    return dict(cuts=list(cuts), gpu_order=order, gain=gain, before_ms=before, after_ms=after,
                reason=f"{routes}。按本机实测算力和带宽估算，{workload}耗时可缩短约 {gain:.0%}。")


def reprice(config, plan, candidate, devices, measurements, *, min_gain=.05):
    """Replace projected cache capacities with per-stage native allocations."""
    cards = _cards(config, devices, measurements)
    if not cards or not preserves(plan, candidate):
        return
    score, workload = _cost(config, plan, cards)

    def quote(stages):
        return score([s["gpu"] for s in stages], [s["end"] for s in stages],
                     [s.get("cold_bytes", 0) for s in stages])

    actual = candidate["stages"]
    return _estimate([s["gpu"] for s in actual], [s["end"] for s in actual[:-1]],
                     quote(plan["stages"]), quote(actual), workload, min_gain)


def suggest(config, plan, devices, measurements, *, min_gain=.05):
    """Propose one split in grant order. The engine must recheck its actual layout."""
    stages = plan.get("stages", [])
    n = len(stages)
    math = plan.get("matmul", "strict")
    boost = n == 2 and math in native.MIXED and native.matmul(config) == math
    policy = plan.get("codec_policy", "baseline")
    allowed = ("baseline", "phase") if boost else ("baseline",)
    if (plan.get("model_id") != native.QWEN or not 2 <= n <= 4 or len(config["gpus"]) != n
            or plan.get("prefill_helper") or plan.get("replicas") or config["parallel"] != 1
            or (math != "strict" and not boost) or policy not in allowed
            or config.get("codec_policy", "baseline") != policy
            or config.get("inference", {}).get("stage_cuts") or not plan.get("prefill_window")):
        return
    cards = _cards(config, devices, measurements)
    if not cards:
        return
    order = list(cards)
    prior = [s["gpu"] for s in stages]
    ends = tuple(s["end"] for s in stages)
    if ((prior != order and (n != 2 or prior != order[::-1])) or ends[-1] != LAYERS or ends[0] < 2
            or any(s["begin"] != a or a >= s["end"] or not 0 < s["bytes"] <= cards[s["gpu"]][0]
                   for s, a in zip(stages, (0, *ends)))):
        return
    cold = [s.get("cold_bytes", 0) for s in stages]
    if (n > 2 and any(cold)) or any(s.get("slots") and not c for s, c in zip(stages, cold)):
        return
    score, workload = _cost(config, plan, cards)
    before = score(prior, ends, cold)

    # Anchor each logical segment at its admitted footprint, retaining its
    # input/output tables and fixed workspace when the engine had reversed a pair.
    full = [s["bytes"] + c for s, c in zip(stages, cold)]
    kv = plan.get("kv_bytes", 0)
    step = max(EXPERT_LAYER, (sum(full) - kv - plan.get("projection_cache_bytes", 0)) / LAYERS)
    backing = sum((s["end"] - s["begin"]) * EXPERT_LAYER for s, c in zip(stages, cold) if c)
    ram = (config["ram_mib"] - 256) * 2**20 - plan.get("peak_pinned_bytes", 0)

    @cache
    def deficit(i, a, b):
        s = stages[i]
        added = (b - a) - (s["end"] - s["begin"])
        banks = (b // 4 - a // 4) - (s["end"] // 4 - s["begin"] // 4)
        demand = full[i] + added * step + banks * kv / (LAYERS // 4)
        missing = max(0, demand - cards[order[i]][0])
        # Never introduce streaming into a resident plan. Leave at least
        # one complete expert panel on each streaming GPU.
        if missing and (not backing or missing > (b - a - 1) * EXPERT_LAYER):
            return None
        return missing

    best, chosen = before, None
    for cuts in combinations(range(2, LAYERS), n - 1):
        target = (*cuts, LAYERS)
        if prior == order and target == ends:
            continue
        gaps = [deficit(i, a, b) for i, (a, b) in enumerate(zip((0, *cuts), target))]
        # A faster link can hide lost cache in the timing estimate. Exclude
        # cuts the native comparison would reject so the next cut can win.
        if None in gaps or sum(gaps) > sum(cold):
            continue
        # Each streamed segment needs its whole backing, including cached experts.
        host = sum((b - a) * EXPERT_LAYER for a, b, gap in zip((0, *cuts), target, gaps) if gap)
        if host > max(backing, ram):
            continue
        cost = score(order, target, gaps)
        if cost < best:
            best, chosen = cost, cuts

    return _estimate(order, chosen, before, best, workload, min_gain)
