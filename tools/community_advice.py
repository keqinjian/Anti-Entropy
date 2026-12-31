"""Rank reviewed Qwen4 observations for a local trial. Never apply a layout."""
from collections import defaultdict
from itertools import accumulate
from math import isfinite, log2
from statistics import median

if __package__:
    from . import bunny_transfer as transfer, observation, studio_partition, studio_runtime as native
else:
    import bunny_transfer as transfer
    import observation
    import studio_partition
    import studio_runtime as native


def _effects(report):
    # The trial contract requires the same number of fresh and generated tokens
    # on both sides, so time ratios equal the corresponding throughput ratios.
    fresh, follow = report["cases"]

    def ratio(key, turns):
        a, b = (sum(row[side][key] for row in turns) for side in ("base", "candidate"))
        return a / b

    ratios = dict(complete=ratio("total_ms", report["cases"]), decode=ratio("decode_ms", report["cases"]),
                  ttft=ratio("ttft_ms", [fresh]), follow_ttft=ratio("ttft_ms", [follow]),
                  first_prefill=ratio("prompt_ms", [fresh]), prefill=ratio("prompt_ms", [follow]))
    pair = dict(ratios=ratios, regression=min(ratios.values()) < .95)
    effects = transfer._effects(pair)
    if report["action"].keys() <= {"mtp", "lookup"}:
        anchor = {"verification": {"batches": report["base_batches"]}}
        effects["decode_effect"] = transfer._draft_vote(anchor, pair)
    return effects


def prior(records):
    """At most one vote per coarse context and change, including negative results."""
    groups = defaultdict(list)
    for report in records:
        if report["kind"] != "paired":
            continue
        observation.validate(report)
        cards = list(map(transfer._arch, report["sm"]))
        context = dict(report["context"], goal="complete", workload=report["workload"], lanes="one",
                       gpu=cards[0], helper=cards[1] if len(cards) == 2 else "none")
        groups[tuple(sorted(context.items())), tuple(sorted(report["action"].items()))].append(_effects(report))
    rows = []
    for (context, action), votes in sorted(groups.items()):
        # Without a machine identifier, repeated uploads cannot establish
        # independent support. Conflicting signs cancel instead of multiplying.
        effects = {k: votes[0][k] if all(v[k] == votes[0][k] for v in votes) else "tie" for k in transfer.EFFECTS}
        counts = dict.fromkeys(transfer.COUNTS, 0)
        counts[effects["complete_effect"]] = 1
        rows.append(dict(context, action=dict(action), **effects, **counts))
    return transfer._check(dict(format=transfer.FORMAT, rows=rows)) if rows else None


def _local(config, devices, calibration):
    grants = config["gpus"]
    order = [g["gpu"] for g in grants]
    inventory = {d["gpu"]: d for d in devices}
    if not order or len(set(order)) != len(order) or not set(order) <= inventory.keys():
        return
    cards = [inventory[i] for i in order]
    caps = [min(g["vram_mib"], native.gpu_budget_mib(d, config["reserve_mib"]))
            for g, d in zip(grants, cards)]
    if calibration:
        ids = [row.get("gpu") for row in calibration]
        if ids not in (order, list(range(len(order))), [None] * len(order)):
            return
        if any(row["sm"] != d["sm"] for row, d in zip(calibration, cards)):
            return
    return cards, caps


def _distance(report, config, cards, caps, calibration):
    """Match the slowest link as well as aggregate capacity, in grant order."""
    b = report["benchmark"]
    if (len(report["gpus"]) != len(cards) or report["cores"] > config["cores"]
            or any(b[k] > config[k] for k in ("ram_mib", "pinned_mib"))):
        return
    fields = ["device_gbps", "fp32_tflops"]
    if len(cards) > 1 or b["resident"] < 40:
        fields.append("copy_gbps")
    distance = 0.
    for i, (card, other, cap, grant) in enumerate(zip(cards, report["gpus"], caps, b["grants_mib"])):
        if card["sm"] != other["sm"] or grant > cap or cap > 1.5 * grant:
            return
        distance = max(distance, log2(cap / grant))
        if not calibration:
            name = observation.gpu_name(card.get("name", ""))
            if name == "NVIDIA GPU" or name != other["name"]:
                return
            continue
        # A close memory rate cannot compensate for a much slower host link
        # on a split or streamed model. A resident single GPU needs no such link.
        for key in fields:
            local, remote = calibration[i].get(key), other.get(key)
            if not local or not remote or not isfinite(local) or local <= 0:
                return
            gap = abs(log2(local / remote))
            if gap > .5:  # at most half a doubling on each measured axis
                return
            distance = max(distance, gap)
    return distance


def _cohort(report):
    # Only compare total times for identical amounts of work. Different
    # generation lengths and cache hits can dwarf the effect of moving a cut.
    b = report["benchmark"]
    work = tuple((c["input_tokens"], c["cached_tokens"], c["output_tokens"]) for c in b["cases"])
    hardware = tuple((g["name"], g["sm"], g["vram_mib"]) for g in report["gpus"])
    return (report["engine"], report["platform"], hardware, report["cores"], tuple(b["grants_mib"]),
            b["ram_mib"], b["pinned_mib"], b["window"], b["mtp"], b["lookup"], b["resident"], work)


def advise(records, config, devices, calibration):
    """Use validated reports only. Return evidence and an optional cut to preview."""
    opts = config.get("inference", {})
    if (config["context"] != observation.CONDITIONS["context"] or config["max_tokens"] < 128 or config["parallel"] != 1
            or config.get("kv_format", "f32") != "f32" or config.get("codec_policy", "baseline") != "baseline"
            or config.get("model_id", native.QWEN) != native.QWEN or config.get("matmul", "strict") != "strict"
            or opts.get("model_id", native.QWEN) != native.QWEN or opts.get("matmul", "strict") != "strict"):
        return
    local = _local(config, devices, calibration)
    if not local:
        return
    cards, caps = local
    cohorts = defaultdict(list)
    seen = set()
    for report in records:
        if report["kind"] != "benchmark":
            continue
        b = report["benchmark"]
        if any(b[k] != v for k, v in observation.CONDITIONS.items()):
            continue
        distance = _distance(report, config, cards, caps, calibration)
        if distance is None:
            continue
        metrics = observation.metrics(report)
        if metrics["passed"] != 2:
            continue
        digest = observation.digest(report)
        if digest not in seen:
            seen.add(digest)
            cohorts[_cohort(report)].append((distance, b, metrics))
    if not cohorts:
        return

    # Compare hardware before speed. At the same distance prefer this release,
    # then coverage. Don't mix times across engine versions.
    key = min(cohorts, key=lambda k: (median(d for d, _, _ in cohorts[k]), k[0] != observation.ENGINE,
                                     -len(cohorts[k]), k))
    layouts = defaultdict(list)
    for _, b, metrics in cohorts[key]:
        layouts[tuple(b["layers"])].append(metrics)
    layers = min(layouts, key=lambda k: (len(layouts[k]) == 1, median(m["total_ms"] for m in layouts[k]), k))
    rows = layouts[layers]
    times = {k: median(row[k] for row in rows) for k in ("prefill", "decode", "total_ms", "ttft_ms")}
    b = cohorts[key][0][1]
    label = "标定结果相近" if calibration else "型号相同"
    sample = "单次实测" if len(rows) == 1 else f"{len(rows)} 份实测的中位数"
    message = (f"社区中{label}的设备用 {key[0]} 通过了两道标准题。{sample}，合计 {times['total_ms']/1000:.2f} 秒，"
               f"平均首字 {times['ttft_ms']:.0f} 毫秒，"
               f"预填 {times['prefill']:.0f}、解码 {times['decode']:.1f} 词元/秒。")
    cuts = None
    candidate = list(accumulate(layers))[:-1]
    if len(cards) == 1:
        message += (f"显存限额 {b['grants_mib'][0]/1024:g} GiB，常驻专家 {b['resident']}/40 层，"
                    f"预填窗口 {b['window']}，MTP {b['mtp']}。")
        if calibration:
            gaps = [sum(c["decode_ms"] - c["prompt_ms"] for c in bench["cases"])
                    for _, bench, _ in cohorts[key]]
            stage = "解码" if median(gaps) > 0 else "预填"
            message += f"这组题可优先对照本机的{stage}速度。"
    if not calibration:
        message += "请先标定本机显卡，再筛选待测方案。"
    elif (len(cards) in (3, 4) and b["resident"] == 40 and config["goal"] == "balanced"
          and opts.keys() <= {"model_id", "matmul", "mtp", "lookup"}
          and opts.get("mtp", "engine") == "engine" and opts.get("lookup") is None
          and all(n * studio_partition.EXPERT_LAYER <= grant << 20 for n, grant in zip(layers, b["grants_mib"]))
          and native.valid_cuts(candidate, 2)):
        cuts = candidate
        message += f"按选卡顺序，候选切点为 {'、'.join(map(str, cuts))}。请先在本机预览并对照实测。"
    return dict(matched=len(cohorts[key]), samples=len(rows), message=message, cuts=cuts, **times)
