"""Price alternative weight placements on the measured request.

Times in ms. A stage's cold bytes describe capacity, never PCIe traffic.
Use them to redistribute the observed misses, then charge each device
at its own measured rate. Unknown data leaves the conventional prior intact.
"""


def resident(plan):
    """A fully loaded Flash graph can still have a backing file."""
    stages = plan.get("stages")
    return bool(stages and plan.get("max_expert_h2d_per_step") == 0
                and not plan.get("mapped_expert_bytes")
                and plan.get("expert_cache_bytes", 0) >= plan.get("expert_full_bytes", 0)
                and plan.get("resident_expert_layers") == max(s["end"] for s in stages))


def resident_via_embedding(plan):
    """The mapped input table can free the last few MiB needed by the experts."""
    return (plan.get("model_id") == "qwen4-35b-a3b" and plan.get("matmul") in ("guarded", "staged")
            and plan.get("mapped_embedding_bytes", 0) > 0 and not plan.get("cpu_gate_slots")
            and len(plan.get("stages", ())) == 1 and resident(plan))


def decode_slots(plan):
    """Upper bound at empty history. The KV loan shrinks as the history fills."""
    return (plan.get("expert_cache_slots", 0) + plan.get("decode_extra_slots", 0)
            + sum(s.get("kv_loan_slots", 0) for s in plan.get("stages", ())))


def allocation(base, plan):
    """Differences between two independently admitted plans, in physical bytes."""
    if not base.get("kv_layers") or not plan.get("kv_layers"):
        return
    def delta(key):
        return plan.get(key, 0) - base.get(key, 0)
    result = dict(kv_format=plan["kv_format"], kv_risk=plan.get("kv_risk"), kv_fp16_layers=plan["kv_fp16_layers"],
                  kv_i8_layers=plan.get("kv_i8_layers", 0), kv_prefix_tokens=plan.get("kv_prefix_tokens"),
                  kv_fp16_prefix_tokens=plan.get("kv_fp16_prefix_tokens", 0),
                  resident=resident(plan), mtp_delta=delta("mtp_max"),
                  residency_change=int(resident(plan)) - int(resident(base)),
                  vram_delta_bytes=delta("vram_bytes"), projection_delta_bytes=delta("projection_cache_bytes"),
                  window_delta=delta("prefill_window"), permanent_slot_delta=delta("expert_cache_slots"),
                  empty_decode_slot_delta=decode_slots(plan) - decode_slots(base))
    if "kv_bytes" in plan and "kv_bytes" in base:
        result["kv_delta_bytes"] = delta("kv_bytes")
        result["kv_saved_vs_f32_bytes"] = plan["kv_f32_bytes"] - plan["kv_bytes"]
        # Both arms retain every expert and the graph. One spends spare
        # memory on projections, the other buys back speculative decoding.
        if (base.get("mtp_max") == 0 and base["kv_format"] == "f32" and base.get("graph") and plan.get("graph")
                and result["resident"] and not result["residency_change"]):
            if result["kv_delta_bytes"] < 0 and result["mtp_delta"] > 0:
                result["comparison"] = "kv_mtp"
            elif plan["kv_format"] == "f32" and not result["mtp_delta"] and result["projection_delta_bytes"] > 0:
                result["comparison"] = "f32_projection"
    if "expert_full_bytes" in plan:
        result["expert_cache_delta_bytes"] = delta("expert_cache_bytes")
        result["expert_gap_bytes"] = max(0, plan["expert_full_bytes"] - plan["expert_cache_bytes"])
    else:
        result["expert_gap_bytes"] = sum(s.get("cold_bytes", 0) for s in plan["stages"])
    return result


def complement(report, first, choices):
    """Spend a second probe on the other use of VRAM, without predicting a win."""
    if (report.get("search") != "active" or report["goal"] in ("prefill", "ttft")
            or report.get("history", {}).get("screening")):
        return
    arm = (first or {}).get("comparison")
    if not arm:
        return
    for i, (name, budget) in enumerate(choices):
        other = (budget or {}).get("comparison")
        if not i and other != arm:
            return  # Already diverse, keep the current order.
        if other and other != arm:
            return name


def _links(plan, devices):
    links = []
    for stage in plan.get("stages", ()):
        cold = stage.get("cold_bytes", 0)
        if not cold:
            continue
        index = stage["gpu"]
        if index >= len(devices) or not devices[index].get("copy_gbps"):
            return None
        links.append((index, cold, devices[index]))
    return links


def _slot_bytes(plan):
    """Price reusable slots only; permanently resident layers have no misses."""
    slots = sum(s.get("slots", 0) for s in plan["stages"])
    if not slots:
        return 0.
    layers = sum(s["end"] - s["begin"] for s in plan["stages"])
    full = plan.get("expert_full_bytes", 0)
    fixed = full * plan.get("resident_expert_layers", 0) / layers
    return max(0, plan.get("expert_cache_bytes", 0) - fixed) / slots


def _decode_links(plan, devices):
    links = _links(plan, devices)
    if not links:
        return []
    stages = {s["gpu"]: s for s in plan["stages"]}
    slot = _slot_bytes(plan)
    result = []
    for gpu, cold, device in links:
        stage = stages[gpu]
        # Flash allocates one expert stripe over the stage. Qwen4 shares a
        # single directory across layers, each slot holds one expert.
        size = slot
        if plan.get("expert_probe") == "iq3" and plan.get("expert_full_bytes") and stage.get("slots"):
            full = plan["expert_full_bytes"]
            layers = sum(s["end"] - s["begin"] for s in stages.values())
            size = max(0, full * (stage["end"] - stage["begin"]) / layers - cold) / stage["slots"]
        rate = device["copy_gbps"]
        if plan.get("mapped_expert_bytes") and device.get("mapped_gbps"):
            rate = device["mapped_gbps"]
        result.append((gpu, cold, size * stage.get("decode_extra_slots", 0),
                       size * stage.get("kv_loan_slots", 0), rate * 1e6))
    return result


def decode_transfer(base, plan, turns, devices):
    """Redistribute measured decode misses over each layout's own links.

    Two cuts with identical cold bytes may quote very different worst-case
    bytes per step. Only the observed misses are on the wire. Price each
    turn near its midpoint as KV growth reclaims temporary cache slots.
    """
    if not devices or not base.get("expert_probe"):
        return
    old, new = (_decode_links(p, devices) for p in (base, plan))
    if not old or not new:
        return
    context = base.get("context_per_lane", 0)
    wire = saved = traffic = elapsed = 0.
    for turn in turns:
        total = turn.get("decode_ms", 0)
        if not total or "expert_prefill_bytes" not in turn:
            continue
        moved = turn.get("expert_h2d_bytes", 0) - turn["expert_prefill_bytes"]
        if moved <= 0:
            continue
        used = turn.get("input_tokens", 0) + turn.get("output_tokens", 0) / 2
        free = max(0., 1 - used / context) if context and used else 0.

        def price(links):
            gap = time = 0.
            for _, cold, work, loan, rate in links:
                missing = max(0., cold - work - loan * free)
                gap += missing
                time += missing / rate
            return gap, time

        gap, before = price(old)
        if not gap:
            continue
        after = price(new)[1]
        scale = min(moved / gap, total / before)
        wire += scale * before
        saved += scale * (before - after)
        traffic += moved
        elapsed += total
    if wire:
        return dict(devices=[link[0] for link in new], observed_bytes=int(traffic),
                    reference_dma_ms=wire, saved_ms=saved, exposure=wire/elapsed)


def _service(dma_ms, bins, rates, link):
    """Feed cheapest measured host jobs up to the CPU/DMA intersection.

    Offloading x bytes lowers the transfer time by x/link and raises
    parallel host time by x/rate. One host pool serves a streaming stage.
    This is an overlap ceiling. Work under other compute may be hidden.
    """
    host_ms = offload = 0.
    for rate, size in sorted(zip(rates, bins), reverse=True):
        if rate <= 0 or host_ms >= dma_ms:
            break
        take = min(size, (dma_ms - host_ms) * 1e6 / (1/link + 1/rate))
        offload += take
        dma_ms -= take / (1e6 * link)
        host_ms += take / (1e6 * rate)
    return max(dma_ms, host_ms), offload


def estimate(base, plan, turns, devices, goal):
    if not devices or not turns or not base.get("expert_probe"):
        return None
    old, new = (_links(p, devices) for p in (base, plan))
    if not old or new is None:
        return None
    capacity = sum(size for _, size, _ in old)
    # Prefill transfers use the copy link. Decode has its own mapped path.
    cost = sum(size / d["copy_gbps"] for _, size, d in old) / (1e6 * capacity)
    assisted = bool(plan.get("cpu_gate_slots")) and not base.get("cpu_gate_slots")
    # A deployment may already offload experts. Returning them to the GPU
    # replaces activation traffic with one packed weight per expert window.
    retired = (_slot_bytes(base) if base["expert_probe"] == "q6" and base.get("cpu_gate_slots")
               and not plan.get("cpu_gate_slots") and any(t.get("expert_cpu_prefill") for t in turns) else 0.)
    if not assisted and not retired and [(i, n) for i, n, _ in old] == [(i, n) for i, n, _ in new]:
        return None

    tier = sum(s.get("host_cache_bytes", 0) for s in plan.get("stages", ()))
    warm = sum(s.get("host_cache_bytes", 0) for s in base.get("stages", ()))

    def measure(turn, prior):
        traffic = turn.get("expert_prefill_bytes", 0)
        bins = turn.get("expert_demand_bytes", ())
        total = turn.get("prompt_ms", 0)
        before, after, offload = traffic * cost, 0., 0.
        if retired:
            before += turn.get("expert_cpu_wire_bytes", 0) * cost
            traffic += turn.get("expert_cpu_prefill", 0) * retired
        for _, size, device in new:
            link = device["copy_gbps"]
            weight = size / capacity
            time = weight * traffic / (1e6 * link)
            if assisted and len(new) == 1 and bins and traffic:
                # Last bin is 17+ visits and is never eligible. Tiered
                # plans can use only complete experts already in host RAM.
                eligible = traffic
                if tier:
                    # An unprovisioned baseline cannot have host hits.
                    # Price only the part warmed by earlier turns, capped
                    # by tier capacity. Never count the current upload.
                    eligible = (min(traffic, turn.get("expert_host_hit_bytes", 0)) if warm
                                else traffic * min(1., min(prior, tier) / size))
                scale = weight * eligible / max(1, sum(bins))
                rates = device.get("expert_gbps", ())
                if tier:
                    rates = rates[:3]
                time, offload = _service(time, [x*scale for x in bins[:-1]], rates, link)
            after += time
        # Preserve the observed fraction of exposed traffic if DMA alone
        # would already exceed the reference wall time.
        return total, min(total, before), (before - after) * min(1., total/before) if before else 0., offload

    samples, prior = [], 0
    for turn in turns:
        samples.append(measure(turn, prior))
        prior += turn.get("expert_prefill_bytes", 0)
    prompt, wire, saved, offload = map(sum, zip(*samples))
    if not prompt or not wire:
        return None
    def fraction(sample):
        return sample[2] / max(1, sample[0])
    first, last = fraction(samples[0]), fraction(samples[-1])
    target = {"ttft": first, "prefill": last, "balanced": (first+last)/2}.get(goal, saved/prompt)
    price = dict(devices=[i for i, _, _ in new], reference_dma_ms=wire, saved_ms=saved,
                 cpu_ceiling_bytes=round(offload), exposure=wire/prompt,
                 prefill=saved/prompt, target=target)
    if retired:
        price["restored_weight_bytes"] = round(retired * sum(t.get("expert_cpu_prefill", 0) for t in turns))
    return price
