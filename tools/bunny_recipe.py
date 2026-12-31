"""Bunny service v2: turn public capabilities into bounded native experiments.

Every recipe is relative to the engine default. The host owns the precision
contract, model and devices. A proposal carries none of those settings.
"""
import json


FORMAT = "bunny-proposal-v2"
MAX_CANDIDATES = 12
MAX_BYTES = 8192
PUBLIC = (
    "parallel", "context_per_lane", "prefill_window", "prefill_slice", "matmul", "graph", "sgemm",
    "batch_decode", "batch_verify", "mtp_max", "adaptive_mtp", "mtp_cost", "lookup_max", "has_nextn",
    "codec_policy", "projection_cache_bytes", "prefill_buffer_bytes", "expert_cache_slots", "decode_extra_slots",
    "resident_expert_layers", "expert_cache_bytes", "expert_full_bytes",
    "kv_format", "kv_fp16_layers", "kv_i8_layers", "kv_layers", "kv_prefix_tokens", "kv_fp16_prefix_tokens",
    "kv_bytes", "kv_f32_bytes", "kv_risk", "kv_pool_bytes",
    "max_expert_h2d_per_step", "ssd_backing_bytes", "mapped_expert_bytes", "pinned_bytes",
    "vram_bytes", "flash_prefill_split", "flash_checkpoint_tokens", "flash_turn_cache", "flash_ahead",
    "flash_preload_bytes", "ple_cache_bytes", "ple_mapping_bytes", "stages",
    "cpu_gate_slots", "cpu_gate_workers", "expert_probe",
)


def name(recipe):
    if not recipe:
        return "v2"
    return "v2:" + ",".join(f"{key}={value}" for key, value in sorted(recipe.items()))


def equivalence(plan):
    """Compare resolved execution, within one already validated owner scope."""
    body = {k: v for k, v in plan.items() if k != "bunny" and not k.startswith("bunny_")}
    return json.dumps(body, sort_keys=True, separators=(",", ":"))


def describe(anchor):
    return dict(model=anchor["model_id"], bunny_capabilities=anchor["bunny_capabilities"],
                bunny_recipe=anchor["bunny_recipe"], runtime={k: anchor[k] for k in PUBLIC if k in anchor},
                proposal=dict(format=FORMAT, max_candidates=MAX_CANDIDATES, max_bytes=MAX_BYTES,
                              relative_to="native_default"))


def validate(recipe, capabilities):
    if not isinstance(recipe, dict):
        raise ValueError("expected a recipe object")
    for key, value in recipe.items():
        if key not in capabilities:
            raise ValueError(f"unsupported action: {key}")
        if type(value) not in (int, str) or value not in capabilities[key]:
            raise ValueError(f"unsupported value for {key}: {value!r}")


def _read(path, context, capabilities):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate proposal key")
        return obj

    with path.open("rb") as src:
        raw = src.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("proposal exceeds byte limit")
    try:
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)
    except RecursionError:
        raise ValueError("nested proposal") from None
    if not isinstance(data, dict) or data.keys() != {"format", "context", "candidates"} or data["format"] != FORMAT:
        raise ValueError(f"expected {FORMAT} with context and candidates")
    if data["context"] != context:
        raise ValueError("STALE_CONTEXT: describe this model and budget again")
    rows = data["candidates"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_CANDIDATES:
        raise ValueError(f"expected 1..{MAX_CANDIDATES} candidates")
    for recipe in rows:
        validate(recipe, capabilities)
        if not recipe:
            raise ValueError("empty proposal candidate")
    return rows


def _mapped_pairs(plan, assist):
    """Quote both links before calibration. Each CPU trial has a GPU-only control."""
    actions = plan["bunny_capabilities"]
    stages = plan.get("stages", ())
    if (len(stages) != 2 or plan["parallel"] != 1 or plan.get("matmul") != "strict"
            or assist.get("codec") != "mapped" or assist.get("lookup") != 0
            or "2" not in actions.get("mtp", ()) or not any(s.get("cold_bytes") for s in stages)):
        return
    # A baseline can have no mapping yet. Let --plan verify the map and
    # the extra draft workspace before a proposal reaches the ranker.
    for stage in sorted(stages, key=lambda s: s.get("bytes", 0), reverse=True):
        owner = stage["gpu"] + 1
        if owner in actions.get("stream_owner", ()):
            fixed = dict(codec="mapped", lookup=0, mtp="2", stream_owner=owner)
            yield dict(fixed, cpu_experts=assist["cpu_experts"])
            yield fixed


def _joint(plan):
    """Try real placements on both sides of the expert residency threshold."""
    if not plan.get("kv_layers"):
        return
    actions = plan["bunny_capabilities"]
    width = plan["prefill_window"]
    widths = actions.get("window", ())
    smaller = max((w for w in widths if w < width), default=None)
    larger = min((w for w in widths if w > width), default=None)
    streamed = bool(plan.get("max_expert_h2d_per_step"))
    if streamed and smaller:
        yield dict(window=smaller)
    # The owner can authorize one additional policy. Empty recipes and
    # controls without a KV action always start with native FP32 history.
    for kv in actions.get("kv", ()):
        if kv == "f32":
            continue
        yield dict(kv=kv)
        if streamed and smaller:
            yield dict(kv=kv, window=smaller)
        if streamed and "2" in actions.get("mtp", ()) and "lookup" in actions:
            # Native balancing may remove speculation on the streamed arm.
            # Keep one comparison at identical fixed verification depth.
            control = dict(mtp="2", lookup=0, window=width)
            yield control
            yield dict(control, kv=kv)
        panels = {}
        if "auto" in actions.get("cache", ()):
            panels["cache"] = "auto"
        elif "phase" in actions.get("codec", ()):
            panels["codec"] = "phase"
        if "on" in actions.get("sgemm", ()):
            panels["sgemm"] = "on"
        # One fixed panel size and one adjacent size isolate a loss of
        # cached projections that an automatic larger allocation can cause.
        for w in (width, larger or smaller):
            if w:
                yield dict(panels, window=w)
                yield dict(panels, window=w, kv=kv)


def _paired_rt(plan, goal):
    """Compare a nearby cut and window on the same packed RT layout."""
    actions = plan["bunny_capabilities"]
    window = plan["prefill_window"]
    widths = actions.get("window", ())
    smaller = max((w for w in widths if w < window), default=None)
    larger = min((w for w in widths if w > window), default=None)
    nearby = smaller or larger
    depths = ("1", "2") if goal in ("ttft", "prefill") else ("2", "1")
    layouts = [{} if kv == "f32" else {"kv": kv} for kv in actions.get("kv", ("f32",))]

    # At each width the native allocator may change both the effective KV
    # precision and the number of retained projections. Keep depth controls.
    for width in (None, nearby):
        for layout in layouts:
            for depth in depths:
                recipe = dict(layout, codec="phase", mtp=depth)
                if width:
                    recipe["window"] = width
                yield recipe

    # Shrinking the window can shift the automatic cut by a layer, spending
    # all the released space. Also quote the original ownership boundary.
    front = plan["stages"][0]["end"]
    for cut in (front, front + 1, front - 1):
        for layout in layouts:
            yield dict(layout, codec="phase", mtp=depths[0], split=cut, window=smaller or window)
    for layout in layouts:
        yield dict(layout, codec="representation")


def _suggest(plan, goal):
    """One challenger per material change, not a product of all dimensions."""
    actions = plan["bunny_capabilities"]
    # A mixed RT pair has two fixed depths but no adaptive depth. Reserve
    # a comparison on the same packed layout before enumerating split cuts.
    fixed_rt = ("2" in actions.get("mtp", ()) and "auto" not in actions["mtp"]
                and "phase" in actions.get("codec", ()))
    if fixed_rt and plan.get("flash_turn_cache") and len(plan.get("stages", ())) == 2:
        yield from _paired_rt(plan, goal)
        return
    if fixed_rt and plan.get("mtp_max") == 1:
        for fmt in actions.get("kv", ("f32",)):
            extra = {} if fmt == "f32" else {"kv": fmt}
            yield dict(codec="phase", mtp="2", **extra)
        yield dict(codec="phase", mtp="1")
    yield from _joint(plan)
    transfer = plan.get("max_expert_h2d_per_step", 0)
    window = plan["prefill_window"]
    widths = sorted(actions.get("window", ()))
    if plan.get("flash_ahead"):
        # Each tile size changes how many layers fit. Let the allocator move
        # the cut instead of forcing a four-layer jump on two full GPUs.
        nearby = [w for w in (window//2, window*2, window//4, window*4) if w in widths]
        for width in nearby[:2]:
            yield dict(window=width)
        return
    decode = goal == "decode"
    lookup = {"lookup": plan["lookup_max"]} if "lookup" in actions else {}
    if transfer:
        # First ask whether an entire transfer or synchronization can disappear.
        policies = actions.get("codec", ())
        if "phase" in policies and "mapped" not in policies and plan["codec_policy"] != "phase":
            yield {"codec": "phase"}
        assist = {}
        slots = actions.get("cpu_experts", ())
        if slots:
            # Preserve the established host quota as a control when the
            # allocator also exposes a larger pool.
            assist = dict(codec="mapped" if "mapped" in policies else "phase",
                          cpu_experts=4 if 4 in slots else max(slots))
            if "lookup" in actions:
                assist["lookup"] = 0
            if "mtp" in actions:
                assist["mtp"] = "0"
        prefer_draft = goal not in ("ttft", "prefill")
        if prefer_draft:
            yield from _mapped_pairs(plan, assist)
        if "stream_owner" in actions:
            # Compare keeping the same grants but serving misses from the
            # other link. Let the native planner pick the cut and order.
            current = [s["gpu"] + 1 for s in plan["stages"] if s.get("cold_bytes")]
            for owner in actions["stream_owner"]:
                if current != [owner]:
                    yield dict(assist, stream_owner=owner)
        if assist:
            yield assist
            if not prefer_draft:
                yield from _mapped_pairs(plan, assist)
            if assist["codec"] == "phase" and "on" in actions.get("sgemm", ()) and not decode:
                fused = dict(assist, sgemm="on")
                stages = plan.get("stages", ())
                if (plan["parallel"] == 1 and len(stages) == 1 and stages[0].get("cold_bytes")
                        and "mtp" not in actions and 3072 in widths):
                    yield dict(fused, cpu_experts=max(slots), window=3072)
                    # Preflight while the device is free. The first measured read
                    # determines which of these windows can remove a sweep.
                    for width in widths:
                        if width > 3072:
                            yield dict(fused, window=width)
                if not plan.get("sgemm"):
                    yield fused
                    if window * 2 in widths:
                        yield dict(fused, window=window*2)
        for policy in ("mapped", "adaptive", "residency", "elastic"):
            if policy in actions.get("codec", ()) and policy != plan["codec_policy"]:
                yield {"codec": policy}
        if plan.get("mtp_max"):
            yield dict(mtp="0", **({"lookup": 0} if "lookup" in actions else {}))
    if plan["parallel"] > 1:
        if goal == "ttft":
            yield dict(slice=32)
        yield dict(batch="decode" if plan.get("batch_verify") else "verify")
        yield dict(slice=256)
    wide = {}
    if widths and widths[-1] > window:
        wide["window"] = widths[-1]
    if not transfer and "auto" in actions.get("cache", ()) and not plan.get("projection_cache_bytes"):
        wide["cache"] = "auto"
    if "on" in actions.get("sgemm", ()) and not plan.get("sgemm"):
        wide["sgemm"] = "on"
    if wide and not decode:
        yield wide
    if not transfer:
        if "cost" in actions.get("mtp", ()):
            yield dict(mtp="cost", **lookup)
        if not plan.get("adaptive_mtp"):
            yield dict(mtp="auto", **lookup)
        if plan.get("mtp_max", 0) > 1:
            yield dict(mtp="2" if plan.get("adaptive_mtp") else "1", **lookup)
        if plan.get("lookup_max", 0) < 15:
            yield dict(lookup=15)
        if "representation" in actions.get("codec", ()) and "cache" not in actions:
            yield dict(codec="representation")
    if wide and (decode or len(wide) > 1):
        yield wide if decode else {k: v for k, v in wide.items() if k != "window"}
    if widths and window > widths[0]:
        yield dict(window=max(w for w in widths if w < window))
    if widths and window < widths[-1]:
        yield dict(window=widths[-1])
    # Fixed cuts always put owner GPU 0 first. The native allocator may
    # have reversed the order. Preserve layer counts for the order control.
    stages = plan.get("stages", ())
    if "split" in actions and len(stages) == 2:
        first, last = stages
        primary = first if first["gpu"] == 0 else last
        count = primary["end"] - primary["begin"]
        if primary is last:
            yield dict(split=count)
        stride = max(1, last["end"] // 12)
        yield dict(split=count + stride)
        yield dict(split=count - stride)


def propose(anchor, goal, proposal, context, fixed=None):
    capabilities = anchor["bunny_capabilities"]
    if proposal is not None:
        rows = _read(proposal, context, capabilities)
    else:
        rows = (r for r in _suggest(anchor, goal) if r and
                all(v in capabilities.get(k, ()) for k, v in r.items()))
    if fixed:
        # These settings belong to the deployment, including after a rollback.
        validate(fixed, capabilities)
        rows = (r | fixed for r in rows if all(r.get(k, v) == v for k, v in fixed.items()))
    return list(dict.fromkeys(map(name, rows)))[:MAX_CANDIDATES]
