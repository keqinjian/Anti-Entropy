"""Select measurements, never approve a plan. All timings are milliseconds.

Anchor to the local screening request. Model changes to its exposed work,
then update overlapping predictions after each paired run. The uncertainty
scales below are exploration budgets, not statistical guarantees.
"""
from hashlib import sha256
import json
from math import ceil, copysign, sqrt
from statistics import harmonic_mean

if __package__:
    from . import bunny_placement as placement
    from . import bunny_recipe as recipe
else:
    import bunny_placement as placement
    import bunny_recipe as recipe


MARGIN = .03  # The service review requires a 1.03x improvement on each holdout.


def clip(x, bound):
    return min(bound, max(-bound, x))


def speed(saved):
    return 1 / (1 - clip(saved, .5)) - 1


def split_cost(plan, devices, field):
    stages = plan.get("stages", ())
    if not stages or len(stages) != len(devices) or not all(d.get(field) for d in devices):
        return None
    # A serial pass visits every layer. The alternative pipeline estimate
    # assumes enough panels to keep all stages busy.
    times = [(s["end"] - s["begin"]) / devices[s["gpu"]][field] for s in stages]
    return sum(times), max(times)


def draft_cost(plan, hit, depth, observations):
    # Reach by depth under the same Beta(1,1) prior used for the first
    # proposal. E[p²] != E[p]² on a fresh machine with no draft samples.
    k = plan.get("mtp_max", 0)
    if plan.get("adaptive_mtp"):
        k = min(k, depth)
    reach = moment = 1.
    for i in range(ceil(k)):
        moment *= (hit * observations + i) / (observations + i) if observations else hit
        reach += moment * min(1, k - i)
    return (1 + .25 * k) / reach


def fixed_depth(base, plan, turns, work):
    """Price a fixed verifier using the current dialogue's adaptive batches."""
    depth = plan.get("mtp_max")
    if (not base.get("adaptive_mtp") or plan.get("adaptive_mtp") or base.get("mtp_max") != 2
            or depth not in (1, 2) or base.get("lookup_max") != plan.get("lookup_max")
            or not work.get("confidence")):
        return
    rows = [c for t in turns for c in t.get("draft_cost", ()) if c["batches"]]
    if {c["depth"] for c in rows} != {1, 2}:
        return
    def by_depth(key):
        return [sum(c[key] for c in rows if c["depth"] == d) for d in (1, 2)]
    n, v, hits, ms = map(by_depth, ("batches", "verified", "accepted", "elapsed_ms"))
    # A low-confidence, trimmed guess was drafted but never sent to the
    # verifier. Fit the cost of an additional *verified* row, not a guess.
    extra = v[1]/n[1] - v[0]/n[0]
    if extra <= 0 or not min(ms):
        return
    slope = (ms[1]/n[1] - ms[0]/n[0]) / extra
    if slope <= 0 or slope * v[0] >= ms[0]:
        return  # The two buckets cannot identify a positive fixed and marginal cost.
    if depth == 1:
        kept = sum(c["accepted"] for c in work["confidence"] if c["depth"] == 1)
    else:
        # Only paths stopped at depth one can gain a continuation. Estimate
        # its yield from those weaker prefixes, not the already-extended set.
        kept = sum(hits) + hits[0] * (hits[0]+1) / (v[0]+2)
    batches = sum(n)
    projected = sum(ms) + (depth*batches - sum(v)) * slope
    projected *= (batches + sum(hits)) / (batches + kept)
    return dict(depth=depth, batches=batches, verified_rows=sum(v), marginal_ms=slope,
                measured_ms=sum(ms), saved_ms=sum(ms)-projected)


def adaptive_probe(row, goal):
    """Value learning a second draft's marginal cost on the local workload."""
    work = row.get("verification", {})
    if not work.get("rows") or work.get("confidence"):
        return 0.
    # Fixed depth offers no confidence bins or per-width timings. Probe one
    # lost extension per round at most. This is work at stake, not saved time.
    rows = min(work["batches"], work["rejected"])
    fraction = sum(t.get("decode_ms", 0) for t in row.get("turns", ())) / row["stats"]["total_ms"]
    share = {"ttft": 0., "prefill": 0., "decode": 1., "balanced": 1/3}.get(goal, min(1., fraction))
    return share * rows / work["rows"]


def veto_opportunity(turns):
    """Price a cost gate only where the current policy wastes extensions."""
    saved = 0.
    for turn in turns:
        widths = {c["depth"]: c for c in turn.get("draft_cost", ()) if c["batches"]}
        if not widths or not turn.get("draft_confidence") or max(widths) > 2:
            return
        if set(widths) != {1, 2}:
            continue
        short, long = widths[1], widths[2]
        # DraftCost::extend needs four shorter batches and at least six
        # samples in a continuation band before it can skip any work.
        if short["batches"] < 4 or long["batches"] <= 6:
            continue
        marginal = long["elapsed_ms"]/long["batches"] - short["elapsed_ms"]/short["batches"]
        kept = sum(c["accepted"] for c in turn["draft_confidence"] if c["depth"] == 2)
        saved += max(0., marginal) * (long["batches"] - kept)
    return saved


def window_only(base, plan):
    return (all("bunny_recipe" in p and p.get("prefill_window") for p in (base, plan))
            and base["prefill_window"] != plan["prefill_window"]
            and base["bunny_recipe"] | {"window": 0} == plan["bunny_recipe"] | {"window": 0})


def traced_chunks(turn):
    chunks = turn.get("prefill_chunks")
    return (chunks and all(n > 0 and count > 0 for n, count in chunks)
            and sum(n * count for n, count in chunks) == turn.get("new_tokens"))


def screen_work(row):
    """Recognize a repeat of a measured dialogue, independent of the model name."""
    turns = row.get("turns", ())
    if (row.get("case") != 0 or len(turns) != 2 or not row.get("input") or not row.get("output")
            or row.get("failures") or not all(traced_chunks(t) and t.get("reason") == "stop" for t in turns)):
        return
    fields = ("cached_tokens", "new_tokens", "output_tokens", "prefill_chunks", "prefill_expert_rows",
              "prefill_dense_rows", "verified_rows", "verified_batches", "accepted", "expert_h2d_bytes")
    if (any(t.get(k) is None for t in turns for k in fields)
            or not all(t["prefill_expert_rows"] and t["prefill_dense_rows"] for t in turns)):
        return
    fields += ("flash_ahead", "proposed", "drafted", "cpu_picks", "expert_prefill_bytes")
    work = [row["input"], row["output"], *[[t.get(k) for k in fields] for t in turns]]
    return sha256(json.dumps(work, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def flat_window(anchor, candidate, pair):
    # Reserve repeat suppression for near ties. A spike during an individual
    # measurement deserves another look, even when the baseline is stable.
    return (not pair["regression"] and 1 - MARGIN <= pair["score"] <= 1
            and 1 <= candidate["stats"]["total_ms"] / anchor["stats"]["total_ms"] <= 1 + MARGIN
            and anchor["startup_s"] <= candidate["startup_s"] <= (1 + MARGIN) * anchor["startup_s"])


def _cold_step(step, rows):
    while step >= 4096 and step % 512 == 0 and rows < 3 * step:
        step //= 2
    return step


def same_flash_tiles(base, plan, row):
    """Use only this selection prompt, within its validated device scope."""
    turns = row.get("turns") or ()
    if (not base.get("flash_prefill_split") or len(turns) != 2 or row.get("case") != 0
            or row.get("plan") != base or not row.get("input")):
        return False
    fixed = ("model_id", "flash_prefill_split", "flash_turn_cache", "flash_checkpoint_bytes",
             "prefix_cache", "resident_expert_layers")
    if any(k not in base or base[k] != plan.get(k) for k in fixed):
        return False
    if not window_only(base, plan) or not all(len(p.get("stages", ())) == 2 for p in (base, plan)):
        return False
    if any(x["gpu"] != y["gpu"] for x, y in zip(base["stages"], plan["stages"])):
        return False
    if not all(traced_chunks(t) for t in turns):
        return False
    first, follow = turns
    old, new = base["prefill_window"], plan["prefill_window"]
    # Mirror only the deterministic split branch of flash::cold_window.
    # A cached continuation keeps the plan width. Below both limits its
    # tail (including the optional checkpoint cut) is independent of width.
    rows = first["new_tokens"]
    return (first.get("cached_tokens") == 0 and _cold_step(old, rows) == first.get("prefill_step") == _cold_step(new, rows)
            and follow.get("cached_tokens", 0) > 0 and follow.get("prefill_step") == old
            and 0 < follow["new_tokens"] < min(old, new))


def flash_follow_split(base, plan, turns):
    """Cost a shifted decode cut on a serial continuation with measured stage times."""
    first, follow = turns
    step = first["prefill_step"]
    tail = first["new_tokens"] % step
    # Flash can return the last tile to the decode owners early. Use the
    # ordinary split prior when that tile or a single cold tile may move.
    if first["new_tokens"] <= step or 0 < 4 * tail <= 3 * step:
        return
    times = follow.get("prefill_stage_ms", ())
    if len(times) != 2 or min(times) <= 0 or not follow.get("prompt_ms"):
        return
    front, total = (s["end"] for s in base["stages"])
    if total != base["resident_expert_layers"] or plan["stages"][-1]["end"] != total:
        return
    moved = plan["stages"][0]["end"] - front
    return moved * (times[1] / (total-front) - times[0] / front)


def _flash_grid(plan, turn):
    """The checkpoint can split the tail even on a serial continuation."""
    rows, step = turn["new_tokens"], plan["prefill_window"]
    cold = not turn["cached_tokens"] and plan.get("flash_prefill_split")
    if cold:
        step = _cold_step(step, rows)
    count, tail = divmod(rows, step)
    tiles = [step] * count
    # Match PrefillTiles::prime_rear without moving the turn checkpoint.
    front, rear = plan["stages"]
    if (not turn["cached_tokens"] and rows > step and step >= 4096 and step % 2048 == 0
            and front.get("iq_prefill") and front.get("sm", 0) >= 80 and rear.get("sm") == 70):
        tiles[:1] = [3 * step // 8, 5 * step // 8]
    if rows >= 1032 and tail >= 288:  # flash::turn_tail, keep at least 32 rows
        cut = (tail - 32) // 256 * 256
        tiles.append(cut)
        tail -= cut
    if tail:
        tiles.append(tail)
    split = cold if cold and rows > step else plan["stages"][0]["end"]
    return step, split, tiles


def flash_waves(base, plan, row):
    """Replay the two-stage barriers of a resident, heterogeneous RT pair."""
    turns = row.get("turns", ())
    owner = base.get("bunny", {})
    if (row.get("case") != 0 or row.get("plan") != base or len(turns) != 2
            or owner.get("sm") == owner.get("helper", {}).get("sm")
            or not all(p.get("flash_turn_cache") and p.get("prefill_buffer_bytes") and placement.resident(p)
                       and [s["gpu"] for s in p["stages"]] == [0, 1] for p in (base, plan))
            or turns[0].get("cached_tokens") != 0 or not turns[1].get("cached_tokens")
            or not all(traced_chunks(t) and t.get("prompt_ms") and len(t.get("prefill_stage_ms", ())) == 2
                       and min(t["prefill_stage_ms"]) > 0 for t in turns)):
        return
    before = [_flash_grid(base, t) for t in turns]
    after = [_flash_grid(plan, t) for t in turns]
    for t, (step, _, tiles) in zip(turns, before):
        if step != t.get("prefill_step") or tiles != [n for n, count in t["prefill_chunks"] for _ in range(count)]:
            return

    # Separate fixed work per tile from work per row. The two turns give
    # two different average tile sizes. Reject a negative fitted intercept.
    layers = base["resident_expert_layers"]
    def depth(stage, cut):
        return layers - cut if stage else cut

    def setup(stage):
        (x, a), (y, b) = [(t["new_tokens"] / len(tiles),
                            t["prefill_stage_ms"][stage] / len(tiles) / depth(stage, cut))
                           for t, (_, cut, tiles) in zip(turns, before)]
        fixed = (x*b - y*a) / (x-y) if x != y else -1
        return fixed if 0 <= fixed < min(a, b) else .125 * min(a, b)

    overhead = [setup(i) for i in range(2)]
    def saving(t, source, target):
        _, original, chunks = source
        rows = t["new_tokens"]
        def elapsed(grid):
            step, cut, tiles = grid
            def costs(i):
                fixed = overhead[i] * depth(i, original)
                variable = t["prefill_stage_ms"][i] - fixed * len(chunks)
                scale = depth(i, cut) / depth(i, original)
                # PLE stays on the front device when layer ownership moves.
                ple = 0 if i else t.get("ple_read_ms", 0) * (1-scale)
                return [fixed*scale + (variable*scale + ple)*n/rows for n in tiles]
            front, rear = costs(0), costs(1)
            if rows <= step:
                return sum(front) + sum(rear)
            # Wave k retires only when front[k] and rear[k-1] both finish.
            return front[0] + sum(map(max, front[1:], rear[:-1])) + rear[-1]
        old = elapsed(source)
        return (old - elapsed(target)) * min(1, t["prompt_ms"] / old)

    cold, follow = map(saving, turns, before, after)
    return dict(cold_step=after[0][0], cold_cut=after[0][1], decode_cut=after[1][1],
                cold_tiles=len(after[0][2]), follow_tiles=len(after[1][2]),
                cold_saved_ms=round(cold, 3), follow_saved_ms=round(follow, 3))


def estimate(base, plan, row, devices, goal, tasks):
    """Per-axis changes in latency fractions, weighted once by phase exposure."""
    stats = row.get("stats", {})
    total = stats.get("total_ms", 0)
    turns = row.get("turns") or list((row.get("workflow") or row.get("session", {})).get("steps", {}).values())
    activity = row.get("activity", {})
    prompt = sum(t.get("prompt_ms", 0) for t in turns) or stats.get("ttft_ms", 0)
    decode = sum(t.get("decode_ms", 0) for t in turns) or max(0, total - prompt)
    # Summed work across overlapping requests must not inflate wall time.
    exposed = max(total, prompt + decode, 1)
    wall = (prompt/exposed, decode/exposed) if total else (.5, .5)
    weights = {"decode": (0, 1), "prefill": (1, 0), "ttft": (1, 0),
               "balanced": (2/3, 1/3)}.get(goal, wall)
    effects = {}

    def change(axis, pp, tg, room=0., target=None):
        mean = weights[0]*(pp if target is None else target) + weights[1]*tg
        # Price uncertainty relative to the slower of the two paths.
        # A 4x slower link adds 300% latency but can only lose 75% rate.
        # Use the same cap as speed() so penalties cannot buy exploration.
        span = min(abs(mean), abs(speed(mean)))
        effects[axis] = mean, wall[0]*pp + wall[1]*tg, copysign(max(span, room), mean)

    def delta(key):
        return plan.get(key, 0) - base.get(key, 0)

    def rate(key):
        values = [d[key] for d in devices if d.get(key, 0) > 0]
        return harmonic_mean(values) * 1e6 if values else 0  # bytes/ms

    copy, mapped, local = map(rate, ("copy_gbps", "mapped_gbps", "device_gbps"))
    budget = placement.allocation(base, plan)
    crossing = budget["residency_change"] if budget else 0
    if budget and (delta("kv_fp16_layers") or delta("kv_i8_layers") or delta("kv_prefix_tokens")
                   or delta("kv_fp16_prefix_tokens") or base["kv_format"] != plan["kv_format"]):
        # Reserved KV bytes are not measured attention traffic. The actual
        # benefit is priced where the allocator spends them below.
        change("kv", 0, 0, .02 * weights[1])
    # A window can amortize only repeated launches and weight reads. A
    # cached projection can save conversions even for a single panel.
    old, new = base.get("prefill_window"), plan.get("prefill_window")
    tiles = None
    waves = flash_waves(base, plan, row) if old and new else None
    if waves:
        tiles = waves
        first, follow = waves["cold_saved_ms"], waves["follow_saved_ms"]
        pp = clip((first + follow) / prompt, .3)
        cold = clip(first / turns[0]["prompt_ms"], .3)
        warm = clip(follow / turns[1]["prompt_ms"], .3)
        target = {"ttft": cold, "prefill": warm, "balanced": (cold + warm) / 2}.get(goal, pp)
        if first or follow or old != new:
            change("waves", pp, 0, .02 * weights[0], target)
    elif old and new and old != new and same_flash_tiles(base, plan, row):
        # A different PLE budget still merits exploration. Price changes
        # to the device split, residency and load separately below.
        cache = delta("ple_cache_bytes") or delta("ple_mapping_bytes")
        change("window", 0, 0, .02 * weights[0] if cache else 0.)
        tiles = dict(cold_step=turns[0]["prefill_step"], follow_rows=turns[1]["new_tokens"],
                     cold_cut=plan["flash_prefill_split"], decode_cut=plan["stages"][0]["end"])
    elif old and new and old != new:
        def reduction(t):
            n = t.get("new_tokens", t.get("input_tokens", 0) - t.get("cached_tokens", 0))
            x, y = ceil(n/old), ceil(n/new)
            return (x - y) / max(1, x, y)
        # Two-turn service scores TTFT on cold work and prefill on the
        # incremental turn. Both contribute to occupancy at their actual cost.
        saved = [reduction(t) for t in turns]
        times = [t.get("prompt_ms", 0) for t in turns]
        pp = sum(s*t for s, t in zip(saved, times))/sum(times) if sum(times) else (new-old)/max(old, new)
        target = pp
        if row.get("turns"):
            target = {"ttft": saved[0], "prefill": saved[-1],
                      "balanced": (saved[0] + saved[-1])/2}.get(goal, pp)
        change("window", .125 * pp, 0, .02 * weights[0], .125 * target)
    panel = delta("projection_cache_bytes")
    if panel or delta("sgemm"):
        # Losing half of the retained panels matters on a large MoE even
        # when all of them together are a small fraction of total VRAM.
        if budget:
            scale = max(base.get("projection_cache_bytes", 0), plan.get("projection_cache_bytes", 0),
                        base.get("vram_bytes", 0) / 20, 1)
            panel_gain = .2 * panel / scale
        else:
            panel_gain = .4 * panel / max(base.get("vram_bytes", 0), abs(panel), 1)
        change("projection", clip(panel_gain + .15 * delta("sgemm"), .2), 0, .06 * weights[0])

    # Compare copy -> write -> read against mapped reads. The actual saved
    # time depends on overlap, so retain uncertainty even at equal bandwidth.
    before, after = placement.decode_slots(base), placement.decode_slots(plan)
    slots = (after - before) / max(1, before, after)
    direct = int(bool(plan.get("mapped_expert_bytes"))) - int(bool(base.get("mapped_expert_bytes")))
    move = delta("max_expert_h2d_per_step")
    if (base.get("resident_expert_layers") and not base.get("max_expert_h2d_per_step") and not move
            and base.get("codec_policy") != plan.get("codec_policy")):
        # A packed layout can change the resident kernel without changing a
        # single transfer. Keep its exploration budget when widening a tile.
        change("representation", 0, 0, .10)
    price = placement.estimate(base, plan, turns, devices, goal)
    wire = placement.decode_transfer(base, plan, turns, devices) if not crossing else None
    if price and not crossing:
        change("placement", price["prefill"], 0, target=price["target"] if row.get("turns") else None)
    if crossing:
        # Qwen4 stops reporting dynamic slots once all experts are pinned.
        # A smaller directory here does not cancel elimination of all misses.
        # Cap DMA savings for overlap. With no link measurement, use half
        # the cap when the baseline actually uploaded data.
        traffic = activity.get("expert_prefill_bytes", 0)
        tail = max(0, activity.get("expert_h2d_bytes", 0) - traffic)
        def exposure(size, ms, cap):
            if crossing < 0:
                return -cap / 2
            if size and copy and ms:
                return min(cap, size / (copy * ms))
            return cap / 2 if size or base.get("mapped_expert_bytes") else 0.
        pp, tg = exposure(traffic, prompt, .25), exposure(tail, decode, .5)
        # Graph dispatch eliminates per-layer scheduling even on cache hits.
        if delta("graph"):
            pp = crossing * max(abs(pp), .1)
            tg = crossing * max(abs(tg), .25)
        change("residency", pp, tg, .08)
    elif (slots or direct or move or (wire and wire["saved_ms"])
          or bool(base.get("elastic_slots")) != bool(plan.get("elastic_slots"))):
        bandwidth_gain = 1 - 1 / (mapped * (1/copy + 2/local)) if copy and mapped and local else 0
        adjust = direct * clip(bandwidth_gain, .5) - move / max(
            base.get("max_expert_h2d_per_step", 0), plan.get("max_expert_h2d_per_step", 0), 1)
        traffic = activity.get("expert_prefill_bytes", 0)
        tail = max(0, activity.get("expert_h2d_bytes", 0) - traffic)
        def share(size, ms):
            if not size and "expert_h2d_bytes" in activity and not base.get("mapped_expert_bytes"):
                return 0
            return min(1, size / (copy * ms)) if size and copy and ms else .5
        pp, tg = share(traffic, prompt), share(tail, decode)
        if price:
            pp = 0  # The measured placement already includes cache capacity.
        decode_gain = tg * clip(slots + adjust, .5)
        if wire:
            tg = wire["reference_dma_ms"] / decode
            decode_gain = clip(wire["saved_ms"] / decode, .5)
        change("transfer", pp * clip(slots + adjust, .25), decode_gain,
               (.25 if direct or move else .06) * (weights[0]*pp + weights[1]*tg))

    verifier = None
    if delta("mtp_max") or delta("adaptive_mtp"):
        work = row.get("verification") or activity
        issued = max(0, work.get("proposed", 0) - work.get("lookup_proposed", 0))
        hits = max(0, work.get("accepted", 0) - work.get("lookup_accepted", 0))
        hit = min(1, (hits + 1) / (issued + 2))
        batches = work.get("batches", work.get("verified_batches", 0))
        depth = issued/batches if batches and base.get("adaptive_mtp") else 1 + hit
        verifier = fixed_depth(base, plan, turns, work) if decode else None
        if verifier:
            # Keep lookup and non-draft milliseconds outside the repriced loop.
            saving, room = clip(verifier["saved_ms"] / decode, .5), .10
        else:
            # Older reports omit the verification ledger. Preserve their
            # point prior rather than treating missing telemetry as zero work.
            samples = issued + 2 if "proposed" in work and "accepted" in work else None
            def saving_at(p):
                return 1 - draft_cost(plan, p, depth, samples) / draft_cost(base, p, depth, samples)
            sigma = sqrt(hit * (1-hit) / (issued+3)) if samples else 0.
            saving = saving_at(hit)
            room = max(.10, abs(speed(saving_at(hit+sigma)) - speed(saving_at(hit-sigma))) / 2)
        change("draft", 0, saving, room * weights[1])
    if delta("mtp_cost"):
        potential = veto_opportunity(turns) if decode and plan.get("mtp_cost") and turns else None
        room = min(.10, potential/decode) if potential is not None else .10
        change("verifier", 0, 0, room * weights[1])
    if delta("lookup_max"):
        used = activity.get("lookup_accepted", 0) / max(1, stats.get("sampled_tokens", 0))
        room = .02 if base.get("lookup_max") and not used else .06
        change("lookup", 0, clip(used, .1) * (1 if delta("lookup_max") > 0 else -1), room * weights[1])
    if any(delta(k) for k in ("batch_verify", "batch_decode", "prefill_slice")):
        pressure = min(1, activity.get("scheduler_ms", 0) / exposed)
        change("batching", .25 * pressure * clip(-delta("prefill_slice") / max(base.get("prefill_slice", 1), 1), 1),
               .25 * pressure * (delta("batch_verify") + delta("batch_decode")), .12 if "workflow" in row else .02)
    if [(s["gpu"], s["end"]) for s in base.get("stages", ())] != [
            (s["gpu"], s["end"]) for s in plan.get("stages", ())]:
        def split(field, pipeline):
            x, y = (split_cost(p, devices, field) for p in (base, plan))
            return clip(1 - y[pipeline]/x[pipeline], .3) if x and y else 0
        compute = 1 - price["exposure"] if price else 1
        pp = compute * split("fp32_tflops", bool(activity.get("pipelined_tokens")))
        target = None
        if waves:
            # Prefill has already paid for this cut at the actual barriers.
            pp = 0
        elif tiles and (saved := flash_follow_split(base, plan, turns)) is not None:
            # The cold pipeline keeps its own cut. Only the cached turn
            # visits the changed ownership boundary on the prompt path.
            tiles["follow_saved_ms"] = saved
            pp = clip(saved / prompt, .3)
            follow = clip(saved / turns[1]["prompt_ms"], .3)
            target = {"ttft": 0, "prefill": follow, "balanced": follow / 2}.get(goal, pp)
        # A token waiting for a cold expert cannot also spend that time
        # streaming local weights. Charge each exposed millisecond once.
        local_share = 1 - wire["reference_dma_ms"] / decode if wire else 1
        change("split", pp, local_share * split("device_gbps", False),
               .03 * weights[1] if waves else .15, target)

    if not effects:
        change("exploration", 0, 0, .1)
    reason = max(effects, key=lambda k: abs(effects[k][2]))
    gain = speed(sum(x[0] for x in effects.values()))
    saved = clip(sum(x[1] for x in effects.values()), .5)
    extra = (max(0, panel)/local if local else 0) + (delta("flash_preload_bytes")/copy if copy else 0)
    if tasks and total:
        load = 1000 * row.get("startup_s", 0)
        gain = min(gain, speed((saved*total*tasks - extra) / (load + total*tasks)))
    if budget:
        budget["prior_saved_ms"] = {k: round(total * e[1], 3) for k, e in effects.items()}
    return dict(reason=reason, gain=gain, saved=saved, extra=extra, placement=price, flash_tiles=tiles,
                allocation=budget, decode_transfer=wire, verification=verifier,
                axes={k: e[2] for k, e in effects.items()})


def condition(models, observed):
    """One low-rank residual correction per measured neighbor, at most 12 candidates."""
    cov = {i: {j: sum(x * b["axes"].get(k, 0) for k, x in a["axes"].items())
               for j, b in models.items()} for i, a in models.items()}
    for name, (gain, saved) in observed.items():
        influence = cov[name].copy()
        error = clip(gain-models[name]["gain"], .3)
        wall_error = clip(saved-models[name]["saved"], .3)
        for key, model in models.items():
            weight = influence[key] / (MARGIN**2 + influence[name])
            # Cap residual extrapolation but keep the covariance update symmetric.
            model["gain"] += clip(weight, 1) * error
            model["saved"] += clip(weight, 1) * wall_error
            for other in models:
                cov[key][other] -= weight * influence[other]
    return {k: sqrt(max(0, cov[k][k])) for k in models}


def challenger(screening):
    eligible = ((p["score"], name) for name, p in screening.items()
                if p["matched"] and not p.get("failures") and not p.get("inactive_mtp_cost")
                and not p["regression"] and p["score"] > 1
                and not p.get("workflow_first_ms", {}).get("candidate", {}).get("missed"))
    return max(eligible, default=(1., None))


def merged_window(base, plans, first):
    """Prefer the smallest window that removes redundant expert reads."""
    uploaded = first.get("expert_prefill_bytes", 0)
    if not uploaded:
        return
    demand = max(uploaded, sum(first.get("expert_demand_bytes", ())))
    rows = first.get("new_tokens", first.get("input_tokens", 0) - first.get("cached_tokens", 0))
    choices = []
    for name, plan in plans.items():
        stages = plan.get("stages", ())
        if (len(stages) != 1 or not stages[0].get("host_cache_bytes") or not plan.get("cpu_gate_slots")
                or not plan.get("sgemm") or plan.get("codec_policy") != "phase"):
            continue
        width = plan["prefill_window"]
        count = ceil(rows / width)
        # At most one logical miss per expert per layer window. Wider
        # panels can displace slots, so use each admitted plan's capacity.
        capacity = count * stages[0]["cold_bytes"]
        if count < ceil(rows / base["prefill_window"]) and capacity < demand:
            choices.append((capacity, width, name))
    if choices:
        capacity, _, name = min(choices)
        return name, round(uploaded * (1 - capacity / demand))


def order(ranking):
    def priority(key):
        item = ranking[key]
        # An uneconomic hot win still beats a known regression.
        promising = item["priority"] > 0 and not item.get("deprioritize")
        budget = item.get("allocation") or {}
        threshold = budget.get("residency_change", 0) if promising and item["estimated_gain"] >= MARGIN else 0
        return (threshold, item.get("repeat_bytes", 0), promising, item.get("complementary", False), item["priority"],
                -(budget.get("kv_risk") or 0), -budget.get("kv_i8_layers", 0), -budget.get("kv_fp16_layers", 0),
                item.get("ple_cache_bytes", 0))
    return sorted(ranking, key=priority, reverse=True)


def rank(report, *, hints=()):
    """Return only unmeasured proposals. Foreign evidence can reorder but never prune."""
    plans = report["plans"]
    base = report["baseline"]["profile"]
    rows = {r["profile"]: r for r in report.get("runs", ()) if r["case"] == 0}
    row = rows.get(base, {})
    total = row.get("stats", {}).get("total_ms")
    if not total:
        # Preserve the planner's order until the workload is known.
        return {k: dict(reason="preview", estimated_gain=None, priority=0., cost_ms=None, predicted_ms=None,
                        confidence=0., stop=False, stop_reason=None) for k in plans if k != base}
    history = report.get("history", {})
    tasks = report.get("policy", {}).get("tasks_per_load")
    models = {k: estimate(plans[base], p, row, report.get("calibration", ()), report["goal"], tasks)
              for k, p in plans.items() if k != base}
    observed = {}
    matched = {}
    pairs = report.get("decision", {}).get("screening", {})
    for key, candidate in rows.items():
        if key not in models or not candidate["stats"].get("total_ms"):
            continue
        pair = pairs.get(key)
        if pair is None:
            # Standalone replay: use the controller's objective and quality
            # gates, without asking its full reviewer to read validation runs.
            if not candidate.get("output") or candidate["output"] != row.get("output"):
                continue
            if __package__:
                from .bunny import assess
            else:
                from bunny import assess
            pair = assess(report, row, candidate)
        if not pair["matched"] or pair.get("failures") or pair.get("inactive_mtp_cost"):
            continue
        gain = pair["score"] - 1
        observed[key] = gain, 1 - rows[key]["stats"]["total_ms"] / total
        matched[key] = pair
    best = challenger(matched)[0] - 1
    uncertainty = condition(models, observed)
    ranking = {}
    previous = report.get("window_history", {}) if report.get("search") == "active" else {}
    work = screen_work(row) if previous and row.get("plan") == plans[base] else None
    for key, model in models.items():
        if key in rows:
            continue
        gain, room = model["gain"], uncertainty[key]
        if key in history.get("screening", {}):
            gain, room = history["screening"][key]-1, MARGIN
            model["reason"] = "history"
        timing = history.get("timing", {}).get(key)
        predicted = total / timing["hot_ratio"] if timing else total * (1 - clip(model["saved"], .5))
        seconds = history.get("seconds", {}).get(key)
        cost = 1000 * seconds if seconds else None
        if cost is None and row.get("seconds"):
            cost = max(predicted, 1000 * row["seconds"] - total + predicted + model["extra"])
        upper = gain + room
        stop = bool(observed) and upper < max(MARGIN, best)
        bias = clip((hints or {}).get(key, {}).get("bias", 0), 1)
        value = upper - best + .5*MARGIN*bias
        if (len(rows) == 1 and report.get("search") == "active" and not history.get("screening")
                and plans[key].get("adaptive_mtp") and recipe.mapped_draft_pair(plans[base], plans[key])):
            value += adaptive_probe(row, report["goal"])
        # Price exposure only in the experiment order. Never change a
        # measured score, a stop boundary or the validation contract.
        if budget := model.get("allocation"):
            value -= MARGIN * (budget["kv_risk"] or 0)
        # Workload proportions guide which experiment to buy. Only the
        # current trial determines stopping, validation and eligibility.
        workload = report.get("workload", {})
        if local := workload.get("predictions", {}).get(key):
            value += workload["weight"] * clip(local["gain"] - gain, .15)
        ranking[key] = dict(reason=model["reason"], estimated_gain=gain, optimistic_gain=upper,
                            priority=value * 1000 / (cost or 1000) if value > 0 else value,
                            predicted_ms=predicted, cost_ms=cost,
                            extra_load_ms=timing["extra_load_ms"] if timing else model["extra"],
                            deprioritize=bool(timing and timing["deprioritize"]),
                            placement=model["placement"], allocation=model["allocation"],
                            confidence=MARGIN/(room + MARGIN),
                            stop=stop, stop_reason=("dominated" if best >= MARGIN else "below_margin") if stop else None)
        if model.get("flash_tiles"):
            ranking[key].update(flash_tiles=model["flash_tiles"], ple_cache_bytes=plans[key].get("ple_cache_bytes", 0))
        if model["decode_transfer"]:
            ranking[key]["decode_transfer"] = model["decode_transfer"]
        if model["verification"]:
            ranking[key]["verification"] = model["verification"]
        old = previous.get(key)
        if old and work and work == old["work"] and 1 - MARGIN <= total / old["task_ms"] <= 1 + MARGIN:
            # No information is transferred to the other window sizes or to
            # validation. A slower or faster baseline reopens this experiment.
            ranking[key].update(stop=True, stop_reason="repeated_window", previous_trial=old["trial"],
                                previous_score=old["score"], previous_seconds=old["seconds"])
    # This chooses the first experiment only. Pricing it again as saved
    # time would overlap both host offload and the existing window effect.
    if (len(rows) == 1 and row.get("turns") and report.get("search") == "active"
            and report["goal"] != "decode" and not history.get("screening")):
        if choice := merged_window(plans[base], plans, row["turns"][0]):
            name, repeated = choice
            ranking[name]["repeat_bytes"] = repeated
    if len(rows) == 2:
        first = next(p for p in rows if p != base)
        choices = ((p, ranking[p]["allocation"]) for p in order(ranking)
                   if not ranking[p]["stop"] and ranking[p]["priority"] > 0 and not ranking[p]["deprioritize"])
        if paired := placement.complement(report, models.get(first, {}).get("allocation"), choices):
            ranking[paired]["complementary"] = True
    return ranking
