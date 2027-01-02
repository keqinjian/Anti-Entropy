"""First-run candidates. Studio previews each with the native allocator."""
from copy import deepcopy
from math import ceil, isfinite

if __package__:
    from . import device_inventory
    from . import bunny_placement
    from . import studio_runtime as native
else:
    import device_inventory
    import bunny_placement
    import studio_runtime as native


TITLES = {"balanced": "均衡", "fast": "速度优先", "economy": "节省资源"}
BOOST_HINT = "Boost 支持情况由引擎预览确认。"
# Qwen4 Q6_K. Keep placement in bytes, then price decimal MB / GB/s in ms.
EXPERT_BYTES = 3 * 2048 * 512 * 210 // 256
EXPERT_MB = EXPERT_BYTES / 1e6
LAYER_BYTES = EXPERT_BYTES * 256
BANK_BYTES = LAYER_BYTES * 40
GIB = 1 << 30


def qwen4_readiness(host, devices, variant="q6_k_xl"):
    """Pre-download guidance from inventory only. Native preview owns capacity."""
    cards = [d for d in devices if device_inventory.capabilities(d).get("qwen_boost")]
    if not cards:
        message = ("当前引擎与显卡组合未提供 Qwen4 Boost，可先用 Strict 预览容量。" if devices
                   else "未发现可用的 NVIDIA 显卡。请先检查驱动和设备。")
        return dict(status="warning", message=message)
    largest = max(d["vram_bytes"] for d in cards)
    free = host.get("available_bytes")
    if variant == "iq3_xxs":
        budget = (largest >> 20) + 64
        if budget >= 24 * 1024:
            return dict(status="ok", message="IQ3_XXS 推荐单卡 Boost，优先保留专家全驻留和 MTP。预览会核对实际可用显存。")
        if budget >= 16 * 1024:
            return dict(status="ok", message="IQ3_XXS 建议先试单卡 Boost。部分专家留在主存时，可在推荐页比较 GPU 直读方案。")
        return dict(status="warning", message="IQ3_XXS 在小显存单卡上采用实验性分层。先比较「速度优先」和「节省资源」，预览 GPU 直读时请核对锁页上限。")
    if largest < 8 * 2**30 - 64 * 2**20:
        return dict(status="warning", message="最大单卡不足 8 GiB，低于本次 7 GiB 预算另留桌面余量的测试范围。请先确认多卡或主存方案。")
    if largest < 30 * 2**30:
        if free is None or free < 32 * 2**30:
            return dict(status="warning", message="单卡可能需要分层加载。主存有限时建议避免大额锁页，将权重放在 SSD 或改用较小的 IQ3_XXS。")
        return dict(status="ok", message="建议先标定显卡，预览速度优先方案，比较动态缓存和 GPU 直读专家。也可试用较小的 IQ3_XXS。")
    return dict(status="ok", message="建议先预览速度优先方案。引擎会核对实际可用显存、专家驻留和预填窗口。")



FLASH_LAYERS = 48
FLASH_EXPERTS = 512
FLASH_CPU_HINT = "Flash Next 支持纯 CPU 命令行推理（ae run 权重目录 --cpu --plan），Studio 自动部署仍需 NVIDIA 显卡。"


def flash_readiness(host, devices):
    """Inventory guidance, not a claim that a specific model will fit."""
    cards = [d for d in devices if (d.get("sm") or 0) >= 70]
    if not cards:
        return dict(status="warning", message=FLASH_CPU_HINT)
    return dict(status="ok", message="Flash Next 可预览单卡或多卡、单路配置。"
                "低显存可分层调入专家，显存和主存预算由引擎实际核算；未实测前不承诺速度。")


def _budget(host, devices, config, *, model, single=False):
    """Price a single-lane baseline within the grant, preserving the requested context."""
    flash = model == native.FLASH
    cards = {d["gpu"]: d for d in devices}
    grants = []
    reserve = native.integer(config["reserve_mib"], "显存预留", 0)
    if not 1 <= len(config["gpus"]) <= 4:
        hint = FLASH_CPU_HINT if flash else ""
        raise native.Error("invalid_gpu", "请先选择 1 到 4 张显卡并填写各卡的显存上限。" + hint)
    for grant in config["gpus"]:
        gpu = grant["gpu"]
        if gpu not in cards:
            raise native.Error("invalid_gpu", f"GPU {gpu} 不可见或重复，请重新选择显卡。")
        card = cards.pop(gpu)
        if flash and 0 < (card.get("sm") or 0) < 70:
            raise native.Error("invalid_gpu", "Flash Next 自动部署请选择已覆盖的 SM 7.0 或更新显卡。" + FLASH_CPU_HINT)
        room = native.gpu_budget_mib(card, reserve)
        cap = min(room, native.integer(grant["vram_mib"], f"GPU {gpu} 显存上限"))
        if not cap:
            if single:
                continue
            raise native.Error("invalid_gpu", f"GPU {gpu} 预留 {reserve:,} MiB 后已无可用显存，请释放显存或重新选卡。")
        grants.append(dict(gpu=gpu, vram_mib=cap))
    if single:
        if not grants:
            raise native.Error("invalid_gpu", "所选显卡预留桌面空间后已无可用显存，请释放显存或重新选卡。")
        usable = {d["gpu"] for d in devices if device_inventory.capabilities(d).get("qwen_boost")}
        grants = [max(grants, key=lambda g: (g["gpu"] in usable, g["vram_mib"]))]

    ram = config["ram_mib"]
    for key in ("ram_bytes", "available_bytes"):
        if host.get(key) is not None:
            ram = min(ram, host[key] >> 20)
    # The native Qwen4 loader reserves 256 MiB before staging the first PLE row.
    if model == native.QWEN and ram <= 256:
        raise native.Error("invalid_budget", f"可用 RAM 只有 {ram:,} MiB，Qwen4 需预留 256 MiB 并留出权重传输空间。")
    if not ram or not config["pinned_mib"]:
        raise native.Error("invalid_budget", "GPU 部署需要主存和非零锁页内存，请在 RAM 预算内设置锁页额度。")
    cores = min(config["cores"], host["physical_cores"])
    if cores < 1:
        raise native.Error("invalid_budget", "请给引擎至少分配一个可用的物理核。")
    base = dict(config, gpus=grants, cores=cores, ram_mib=ram, pinned_mib=min(config["pinned_mib"], ram),
                parallel=1, goal="balanced", inference={}, kv_format="f32", kv_pool_tokens=0, codec_policy="baseline")
    native.check_limits(base, host, model_id=model)
    return base


def _flash_draft(config, base):
    """Only consider an explicitly supplied local pack; native plan checks its contents."""
    opts = config.get("inference", {})
    if opts.get("model_id") != native.FLASH or not opts.get("draft_dir"):
        return {}, ""
    if len(base["gpus"]) != 2 or base["cores"] < 2:
        return {}, "已选择的 RT 草稿需双卡和至少两个核，推荐不启用草稿。"
    directory = native.local_path(opts["draft_dir"])
    if not directory.is_dir() or not all((directory / file).is_file()
            for file in ("dense.txt", "dense.bin", "experts.txt", "experts.bin")):
        return {}, "已选择的 RT 目录缺少原生草稿文件，推荐不启用草稿。"
    checkpoint = min(opts.get("checkpoint_mib", 0), base["ram_mib"])
    if not checkpoint:
        return {}, "已选择的 RT 草稿需断点预算，推荐不启用草稿。"
    draft = dict(model_id=native.FLASH, graph=True, checkpoint_mib=checkpoint, draft_dir=str(directory))
    if opts.get("rt_chain"):
        draft["rt_chain"] = opts["rt_chain"]
    return draft, "仅尝试已选择的本机 RT 草稿。"


def recommend_flash(host, devices, config):
    """Give native-plan candidates without reusing Qwen4 placement heuristics."""
    try:
        base = _budget(host, devices, config, model=native.FLASH)
        draft, note = _flash_draft(config, base)
    except native.Error as exc:
        return [dict(kind=k, title=t, reason=str(exc), config=None, model_id=native.FLASH)
                for k, t in TITLES.items()]

    def offer(kind, cfg, reason):
        return dict(kind=kind, title=TITLES[kind], reason=reason, config=deepcopy(cfg), model_id=native.FLASH)

    count = len(base["gpus"])
    staged_pin = min(base["pinned_mib"], 64 * count)
    balanced = dict(base, pinned_mib=staged_pin, cores=min(base["cores"], max(4, count)))
    fast = dict(base, goal="prefill", inference=draft)
    if draft:
        fast["codec_policy"] = "phase"
    economy = dict(base, goal="decode", cores=min(base["cores"], max(2, count)), pinned_mib=staged_pin)
    return [
        offer("balanced", balanced, "单路严格精度，保留所选上下文与各卡预算，按原生规划选择预填窗口。不启用 RT 或压缩 KV。"),
        offer("fast", fast, "优先比较预填和专家驻留方案，保留所选上下文与资源上限。" + note),
        offer("economy", economy, "单路严格精度，降低预填目标、核数和锁页占用，不缩短上下文、不人为挤出专家。"),
    ]


def check_flash_plan(config, plan):
    """Verify a first-run Flash plan belongs to the proposed configuration."""
    if plan.get("model_id") != native.FLASH:
        raise native.Error("unsupported_model", "引擎未识别为 Flash Next Q8G；请核对权重或引擎版本。")
    native.check_inference(config, plan)
    opts = config["inference"]
    stages = plan.get("stages", [])
    grants = config["gpus"]
    layout = (len(stages) == len(grants) and bool(stages)
              and stages[0].get("begin") == 0 and stages[-1].get("end") == FLASH_LAYERS)
    if layout:
        layout = all(s.get("gpu") == g["gpu"] and type(s.get("end")) is int
                     and type(s.get("begin")) is int and s["end"] > s["begin"]
                     and 0 < s.get("bytes", 0) <= g["vram_mib"] << 20
                     and (i == 0 or stages[i-1]["end"] == s["begin"])
                     for i, (s, g) in enumerate(zip(stages, grants)))
    if (not layout or plan.get("parallel") != 1 or plan.get("context_per_lane") != config["context"]
            or plan.get("kv_pool_tokens") != 0 or plan.get("batch_decode") or plan.get("batch_verify")
            or plan.get("prefill_helper") or plan.get("flash_duet") or plan.get("flash_ahead")
            or plan.get("lookup_max") or plan.get("cpu_int8")
            or not 0 < plan.get("prefill_window", 0) <= config["context"]
            or plan.get("vram_bytes") != sum(s["bytes"] for s in stages)):
        raise native.Error("layout_mismatch", "Flash 推荐预览的设备、上下文或单路执行与所选设置不同。")
    host, work = plan.get("host_weights"), plan.get("state_and_work_bytes")
    pin, peak_pin = plan.get("pinned_bytes"), plan.get("peak_pinned_bytes")
    if (any(type(n) is not int or n < 0 for n in (host, work, pin, peak_pin))
            or host + work > config["ram_mib"] << 20
            or plan.get("peak_host_bytes", 0) > config["ram_mib"] << 20
            or max(pin, peak_pin) > config["pinned_mib"] << 20):
        raise native.Error("layout_mismatch", "Flash 推荐预览的主存、锁页占用与所选预算不同。")
    if not opts.get("draft_dir") and (plan.get("mtp_max") or plan.get("flash_draft_bytes")):
        raise native.Error("draft_mismatch", "未选择 RT 草稿，但引擎预览报告启用了草稿。")
    if native.matmul(config) == native.FLASH_IQ and not plan.get("flash_packed_experts"):
        raise native.Error("matmul_mismatch", "Flash Boost 未确认常驻的 IQ 专家布局。")


def _flash_full(plan):
    return bool(plan.get("expert_full_bytes") and
                plan.get("expert_cache_bytes", 0) >= plan["expert_full_bytes"])


def _flash_summary(plan):
    items = ["Flash Boost 混合精度（回答可能变化）" if plan.get("matmul") == native.FLASH_IQ else "严格精度",
             f'{plan["prefill_window"]:,} 行预填']
    if _flash_full(plan):
        items.append("显存容纳全部专家")
    elif plan.get("expert_full_bytes"):
        items.append(f'专家显存缓存覆盖 {plan["expert_cache_bytes"] / plan["expert_full_bytes"]:.1%}')
    if plan.get("graph"):
        items.append("Graph")
    if plan.get("mtp_max"):
        items.append("RT 自动验证" if plan.get("adaptive_mtp") else f'RT {plan["mtp_max"]} 步验证')
    return "，".join(items) + "。仅为容量预览，未测量生成速度。"


def try_flash_preview(config, preview):
    """Fall back only for an explicitly optional layout rejected by the allocator."""
    try:
        return preview(config)
    except native.Error as exc:
        reason = native.explain(exc)
        if (reason.code in ("budget_shortfall", "flash_graph", "flash_draft", "flash_checkpoint",
                            "flash_chain", "codec_unavailable", "codec_inactive", "unsupported_matmul")
                or (exc.code == "engine_error" and str(exc).removeprefix("ae: ").startswith(
                    ("Flash resource budgets cannot fit", "Flash draft:",
                     "Flash draft checkpoint budget cannot hold a full prefill tile")))):
            return None
        raise


def preview_flash(offer, balanced, preview, *, boost=False):
    """Return only an actual model-bound plan; never score unmeasured hardware."""
    cfg = offer["config"]
    if cfg is None:
        raise native.Error("unavailable", offer["reason"])

    def admitted(candidate):
        result = preview(candidate)
        check_flash_plan(result.config, result.plan)
        return result

    def prefer_host(current):
        plan = current.plan
        if not 0 < plan.get("expert_cache_slots", 0) < FLASH_EXPERTS or not plan.get("ssd_backing_bytes"):
            return current
        trial = try_flash_preview(dict(current.config, codec_policy="phase"), admitted)
        if (trial and trial.plan.get("ssd_backing_bytes", plan["ssd_backing_bytes"]) < plan["ssd_backing_bytes"]
                and trial.plan["prefill_window"] >= plan["prefill_window"]
                and trial.plan.get("expert_cache_bytes", 0) >= plan.get("expert_cache_bytes", 0)):
            return trial
        return current

    if offer["kind"] != "fast":
        chosen = admitted(cfg)
        if offer["kind"] == "balanced":
            chosen = prefer_host(chosen)
        reason = offer["reason"]
        if chosen.config["codec_policy"] == "phase":
            reason += "在当前内存预算内保留更多专家，减少磁盘读取。"
        return dict(offer, config=chosen.config, reason=reason + _flash_summary(chosen.plan)), chosen

    # Baseline for this comparison uses the owner's limits and no speculative state.
    plain = dict(cfg, inference={}, codec_policy="baseline")
    chosen = try_flash_preview(plain, admitted)
    if chosen is None:
        if balanced is None:
            raise native.Error("unavailable", "Flash 预填优先方案未通过资源预览，请调整显存或主存预算。")
        check_flash_plan(balanced.config, balanced.plan)
        return dict(offer, config=balanced.config, reason="预填优先方案未通过资源预览，保留均衡档。" +
                    _flash_summary(balanced.plan)), balanced
    reason = offer["reason"]

    if cfg["inference"].get("draft_dir"):
        if _flash_full(chosen.plan):
            rt = try_flash_preview(cfg, admitted)
            if cfg["inference"].get("rt_chain") and (not rt or not _flash_full(rt.plan)):
                single = dict(cfg["inference"])
                del single["rt_chain"]
                cfg = dict(cfg, inference=single)
                rt = try_flash_preview(cfg, admitted)
                reason += "双步验证未通过常驻预览，改试 RT 单步。"
            # check_flash_plan has already verified depth and adaptive mode.
            if rt and _flash_full(rt.plan) and rt.plan.get("graph") and rt.plan.get("mtp_max"):
                chosen = rt
                # Boost has separate numerical behavior. Try only on a confirmed
                # RT pack and when the native allocator advertises flash-iq.
                if boost and rt.plan.get("boost_matmul") == native.FLASH_IQ:
                    mixed = try_flash_preview(dict(cfg, inference=dict(cfg["inference"], matmul=native.FLASH_IQ)), admitted)
                    if mixed and _flash_full(mixed.plan) and mixed.plan["prefill_window"] >= 512:
                        chosen = mixed
            else:
                reason += "RT 方案未通过资源或布局预览，保留无草稿方案。"
        else:
            reason += "专家未全驻留，保留无草稿方案。"
    elif _flash_full(chosen.plan):
        graph = dict(model_id=native.FLASH, graph=True, checkpoint_mib=0, draft_dir="")
        trial = try_flash_preview(dict(plain, inference=graph), admitted)
        if trial and _flash_full(trial.plan) and trial.plan.get("graph"):
            chosen = trial
            reason += "已核对可用的常驻 Graph 方案。"
    else:
        phase = prefer_host(chosen)
        if phase is not chosen:
            chosen = phase
            reason += "在当前内存预算内保留更多专家，减少磁盘读取。"

    return dict(offer, config=chosen.config, reason=reason + _flash_summary(chosen.plan)), chosen


def quick_cost():
    """One baseline and one challenger, then two reversed holdout pairs."""
    return dict(seconds=180, max_runs=6, goal="complete", candidate="auto", search="active", recheck=False)


def _rate(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def _measurements(calibration, grants, sms):
    """The probe runs under a CUDA mask. Never sort identical cards by SM."""
    if not isinstance(calibration, list) or len(calibration) != len(grants):
        return None
    fields = ("device_gbps", "fp32_tflops", "copy_gbps", "mapped_gbps")
    for row, sm in zip(calibration, sms):
        if not isinstance(row, dict) or row.get("sm") != sm or not all(_rate(row.get(k)) for k in fields):
            return None
    if any("gpu" in row for row in calibration):
        ids = [row.get("gpu") for row in calibration]
        if ids not in ([g["gpu"] for g in grants], list(range(len(grants)))):
            return None
    return calibration


def _stream_cost(sample, cores):
    """Compare one sparse group of eight experts with eight rows per expert."""
    # Same staged traffic as bunny_model: H2D, local write and read.
    upload = EXPERT_MB * (1 / sample["copy_gbps"] + 2 / sample["device_gbps"])
    direct = EXPERT_MB / sample["mapped_gbps"]
    # ae_calibrate measures Q6 host workers at 2, 4, 8 and 16 rows. Only
    # count whole jobs that can finish alongside the remaining GPU work.
    rates = sample.get("expert_gbps")
    if cores >= 4 and isinstance(rates, list) and len(rates) == 4 and _rate(rates[2]):
        host = EXPERT_MB / rates[2]
        best, slots = min((max(n * host, (8 - n) * direct), n) for n in range(5))
    else:
        best, slots = 8 * direct, 0
    route = f"CPU 分担 {slots} 个、GPU 直读其余专家" if slots else "GPU 直读"
    note = f"按实测带宽估算，8 个专家各处理 8 行，分批上传约 {8 * upload:.2f} ms，{route}约 {best:.2f} ms。"
    return best < 8 * upload, slots, note


def _draft_cost(sample, link, displaced):
    """Price lost cache against ideal three-row verification savings, in ms."""
    # Uniform 8-of-256 routing until Bunny observes actual misses. Verification
    # shares dense weights, but routed weights only overlap on repeated experts.
    extra = displaced / 1e6 * 8 / 256 / link
    read = 3000 * (210 / 256) / sample["device_gbps"]
    compute = 6 / sample["fp32_tflops"]
    routed = BANK_BYTES * (8 / 256) / 1e6 / sample["device_gbps"]
    verify = read - routed + routed * (1 - (1 - 8 / 256) ** 3) / (8 / 256)
    saved = max(read, compute) - max(verify, 3 * compute) / 3
    return extra, saved


def _draft(sample, vram, link):
    # Prior for an unplanned draft head. Replace with admitted bytes below.
    extra, saved = _draft_cost(sample, link, GIB)
    return "2" if vram > 8 and extra < saved else "0"


def _mapped_budget(vram, plan, ram, pin):
    """Pinned backing for whole layers, including one reusable 256-slot bank."""
    if plan:
        gap = plan["expert_full_bytes"] - plan["expert_cache_bytes"]
        mirrors = min(BANK_BYTES, (ceil(gap / LAYER_BYTES) + 1) * LAYER_BYTES)
        locked = (mirrors >> 20) + 16  # native loader staging stripe
        total = locked + 256
    else:
        # Compact recipes exchange a GiB of GPU cache for a GiB of host backing.
        locked = min(25, max(1, 32 - vram)) * 1024
        total = min(26 * 1024, locked + 2048)
    if ram < total or pin < locked:
        return total, locked
    # A full mirror allows every GPU slot to follow the routed experts. At
    # 12 and 22 GiB that beat pinning just enough to force a fixed prefix.
    return min(ram, 32 * 1024), min(pin, ram - 256, 26 * 1024)


def _memory(mib):
    return f"{mib // 1024} GiB" if mib % 1024 == 0 else f"{mib:,} MiB"


def _pin_room(host):
    # Keep the same desktop headroom as native.defaults before suggesting large pins.
    return ((host.get("available_bytes") or 0) >> 20) - 6144


def _fast(base, boost, host, sample, plan):
    # CUDA may report a nominal 8/16/24 GiB card a few MiB short. Only round
    # for recipe selection. The allocator always receives the actual grant.
    single = len(base["gpus"]) == 1
    vram = (base["gpus"][0]["vram_mib"] + 64) // 1024
    cores, ram, pin = base["cores"], base["ram_mib"], base["pinned_mib"]
    # Before native admission, budget roughly five GiB for backbone, draft
    # and workspace. A known placement supersedes this prior at every size.
    resident = bunny_placement.resident(plan) if plan else vram * GIB >= BANK_BYTES + 5 * GIB
    if single and resident:
        opts = {}
        if base["context"] >= 4096:
            opts = dict(model_id=native.QWEN, mtp="engine", lookup=None, wide_cache=True)
        return (dict(base, cores=min(4, cores), pinned_mib=min(128, pin), inference=opts),
                "优先保留全驻留和草稿能力，用剩余显存扩大预填窗口。", None)
    # Small display cards can have less than 7 GiB free yet still fit the
    # complete 256-slot sweep the native streamer needs.
    streamable = vram >= 7
    if plan and "expert_cache_slots" in plan:
        streamable = plan["expert_cache_slots"] >= 256 and plan.get("prefill_window", 0) >= 32
    if single and streamable and boost:
        # The fast recipe grants at most eight CPU workers. Measurements from
        # a larger pool would overestimate the host's share of the next tile.
        direct, slots, cost = (_stream_cost(sample, cores if cores <= 8 else 0) if sample
                               else (True, 4 if cores >= 8 else 0, ""))
        mtp = _draft(sample, vram, sample["mapped_gbps"]) if sample else ("0" if vram <= 8 else "2")
        total, locked = _mapped_budget(vram, plan, ram, pin)
        if direct and ram >= total and pin >= locked:
            opts = dict(model_id=native.QWEN, mtp=mtp, lookup=0)
            if slots:
                opts.update(cpu_experts=slots)
            assist = "CPU 协助预填。" if slots else ""
            return (dict(base, cores=min(8, cores), ram_mib=total, pinned_mib=locked,
                         codec_policy="mapped", inference=opts),
                    f"{cost}GPU 直读专家。{assist}{_memory(total)} RAM 已含 {_memory(locked)} 锁页额度。", None)
        pin_offer = None
        available = _pin_room(host)
        if not direct:
            note = "本机分批上传更合适，可减少锁页内存占用。"
        elif available < total:
            note = f"直读预计需 {_memory(total)} RAM，当前主存余量有限，建议保留普通内存。"
        else:
            # Only the explicit compare action may adopt these larger limits.
            target, pinned = total, locked
            if plan and available >= 26 * 1024:
                target = min(32 * 1024, available)
                pinned = min(26 * 1024, target - 1024)
            pin_offer = dict(ram_mib=target, pinned_mib=pinned)
            note = f"确认主存余量后，可试 {_memory(target)} RAM（含 {_memory(pinned)} 锁页）的 GPU 直读方案。"
        mtp = _draft(sample, vram, sample["copy_gbps"]) if sample and ram >= total else "0"
        opts = dict(model_id=native.QWEN, mtp=mtp, lookup=0)
        return (dict(base, cores=min(cores, 8), pinned_mib=min(pin, 128), codec_policy="elastic", inference=opts),
                cost + "动态缓存专家，尽量让传输与预填同时进行。" + note, pin_offer)
    return (dict(base, cores=min(cores, 8), pinned_mib=min(pin, 512)),
            "由引擎按各卡显存分配专家、预填窗口和草稿。", None)


def after_unload(devices, plan):
    """Estimate a replacement's budget without changing the live inventory."""
    released = {}
    parts = list(plan.get("stages", ()))
    if helper := plan.get("prefill_helper"):
        parts.extend([helper, *helper.get("following", ())])
    for part in parts:
        gpu = part["gpu"]
        released[gpu] = released.get(gpu, 0) + part.get("bytes", 0)
    return [dict(d, free_bytes=min(d["vram_bytes"], d["free_bytes"] + released[d["gpu"]]))
            if d.get("free_bytes") is not None and d["gpu"] in released else d for d in devices]


def recommend(host, devices, config, *, calibration=None, baseline=None, variant="q6_k_xl"):
    """Use only selected devices and authorized limits. No probing or model I/O."""
    variant = (baseline or {}).get("variant", variant)
    iq3 = variant == "iq3_xxs"
    try:
        base = _budget(host, devices, config, model=native.QWEN, single=iq3)
    except native.Error as exc:
        return [dict(kind=k, title=t, reason=str(exc), config=None, variant=variant) for k, t in TITLES.items()]

    def offer(kind, cfg, reason):
        vram = sum(g["vram_mib"] for g in cfg["gpus"])
        if not iq3 and not baseline and vram < 31 * 1024 and cfg["ram_mib"] < 26 * 1024 and cfg["codec_policy"] != "mapped":
            reason += "主存有限，可能需要反复从磁盘读取专家权重。"
        return dict(kind=kind, title=TITLES[kind], reason=reason, config=deepcopy(cfg), variant=variant)

    cores, pin = base["cores"], base["pinned_mib"]
    primary = base["gpus"][0]
    balanced = dict(base, cores=min(cores, 4), pinned_mib=min(pin, 128))
    context = min(base["context"], max(4096, 2 * base["max_tokens"]))
    economy = dict(base, cores=min(cores, 2), context=context, pinned_mib=min(pin, 64),
                   ram_mib=min(base["ram_mib"], 26 * 1024), goal="decode",
                   inference=dict(model_id=native.QWEN, mtp="0", lookup=0))
    if iq3:
        # Use the same history contract for all three quotes. Otherwise a
        # 256K FP32 quote can evict the experts the caller planned to keep.
        if config.get("kv_format") == "adaptive":
            balanced["kv_format"] = economy["kv_format"] = "adaptive"
        # Keep the full GPU grant even in economy. Q6 bank sizes and host
        # direct-read costs are not valid for the mixed IQ3 expert layout.
        label = f"IQ3_XXS · 单卡 GPU {primary['gpu']}。"
        return [
            offer("balanced", balanced, label + "严格精度，由引擎分配专家、窗口和草稿。"),
            offer("fast", balanced, label + "优先保留专家驻留和 MTP。" + BOOST_HINT),
            offer("economy", economy, label + f"保留显存预算，关闭草稿与原文查找，使用 {context:,} 个上下文位置。"),
        ]
    sms = native.helper_sms(base, devices)
    samples = _measurements(calibration, base["gpus"], sms)
    known = baseline if baseline and baseline.get("expert_full_bytes") and "expert_cache_bytes" in baseline else None
    fast, reason, pin_offer = _fast(base, native.qwen_boost_mode(base, devices), host,
                                    samples[0] if samples else None, known)
    if samples and len(samples) > 1:
        gpu, link = max(zip(base["gpus"], samples), key=lambda pair: pair[1]["copy_gbps"])
        local, memory = max(zip(base["gpus"], samples), key=lambda pair: pair[1]["device_gbps"])
        reason += (f"实测 GPU {gpu['gpu']} 主存上传最快（{link['copy_gbps']:.1f} GB/s），"
                   f"GPU {local['gpu']} 显存读取最快（{memory['device_gbps']:.0f} GB/s）。"
                   f"需要分层时可对照由 GPU {gpu['gpu']} 接收专家的方案。已保留所选卡序。")
    # Avoid pushing experts to disk just to lower the GPU grant.
    if (not calibration or len(sms) == 1) and primary["vram_mib"] >= 7 * 1024 and base["ram_mib"] >= 26 * 1024:
        economy["gpus"] = [dict(primary, vram_mib=min(primary["vram_mib"], 12 * 1024))]
    speed = offer("fast", fast, reason + BOOST_HINT)
    if pin_offer:
        speed["pin_offer"] = pin_offer
    return [
        offer("balanced", balanced, "兼顾首字和连续生成，由引擎分配显存、预填窗口和草稿。"),
        speed,
        offer("economy", economy, f"关闭草稿和原文查找，使用 {economy['cores']} 核、{context:,} 个上下文位置，长输入可能变慢。"),
    ]


def preview_iq3(offer, balanced, mode, preview, *, pin_limit=0):
    """Measure the native IQ3 allocation without borrowing Q6 cost priors."""
    cfg = offer["config"]
    base = balanced.plan if balanced else None
    if mode:
        options = dict(model_id=native.QWEN, matmul=mode, mtp="engine", lookup=None)
        if base and not bunny_placement.resident(base) and base.get("mtp_max") == 0:
            # The standard allocator optimizes coverage. Compare a draft-enabled
            # plan so the speed profile can spend one bank on verification.
            options.update(mtp="auto", lookup=7)
        # Guarded already searches 4096 down to narrow windows in the native planner.
        chosen = None
        if mode == "staged" and cfg["context"] >= 4096 and base and bunny_placement.resident(base):
            chosen = _optional(dict(cfg, inference=dict(options, wide_cache=True)), preview)
        if not chosen or _regression(base, chosen.plan):
            chosen = _optional(dict(cfg, inference=options), preview) if options["mtp"] == "auto" else None
            if not chosen:
                options.update(mtp="engine", lookup=None)
                chosen = preview(dict(cfg, inference=options))
    else:
        chosen = balanced or preview(cfg)
    plan = chosen.plan
    # Price only this GGUF's actual cold tail. An explicit pin grant can cover
    # the input table and these experts, without borrowing the Q6 thresholds.
    cold = ceil(plan.get("host_weights", 0) / (1 << 20))
    if mode and pin_limit and cold and plan.get("matmul") == mode and not bunny_placement.resident(plan):
        target = cold + 512
        budget = min(pin_limit, cfg["ram_mib"])
        if budget >= max(512, cold):
            direct = _optional(dict(cfg, pinned_mib=budget, codec_policy="mapped",
                                    inference=dict(options, mtp="auto", lookup=0)), preview)
            if (direct and direct.plan.get("graph") and not _regression(plan, direct.plan)
                    and _decode_bytes(direct.plan) >= _decode_bytes(plan)):
                chosen, plan = direct, direct.plan
        # Only an explicit second preview may use a higher pin limit. Retain
        # the RAM grant including the loader's 256 MiB host reserve.
        if chosen.config["codec_policy"] != "mapped" and pin_limit < target:
            room = min(cfg["ram_mib"], _pin_room(getattr(chosen, "host", {})))
            if target + 256 <= room:
                offer = dict(offer, pin_offer=dict(ram_mib=cfg["ram_mib"], pinned_mib=target))
    # A resident single-step baseline can hide the faster streamed pair.
    # Keep the original fallback until the engine confirms GPU-side pulls.
    if base and chosen is not balanced and _regression(base, plan):
        pair = (not base.get("mtp_max") and plan.get("mtp_max") and plan.get("graph")
                and plan.get("mapped_expert_bytes") and not plan.get("ssd_backing_bytes"))
        if not pair:
            chosen, plan = balanced, base
    note = f"IQ3_XXS · 单卡 GPU {chosen.config['gpus'][0]['gpu']}。" + _summary(plan)
    if plan.get("mapped_expert_bytes"):
        note += f'GPU 直读 {plan["mapped_expert_bytes"] / GIB:.2f} GiB 压缩专家，关闭原文查找。'
        extra = plan.get("expert_work_bytes", 0)
        if extra:
            note += f"解码复用预填工作区，约多缓存 {extra / 2**20:.0f} MiB 专家。"
    elif not bunny_placement.resident(plan):
        host = plan.get("host_weights", 0)
        note += f"实验性分层，主存承载 {host / GIB:.2f} GiB 权重。" if host else "实验性分层。"
    return dict(offer, config=chosen.config, reason=note), chosen


def _decode_bytes(plan):
    # expert_cache_bytes includes fixed layers and excludes transient CPU gates.
    # Decode can borrow prefill workspace. KV loans shrink with history.
    # Older plans have only a slot count. Its width is known for Q6 alone.
    width = 0 if plan.get("variant") == "iq3_xxs" else EXPERT_BYTES
    loan = plan.get("expert_work_bytes", plan.get("decode_extra_slots", 0) * width)
    total = plan.get("expert_cache_bytes", 0) + loan
    return min(plan.get("expert_full_bytes", total), total)


def _optional(config, preview):
    try:
        return preview(config)
    except native.Error as exc:
        if native.explain(exc).code not in ("budget_shortfall", "wide_cache_mismatch", "codec_inactive", "codec_unavailable",
                                            "unsupported_matmul", "cpu_experts", "draft_mismatch"):
            raise


def _draft_choice(first, sample, preview, *, adaptive=False):
    """Compare two native allocations, keeping precision, codec and grants fixed."""
    cfg, plan = first.config, first.plan
    if (not sample or cfg["codec_policy"] not in ("mapped", "elastic")
            or not plan.get("expert_full_bytes") or "expert_cache_bytes" not in plan
            or plan.get("ssd_backing_bytes")):
        return first, ""
    depth = cfg["inference"]["mtp"]
    if depth not in ("0", "2", "auto") or bunny_placement.resident(plan):
        return first, ""
    other = dict(cfg["inference"], mtp="0" if depth != "0" else ("auto" if adaptive else "2"))
    second = _optional(dict(cfg, inference=other), preview)
    if not second:
        return first, ""
    on, off = (first, second) if depth != "0" else (second, first)
    if second.plan.get("ssd_backing_bytes") or second.plan["prefill_window"] < plan["prefill_window"]:
        return first, "另一种草稿配置需要读盘或缩小预填窗口。"
    lost = max(0, _decode_bytes(off.plan) - _decode_bytes(on.plan))
    link = sample["mapped_gbps" if cfg["codec_policy"] == "mapped" else "copy_gbps"]
    extra, saved = _draft_cost(sample, link, lost)
    # The 7–8 GiB runs suffered disproportionate misses after giving up a
    # fifth of the cache. Apply that prior to actual capacity, not card size.
    pressure = lost > 0 and lost * 5 >= _decode_bytes(off.plan)
    note = (f"两步草稿挤占 {lost / 2**20:,.0f} MiB 解码缓存，"
            f"估算每步多传 {extra:.2f} ms，最多节省 {saved:.2f} ms。")
    # The uniform-traffic bound prices every additional row. The adaptive
    # path drops low-confidence rows before they reach the host bus.
    if adaptive and on.plan.get("adaptive_mtp") and lost * 10 <= _decode_bytes(off.plan):
        return on, note + "缓存代价在一成内，按置信度动态缩短草稿。"
    if pressure:
        note += "缓存损失达到两成，优先保留热点专家。"
    return (on if not pressure and extra < saved else off), note


def _alternatives(cfg, reason, sparse_pin):
    """Release optional allocations before giving up the selected arithmetic."""
    # The Q8 input table is 515 MiB. Borrow only within the user's grant,
    # leaving room for the load buffers. The plan must confirm the mapping.
    if (cfg["codec_policy"] == "elastic" and native.matmul(cfg) in native.MIXED
            and cfg["pinned_mib"] < 576 <= sparse_pin and cfg["ram_mib"] >= 576 + 256):
        yield dict(cfg, pinned_mib=576), reason
    yield cfg, reason
    opts, policy = cfg["inference"], cfg["codec_policy"]
    if policy == "mapped" and (opts.get("cpu_experts") or opts["mtp"] != "0"):
        plain = {k: v for k, v in opts.items() if k != "cpu_experts"}
        yield dict(cfg, inference=dict(plain, mtp="0")), "保留 GPU 直读，释放 CPU 协助槽与草稿预算。"
    if opts.get("wide_cache"):
        narrow = {k: v for k, v in opts.items() if k != "wide_cache"}
        yield dict(cfg, inference=narrow), "改用常规窗口。"
    if policy != "baseline" and native.matmul(cfg) in native.MIXED:
        plain = dict(model_id=native.QWEN, mtp="engine", lookup=None, matmul=native.matmul(cfg))
        yield dict(cfg, inference=plain, codec_policy="baseline"), "采用引擎自动分配。"


def _regression(base, plan):
    if not base:
        return ""
    if plan.get("ssd_backing_bytes", 0) > base.get("ssd_backing_bytes", 0):
        return "增加了专家读盘"
    if bunny_placement.resident(base):
        if not bunny_placement.resident(plan):
            return "挤出了常驻专家"
        if plan.get("mtp_max", 0) < base.get("mtp_max", 0):
            return "缩短了草稿"
        if plan.get("lookup_max", 0) < base.get("lookup_max", 0):
            return "缩短了原文查找"
        if plan.get("prefill_window", 0) < base.get("prefill_window", 0):
            return "缩小了预填窗口"
    return ""


def _summary(plan):
    items = ["Boost 混合预填" if plan.get("matmul") in native.MIXED else "严格精度"]
    if plan.get("prefill_window"):
        items.append(f'{plan["prefill_window"]:,} 行预填')
    if plan.get("expert_full_bytes") and "expert_cache_bytes" in plan:
        fraction = plan["expert_cache_bytes"] / plan["expert_full_bytes"]
        items.append("专家全驻留" if bunny_placement.resident(plan) else f"专家缓存覆盖 {fraction:.1%}")
    if plan.get("expert_cache_slots"):
        items.append(f'{plan["expert_cache_slots"]:,} 个缓存槽')
    if plan.get("mapped_embedding_bytes"):
        items.append(f'锁页直读 {plan["mapped_embedding_bytes"] / 2**20:,.0f} MiB 输入词表')
    elif plan.get("embedding_staging_bytes") and not plan.get("file_embedding_bytes"):
        items.append("按需搬运内存中的输入词表")
    if "mtp_max" in plan:
        items.append(f'自动 MTP · 上限 {plan["mtp_max"]}' if plan.get("adaptive_mtp") else
                     f'MTP {plan["mtp_max"]}' if plan["mtp_max"] else "关闭草稿")
    if plan.get("ssd_backing_bytes"):
        items.append(f'{plan["ssd_backing_bytes"] / GIB:.2f} GiB 专家需读盘')
    return "，".join(items) + "。"


def preview_fast(offer, balanced, devices, calibration, mode, preview, *, sparse_pin=0):
    """Only return a candidate whose actual native plan was inspected."""
    cfg = offer["config"]
    reason = offer["reason"].removesuffix(BOOST_HINT)
    base = balanced.plan if balanced else None
    sms = native.helper_sms(cfg, devices)
    adaptive = bool(mode and tuple(sms) == (70,) and cfg["codec_policy"] == "mapped")
    if mode:
        opts = dict(model_id=native.QWEN, mtp="engine", lookup=None) | cfg["inference"] | {"matmul": mode}
        if adaptive and opts.get("mtp") == "2":
            opts["mtp"] = "auto"
        cfg = dict(cfg, inference=opts)
        if 70 in sms and len(sms) <= 2 and base and bunny_placement.resident(base):
            cfg["codec_policy"] = "phase"
            reason = "SM 70 常驻专家按 Q6x4 排列。" + reason
    rejected = ""
    for candidate, note in _alternatives(cfg, reason, sparse_pin if len(sms) == 1 else 0):
        lifted = candidate["pinned_mib"] > cfg["pinned_mib"]
        chosen = _optional(candidate, preview) if lifted or (base and base.get("expert_full_bytes")) else preview(candidate)
        if lifted and (not chosen or not chosen.plan.get("mapped_embedding_bytes")
                       or chosen.plan.get("matmul") not in native.MIXED
                       or chosen.plan["peak_pinned_bytes"] > candidate["pinned_mib"] << 20):
            continue
        if not chosen:
            rejected = "候选方案未通过资源预览，"
            continue
        issue = _regression(base, chosen.plan)
        wide = candidate["inference"].get("wide_cache")
        if issue:
            rejected = ("宽窗" if wide else "候选方案") + issue + "，"
            continue
        reason = rejected + note
        break
    else:
        chosen, reason = balanced, rejected + "保留均衡档。"
    if len(sms) == 1:
        if (mode and sparse_pin >= 576 and bunny_placement.resident(chosen.plan)
                and not chosen.plan.get("mtp_max") and chosen.config["codec_policy"] == "baseline"):
            # Give the draft head a chance to fit without evicting an expert.
            opts = dict(model_id=native.QWEN, mtp="auto", lookup=7, matmul=mode)
            trial = _optional(dict(chosen.config, pinned_mib=576, codec_policy="elastic",
                                   inference=opts), preview)
            if (trial and bunny_placement.resident_via_embedding(trial.plan)
                    and trial.plan.get("adaptive_mtp") and trial.plan.get("mtp_max") == 2
                    and trial.plan.get("prefill_window", 0) >= 1024 and not trial.plan.get("ssd_backing_bytes")
                    and trial.plan.get("peak_pinned_bytes", 1 << 60) <= 576 << 20):
                chosen = trial
                reason = "输入词表改用锁页内存，保留全部专家和自动草稿。"
        samples = _measurements(calibration, cfg["gpus"], sms)
        chosen, note = _draft_choice(chosen, samples and samples[0], preview,
                                     adaptive=adaptive and chosen.config["codec_policy"] == "mapped")
        reason += note
    return dict(offer, config=chosen.config, reason=_summary(chosen.plan) + reason), chosen
