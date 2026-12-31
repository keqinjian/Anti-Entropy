"""Qwen4 first-run candidates. Studio previews each with the native allocator."""
from copy import deepcopy

if __package__:
    from . import studio_runtime as native
else:
    import studio_runtime as native


TITLES = {"balanced": "均衡", "fast": "速度优先", "economy": "节省资源"}
# GiB of GPU, total RAM and its pinned share. Start with preview_bench's
# q4-mapped. The compact 22/14/12 recipes trade 1 GiB of VRAM for 1 GiB of
# pinned RAM. Extend that trade to 10/8, capping at 40 x 630 MiB plus staging.
MAPPED = ((7, 32, 26), (7, 26, 25), (8, 26, 24), (10, 24, 22),
          (12, 22, 20), (14, 20, 18), (22, 12, 10))


def qwen4_readiness(host, devices):
    """Pre-download guidance from inventory only. Native preview owns capacity."""
    cards = [d for d in devices if d.get("sm", 0) >= 70]
    if not cards:
        return dict(status="warning", message="未发现 SM 7.0 或更新的 NVIDIA 显卡。请先检查驱动和设备。")
    largest = max(d["vram_bytes"] for d in cards)
    free = host.get("available_bytes")
    if largest < 8 * 2**30 - 64 * 2**20:
        return dict(status="warning", message="最大单卡不足 8 GiB，低于本次 7 GiB 预算另留桌面余量的测试范围。请先确认多卡或主存方案。")
    if largest < 30 * 2**30:
        if free is None or free < 32 * 2**30:
            return dict(status="warning", message="单卡可能需要分层加载。可用主存有限时请先用均衡档，把权重放在 SSD，避免大额锁页。")
        return dict(status="ok", message="建议先用均衡档。单卡显存有限时可在预览后比较动态缓存和 GPU 直读专家。")
    return dict(status="ok", message="可先试单卡严格档。实际可用显存、上下文和并发容量以部署预览为准。")


def quick_cost():
    """One baseline and one challenger, then two reversed holdout pairs."""
    return dict(seconds=180, max_runs=6, goal="complete", candidate="auto", search="active", recheck=False)


def _budget(host, devices, config):
    cards = {d["gpu"]: d for d in devices}
    grants = []
    reserve = native.integer(config["reserve_mib"], "显存预留", 0)
    if not 1 <= len(config["gpus"]) <= 4:
        raise native.Error("invalid_gpu", "请先选择 1 到 4 张显卡并填写各卡的显存上限。")
    for grant in config["gpus"]:
        gpu = grant["gpu"]
        if gpu not in cards:
            raise native.Error("invalid_gpu", f"GPU {gpu} 不可见或重复，请重新选择显卡。")
        room = native.gpu_budget_mib(cards.pop(gpu), reserve)
        cap = min(room, native.integer(grant["vram_mib"], f"GPU {gpu} 显存上限"))
        if not cap:
            raise native.Error("invalid_gpu", f"GPU {gpu} 预留 {reserve:,} MiB 后已无可用显存，请释放显存或重新选卡。")
        grants.append(dict(gpu=gpu, vram_mib=cap))

    ram = config["ram_mib"]
    for key in ("ram_bytes", "available_bytes"):
        if host.get(key) is not None:
            ram = min(ram, host[key] >> 20)
    # The native Qwen4 loader reserves 256 MiB before staging the first PLE row.
    if ram <= 256:
        raise native.Error("invalid_budget", f"可用 RAM 只有 {ram:,} MiB，Qwen4 需预留 256 MiB 并留出权重传输空间。")
    if not config["pinned_mib"]:
        raise native.Error("invalid_budget", "Qwen4 传输词嵌入需要锁页内存，请在 RAM 预算内设置非零锁页额度。")
    cores = min(config["cores"], host["physical_cores"])
    if cores < 1:
        raise native.Error("invalid_budget", "请给引擎至少分配一个可用的物理核。")
    base = dict(config, gpus=grants, cores=cores, ram_mib=ram, pinned_mib=min(config["pinned_mib"], ram),
                parallel=1, goal="balanced", inference={}, kv_format="f32", kv_pool_tokens=0, codec_policy="baseline")
    native.check_limits(base, host)
    return base


def _fast(base, sm, host):
    # CUDA may report a nominal 8/16/24 GiB card a few MiB short. Only round
    # for recipe selection. The allocator always receives the actual grant.
    single = len(base["gpus"]) == 1
    vram = (base["gpus"][0]["vram_mib"] + 64) // 1024
    cores, ram, pin = base["cores"], base["ram_mib"], base["pinned_mib"]
    if single and vram >= 44 and cores >= 4 and ram >= 24576 and pin >= 128 and base["context"] >= 4096:
        # A resident balanced plan picks automatic MTP and lookup 7. Leaving
        # both to the engine keeps the same wide window available to Bunny.
        opts = dict(model_id=native.QWEN, mtp="engine", lookup=None, wide_cache=True)
        return (dict(base, cores=4, ram_mib=24576, pinned_mib=128, inference=opts),
                "单卡使用 4,096 行预填窗口，适合长输入。引擎按显存和权重选择草稿。")
    if single and 7 <= vram <= 24 and sm >= 70:
        choices = [(r, p) for g, r, p in MAPPED if g <= vram]
        for total, locked in choices:
            if cores >= 8 and ram >= total * 1024 and pin >= locked * 1024:
                # Below 9 GiB the extra cache slots paid for more than
                # the two-step draft. At 10 GiB the result reversed.
                mtp = "0" if vram <= 8 else "2"
                draft = "优先给专家缓存留空间，关闭草稿" if mtp == "0" else "启用两步草稿"
                opts = dict(model_id=native.QWEN, mtp=mtp, lookup=0, cpu_experts=4)
                return (dict(base, cores=8, ram_mib=total * 1024, pinned_mib=locked * 1024,
                             codec_policy="mapped", inference=opts),
                        f"GPU 直读专家，CPU 协助预填，{draft}。{total} GiB RAM 已含 {locked} GiB 锁页额度。")
        total, locked = choices[-1]
        # Keep the same desktop headroom as native.defaults before suggesting large pins.
        if (host.get("available_bytes") or 0) < (total + 6) << 30:
            note = f"直读预计需 {total} GiB RAM，当前主存余量有限，建议保留普通内存。"
        elif host["physical_cores"] < 8:
            note = "直读配方需要 8 个物理核，本机核数不足。"
        else:
            note = f"确认主存余量后，可试 8 核、{total} GiB RAM（含 {locked} GiB 锁页）的 GPU 直读方案。"
        opts = dict(model_id=native.QWEN, mtp="0", lookup=0)
        return (dict(base, cores=min(cores, 8), pinned_mib=min(pin, 128), codec_policy="elastic", inference=opts),
                "动态缓存专家，尽量让传输与预填同时进行。" + note)
    return (dict(base, goal="decode", cores=min(cores, 8), pinned_mib=min(pin, 512)),
            "优先连续生成，由引擎按显存选择草稿深度，使用普通主存缓存专家。")


def recommend(host, devices, config):
    """Use only selected devices and authorized limits. No probing or model I/O."""
    try:
        base = _budget(host, devices, config)
    except native.Error as exc:
        return [dict(kind=k, title=t, reason=str(exc), config=None) for k, t in TITLES.items()]

    def offer(kind, cfg, reason):
        vram = sum(g["vram_mib"] for g in cfg["gpus"])
        if vram < 31 * 1024 and cfg["ram_mib"] < 26 * 1024 and cfg["codec_policy"] != "mapped":
            reason += "主存有限，可能需要反复从磁盘读取专家权重。"
        return dict(kind=kind, title=TITLES[kind], reason=reason, config=deepcopy(cfg))

    cores, pin = base["cores"], base["pinned_mib"]
    primary = base["gpus"][0]
    balanced = dict(base, cores=min(cores, 4), pinned_mib=min(pin, 128))
    fast, reason = _fast(base, native.helper_sms(base, devices)[0], host)
    context = min(base["context"], max(4096, 2 * base["max_tokens"]))
    economy = dict(base, cores=min(cores, 2), context=context, pinned_mib=min(pin, 64),
                   ram_mib=min(base["ram_mib"], 26 * 1024), goal="decode",
                   inference=dict(model_id=native.QWEN, mtp="0", lookup=0))
    # Avoid pushing experts to disk just to lower the GPU grant.
    if primary["vram_mib"] >= 7 * 1024 and base["ram_mib"] >= 26 * 1024:
        economy["gpus"] = [dict(primary, vram_mib=min(primary["vram_mib"], 12 * 1024))]
    return [
        offer("balanced", balanced, "兼顾首字和连续生成，由引擎分配显存、预填窗口和草稿。"),
        offer("fast", fast, reason + "Boost 会改变计算精度，需手动选择。"),
        offer("economy", economy, f"关闭草稿和原文查找，使用 {economy['cores']} 核、{context:,} 个上下文位置，长输入可能变慢。"),
    ]
