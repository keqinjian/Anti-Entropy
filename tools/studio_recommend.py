"""Qwen4 first-run candidates. Studio previews each with the native allocator."""
from copy import deepcopy
from math import isfinite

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
# Three 2048 x 512 Q6_K projections. Decimal MB / GB/s gives milliseconds.
EXPERT_MB = 3 * 2048 * 512 * (210 / 256) / 1e6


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


def _draft(sample, vram, link):
    """Price lost expert slots against ideal three-row verification savings."""
    # M5bf measured 1289 vs 887 slots at 7 GiB. Use uniform 8-of-256
    # routing as a first-run estimate until Bunny has actual misses.
    extra = (1289 - 887) * EXPERT_MB * 8 / 256 / link
    # A3B, approximating the active weights at Q6_K density. Verification
    # can share one weight read but must still compute all three rows.
    read = 3000 * (210 / 256) / sample["device_gbps"]
    compute = 6 / sample["fp32_tflops"]
    saved = max(read, compute) - max(read, 3 * compute) / 3
    return "2" if vram > 8 and extra < saved else "0"


def _fast(base, sm, host, sample):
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
        required = 4 if sample else 8
        # The fast recipe grants at most eight CPU workers. Measurements from
        # a larger pool would overestimate the host's share of the next tile.
        direct, slots, cost = _stream_cost(sample, cores if cores <= 8 else 0) if sample else (True, 4, "")
        for total, locked in choices:
            if direct and cores >= required and ram >= total * 1024 and pin >= locked * 1024:
                # Below 9 GiB the extra cache slots paid for more than
                # the two-step draft. At 10 GiB the result reversed.
                mtp = "0" if vram <= 8 else "2"
                if sample:
                    mtp = _draft(sample, vram, sample["mapped_gbps"])
                draft = "优先给专家缓存留空间，关闭草稿" if mtp == "0" else "启用两步草稿"
                opts = dict(model_id=native.QWEN, mtp=mtp, lookup=0)
                if slots:
                    opts.update(cpu_experts=slots)
                assist = "CPU 协助预填，" if slots else ""
                return (dict(base, cores=min(8, cores), ram_mib=total * 1024, pinned_mib=locked * 1024,
                             codec_policy="mapped", inference=opts),
                        f"{cost}GPU 直读专家，{assist}{draft}。{total} GiB RAM 已含 {locked} GiB 锁页额度。")
        total, locked = choices[-1]
        # Keep the same desktop headroom as native.defaults before suggesting large pins.
        if not direct:
            note = "本机分批上传更合适，可减少锁页内存占用。"
        elif (host.get("available_bytes") or 0) < (total + 6) << 30:
            note = f"直读预计需 {total} GiB RAM，当前主存余量有限，建议保留普通内存。"
        elif host["physical_cores"] < required:
            note = f"直读配方需要 {required} 个物理核，本机核数不足。"
        else:
            note = f"确认主存余量后，可试 {required} 核、{total} GiB RAM（含 {locked} GiB 锁页）的 GPU 直读方案。"
        mtp = _draft(sample, vram, sample["copy_gbps"]) if sample and ram >= total * 1024 else "0"
        opts = dict(model_id=native.QWEN, mtp=mtp, lookup=0)
        if sample:
            note = ("启用两步草稿。" if mtp == "2" else "关闭草稿，给专家缓存留空间。") + note
        return (dict(base, cores=min(cores, 8), pinned_mib=min(pin, 128), codec_policy="elastic", inference=opts),
                cost + "动态缓存专家，尽量让传输与预填同时进行。" + note)
    return (dict(base, goal="decode", cores=min(cores, 8), pinned_mib=min(pin, 512)),
            "优先连续生成，由引擎按显存选择草稿深度，使用普通主存缓存专家。")


def recommend(host, devices, config, *, calibration=None):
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
    sms = native.helper_sms(base, devices)
    samples = _measurements(calibration, base["gpus"], sms)
    fast, reason = _fast(base, sms[0], host, samples[0] if samples else None)
    if samples and len(samples) > 1:
        gpu, link = max(zip(base["gpus"], samples), key=lambda pair: pair[1]["copy_gbps"])
        local, memory = max(zip(base["gpus"], samples), key=lambda pair: pair[1]["device_gbps"])
        reason += (f"实测 GPU {gpu['gpu']} 主存上传最快（{link['copy_gbps']:.1f} GB/s），"
                   f"GPU {local['gpu']} 显存读取最快（{memory['device_gbps']:.0f} GB/s）。"
                   f"需要分层时可对照由 GPU {gpu['gpu']} 接收专家的方案。已保留所选卡序。")
    context = min(base["context"], max(4096, 2 * base["max_tokens"]))
    economy = dict(base, cores=min(cores, 2), context=context, pinned_mib=min(pin, 64),
                   ram_mib=min(base["ram_mib"], 26 * 1024), goal="decode",
                   inference=dict(model_id=native.QWEN, mtp="0", lookup=0))
    # Avoid pushing experts to disk just to lower the GPU grant.
    if (not calibration or len(sms) == 1) and primary["vram_mib"] >= 7 * 1024 and base["ram_mib"] >= 26 * 1024:
        economy["gpus"] = [dict(primary, vram_mib=min(primary["vram_mib"], 12 * 1024))]
    return [
        offer("balanced", balanced, "兼顾首字和连续生成，由引擎分配显存、预填窗口和草稿。"),
        offer("fast", fast, reason + "Boost 会改变计算精度，需手动选择。"),
        offer("economy", economy, f"关闭草稿和原文查找，使用 {economy['cores']} 核、{context:,} 个上下文位置，长输入可能变慢。"),
    ]
