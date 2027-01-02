"""Studio deployment contract. No engine, CUDA, filesystem probes or service state."""
if __package__:
    from .device_inventory import capabilities
else:
    from device_inventory import capabilities


GOALS = ("balanced", "decode", "ttft", "prefill", "throughput")
CODECS = ("baseline", "residency", "representation", "joint", "phase", "phase-fused", "elastic", "mapped", "adaptive")
QWEN = "qwen4-35b-a3b"
PERFORMANCE = "staged"
MIXED = (PERFORMANCE, "guarded")
BOOST_LAYOUTS = ("mapped", "elastic", "adaptive", "phase")
FLASH_IQ = "flash-iq"
BOOST_MODES = (*MIXED, FLASH_IQ)
FLASH = "qwen3.8-flash-next-q8g"
BONSAI27 = "ternary-bonsai-2.5-27b"
LEGACY_DEFAULTS = dict(kv_pool_tokens=0, kv_format="f32", codec_policy="baseline")
QWEN_KV_HINT = "Qwen4 自适应 KV 需要单卡单路、上下文大于 2,048。请关闭共享池、辅助预填和合批，或改用 FP32。"
FLASH_KV_HINT = "Flash 自适应 KV 需要单流和新建的 Graph 计划。请打开 Graph、关闭双流交错，或改用 FP32。"
LIMITS = ("ram_mib", "pinned_mib", "reserve_mib", "cores", "context", "max_tokens", "parallel", "kv_pool_tokens")
FIELDS = ("goal", "codec_policy", "kv_format", "inference", *LIMITS)
RT_OPTIONS = frozenset(("draft_dir", "duet", "rt_chain", "ahead"))
_DRAFT_FIELDS = {"model_id", "mtp", "lookup"}
_QWEN_FIELDS = _DRAFT_FIELDS | {"matmul", "cpu_experts", "wide_cache", "batch_verify", "prefill_helper",
                                "split", "window", "cuts", "stage_cuts"}
_FLASH_FIELDS = RT_OPTIONS | {"model_id", "graph", "checkpoint_mib", "turn_cache", "matmul"}


class Error(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def integer(value, field, minimum=1, maximum=2**31-1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise Error("invalid_budget", f"{field} 需要 {minimum}–{maximum} 之间的整数。")
    return value


def gpu_budget_mib(device, reserve_mib):
    """Inventory has no free-byte reading until the owner probes a selected GPU."""
    total, free = device["vram_bytes"], device.get("free_bytes")
    available = total if free is None else min(total, free)
    return max(0, (available >> 20) - reserve_mib)


def _default_gpu(devices, reserve):
    candidates = []
    for card in devices:
        budget = gpu_budget_mib(card, reserve)
        if budget:
            candidates.append((budget, card))
    if not candidates:
        return []
    # Prefer devices covered by the CUDA preview, then capacity and architecture.
    def priority(candidate):
        mib, device = candidate
        sm = device.get("sm") or 0
        return bool(capabilities(device).get("qwen_boost")), (mib + 512) // 1024, sm, mib

    budget, card = max(candidates, key=priority)
    return [dict(gpu=card["gpu"], vram_mib=budget)]


def defaults(host, devices, weights=""):
    reserve = 256
    available = host.get("available_bytes")
    if available is None:
        ram = min(16 * 1024, host.get("ram_bytes", 32 << 30) >> 21)
    else:
        # Leave 6 GiB or half the available RAM on small hosts. With room,
        # 26 GiB covers Qwen4's 40 x 630 MiB experts and staging without disk spill.
        mib = available >> 20
        ram = min(26 * 1024, max(mib // 2, mib - 6 * 1024))
    return dict(weights=weights, gpus=_default_gpu(devices, reserve), ram_mib=max(1, ram),
                pinned_mib=min(128, ram), reserve_mib=reserve, cores=min(4, host.get("physical_cores", 4)),
                context=8192, max_tokens=512, parallel=1, goal="balanced", port=0, inference={}, **LEGACY_DEFAULTS)


def valid_cuts(cuts, minimum):
    return (isinstance(cuts, list) and minimum <= len(cuts) <= 3
            and all(type(c) is int and 2 <= c < 40 for c in cuts)
            and cuts == sorted(set(cuts)))


def _replicas(cfg, opts, portable):
    if opts.get("model_id") != QWEN or opts.keys() - {"model_id", "replica_lanes", "replica_count"}:
        raise Error("replicas", "多副本仅适用于 Qwen4，不能叠加其他推理设置。")
    count = integer(opts.get("replica_count", 2), "副本组数", 2, 3)
    parallel = integer(cfg.get("parallel", 8), "并发路数", 1, 8)
    bounds = {(4, 2): (2, 3), (8, 2): (5, 6), (8, 3): (4, 5)}.get((parallel, count))
    if not bounds:
        raise Error("replicas", "四路支持双副本，八路支持双副本或三副本。")
    integer(opts["replica_lanes"], "首组并发路数", *bounds)
    return {} if portable else opts.copy()


def _draft_options(cfg, opts, portable):
    model = opts["model_id"]
    cpu = integer(opts.get("cpu_experts", 0), "CPU 协助预算", 0, 4)
    mtp, lookup = opts.get("mtp", "0" if cpu else "engine"), opts.get("lookup", 0 if cpu else None)
    if mtp not in ("engine", "auto", "0", "1", "2", "3", "4"):
        raise Error("invalid_draft", "MTP 支持引擎选择、自动调节或 0–4。")
    if lookup is not None:
        integer(lookup, "文本查找长度", 0, 30 if model == QWEN else 31)
    helper, wide = opts.get("prefill_helper", False), opts.get("wide_cache", False)
    split, window, cuts = opts.get("split"), opts.get("window"), opts.get("cuts")
    if type(helper) is not bool or (not helper and any(x is not None for x in (split, window, cuts))):
        raise Error("invalid_helper", "请先开启辅助预填，再指定分层或窗口。")
    if type(wide) is not bool or (wide and helper):
        raise Error("invalid_wide_cache", "单卡宽窗与辅助预填不能同时启用。")
    verify = opts.get("batch_verify", False)
    if type(verify) is not bool or (verify and (helper or (mtp in ("engine", "0") and not lookup))):
        raise Error("batch_verify", "单卡联合验证需要明确开启 MTP 或原文查找，不能搭配辅助预填。")
    math = opts.get("matmul", "strict")
    stage_cuts = opts.get("stage_cuts")
    if "stage_cuts" in opts:
        if portable:
            raise Error("stage_cuts", "固定分层与本机显卡顺序绑定，请移除偏好中的切点并在本机重新预览。")
        if not valid_cuts(stage_cuts, 1):
            raise Error("stage_cuts", "固定分层需要 1–3 个严格递增的整数切点，范围为 2–39。")
        if helper or wide or verify or (math != "strict" and len(stage_cuts) != 1):
            raise Error("stage_cuts", "固定分层仅双卡支持 Boost，不能搭配辅助预填、单卡宽窗或联合验证。")
        grants = cfg.get("gpus")
        if grants is not None and (not isinstance(grants, list) or len(grants) != len(stage_cuts) + 1):
            raise Error("stage_cuts", "固定分层需要 2–4 张显卡，切点数应比显卡数少一。请核对显卡顺序。")
    if math not in ("strict", *MIXED) or (helper and math != "strict" and (window != 4096 or math != PERFORMANCE)):
        raise Error("invalid_matmul", "Boost 适用于单卡、双卡单路 Qwen4 或 4,096 行的辅助预填。")
    if cpu and cfg["codec_policy"] == "elastic" and (math != "strict" or mtp != "0"):
        raise Error("cpu_experts", "双路动态缓存需使用日用档，关闭 MTP、原文查找、大窗口、辅助预填和联合验证。")
    if cpu and (wide or helper or verify or mtp not in ("0", "1", "2", "auto") or lookup != 0):
        raise Error("cpu_experts", "CPU 协助需关闭大窗口、辅助预填、联合验证和原文查找。单路 MTP 可选自动、1 或 2 步。")
    custom = math != "strict" or wide or helper or verify or stage_cuts is not None or mtp != "engine" or lookup is not None
    opts = dict(model_id=model, mtp=mtp, lookup=lookup) if custom else {}
    if stage_cuts:
        opts["stage_cuts"] = stage_cuts.copy()
    if cpu and not portable:
        opts["cpu_experts"] = cpu
    if math != "strict":
        opts["matmul"] = math
    if wide:
        opts["wide_cache"] = True
    if verify:
        opts["batch_verify"] = True
    if helper:
        if split is not None:
            integer(split, "辅助卡层数", 2, 39)
        if window is not None:
            integer(window, "辅助预填窗口", 128, 4096)
        opts.update(prefill_helper=True, split=split, window=window)
        if cuts is not None:
            if split is not None or not valid_cuts(cuts, 2):
                raise Error("helper_cuts", "分界需为 2–39 之间的递增整数，不能与双卡层数同时指定。")
            opts["cuts"] = cuts.copy()
    return opts


def _flash_options(opts, portable):
    math = opts.get("matmul", "strict")
    if math not in ("strict", FLASH_IQ):
        raise Error("invalid_matmul", "Flash 仅支持日用严格档或预览确认的 Flash Boost。")
    graph, path = opts.get("graph", False), opts.get("draft_dir", "")
    if type(graph) is not bool or not isinstance(path, str) or (portable and "draft_dir" in opts):
        raise Error("invalid_flash", "请核对 Graph 设置。导入偏好不能包含 RT 目录。")
    if not path.strip():
        path = ""
    checkpoint = integer(opts.get("checkpoint_mib", 0), "断点上限", 0)
    turn = opts.get("turn_cache", False)
    if type(turn) is not bool or (turn and not (graph and checkpoint)):
        raise Error("flash_turn", "加速追问需要开启 Graph 并设置正数断点预算。")
    duet = opts.get("duet", False)
    if type(duet) is not bool or (duet and not path):
        raise Error("flash_duet", "双流交错需要先配置本机 Flash RT 草稿。")
    chain = False if portable else opts.get("rt_chain", False)
    if (type(chain) is not bool and chain != "auto") or (chain and not path):
        raise Error("flash_chain", "三行验证需要先配置本机 Flash RT 草稿。")
    ahead = False if portable else opts.get("ahead", False)
    if type(ahead) is not bool or (ahead and (duet or not graph or not chain)):
        raise Error("flash_ahead", "提前验证需要开启 Graph、选择 RT 自动或双步，并关闭双流交错。")
    opts = (dict(model_id=FLASH, graph=graph, checkpoint_mib=checkpoint, draft_dir=path)
            if graph or checkpoint or path or math == FLASH_IQ else {})
    if math == FLASH_IQ:
        opts["matmul"] = math
    if turn:
        opts["turn_cache"] = True
    if duet:
        opts["duet"] = True
    if chain:
        opts["rt_chain"] = chain
    if ahead:
        opts["ahead"] = True
    return opts


def normalize(raw, *, portable=False, model_id=None):
    """Read pre-U2 fields, bind the model, then collapse default controls."""
    if not isinstance(raw, dict):
        raise Error("invalid_config", "请提交完整的部署配置。")
    cfg = {**LEGACY_DEFAULTS, "inference": {}, **raw}
    opts = cfg["inference"]
    if not isinstance(opts, dict):
        raise Error("invalid_inference", "请选择当前模型的推理参数。")
    mtp, lookup = cfg.pop("bonsai_mtp", "engine"), cfg.pop("bonsai_lookup", None)
    if mtp != "engine" or lookup is not None:
        legacy = dict(model_id=BONSAI27, mtp=mtp, lookup=lookup)
        if opts and {**legacy, **opts} != legacy:
            raise Error("invalid_inference", "新旧草稿参数不一致，请重新选择。")
        opts = legacy
    if not opts:
        return cfg
    model = opts.get("model_id")
    if portable:
        model_id = cfg.get("model_id")
    if model_id is not None and model_id != model:
        raise Error("inference_model", "推理选项与当前模型不匹配，请重置推理参数后再预览。")
    if "replica_lanes" in opts:
        cfg["inference"] = _replicas(cfg, opts, portable)
    elif (model == QWEN and opts.keys() <= _QWEN_FIELDS) or (model == BONSAI27 and opts.keys() <= _DRAFT_FIELDS):
        cfg["inference"] = _draft_options(cfg, opts, portable)
    elif model == FLASH and opts.keys() <= _FLASH_FIELDS:
        cfg["inference"] = _flash_options(opts, portable)
    else:
        raise Error("invalid_inference", "未知的模型或推理选项。")
    return cfg


def matmul(config):
    return config.get("inference", {}).get("matmul", "strict")


def expert_pair(config):
    return (config.get("codec_policy") == "elastic" and config["parallel"] == 2
            and bool(config["inference"].get("cpu_experts")))


def qwen_boost_layout(config):
    opts = config.get("inference", {})
    mode = config.get("codec_policy", "baseline")
    if opts.get("prefill_helper"):
        return mode == "phase" and opts.get("window") == 4096
    cards = len(config.get("gpus", config.get("vram_mib", ())))
    if opts.get("replica_lanes") or cards > 2 or (cards == 2 and config["parallel"] != 1):
        return False
    if mode == "baseline":
        return True
    return config["parallel"] == 1 and mode in BOOST_LAYOUTS


def _drop_options(config, names):
    opts = {k: v for k, v in config["inference"].items() if k not in names}
    config["inference"] = normalize(dict(config, inference=opts))["inference"]


def reset_matmul(config, notes):
    """A saved preference describes the previous choice, never a new authorization."""
    if matmul(config) in BOOST_MODES:
        _drop_options(config, {"matmul"})
        notes.append("原配置使用高性能档，本次已回到日用。预览确认模型后，可手动重新选择高性能。")


def reset_stage_cuts(config, notes):
    if config["inference"].get("stage_cuts"):
        _drop_options(config, {"stage_cuts"})
        notes.append("显卡已变化，已清除固定分层。请按新显卡顺序重新预览。")


def reset_kv(config, notes):
    if config.get("kv_format") == "adaptive":
        config["kv_format"] = "f32"
        notes.append("原配置允许自适应 KV。更换权重或设备后已恢复 FP32，如需压缩历史请重新选择。")


def reset_fusion(config, notes):
    if config.get("codec_policy") == "phase-fused":
        config["codec_policy"] = "phase"
        notes.append("已保留分阶段驻留。实验性融合计算可能改变回答，请在本机重新选择。")


def reset_rt(config, notes):
    if config["inference"].get("draft_dir"):
        _drop_options(config, RT_OPTIONS)
        notes.append("原显卡或 RT 草稿目录不可用，已关闭草稿、双流与提前验证。请在「图与断点」中重新选择。")


def unbind_devices(config, messages):
    """Drop only choices tied to the old placement. Leave draft depth and user budgets editable."""
    messages.append("无法确认原显卡，已解除整组设备分配，请重新选卡。")
    result = dict(config, gpus=[])
    opts = config["inference"]
    if opts.get("replica_lanes"):
        result["inference"] = {}
        messages.append("已关闭多副本。")
    if opts.get("prefill_helper"):
        _drop_options(result, {"prefill_helper", "cuts", "split", "window"})
        messages.append("已清除辅助预填分层。")
    reset_stage_cuts(result, messages)
    reset_rt(result, messages)
    reset_matmul(result, messages)
    reset_fusion(result, messages)
    reset_kv(result, messages)
    return result


def check_kv(config, model_id=None):
    """Validate the operator's grant before the engine decides the physical layout."""
    policy = config.get("kv_format", "f32")
    if policy == "f32":
        return
    if policy != "adaptive":
        raise Error("invalid_kv_format", "历史精度请选择 FP32 或自适应 KV。")
    opts = config["inference"]
    model = model_id or opts.get("model_id")
    single = config["parallel"] == 1 and not config["kv_pool_tokens"]
    if model == FLASH:
        if not single or not opts.get("graph") or opts.get("duet"):
            raise Error("invalid_kv_format", FLASH_KV_HINT)
    elif model and model != QWEN:
        raise Error("invalid_kv_format", "仅 Qwen4 和 Flash Next 支持自适应 KV。请改用 FP32。")
    elif (not single or len(config.get("gpus", config.get("vram_mib", ()))) != 1 or config["context"] <= 2048
          or opts.get("prefill_helper") or opts.get("batch_verify") or opts.get("replica_lanes")):
        raise Error("invalid_kv_format", QWEN_KV_HINT)


def check_limits(raw, host=None, *, model_id=None):
    """Validate budgets and model-specific policies, including portable preferences."""
    if raw["goal"] not in GOALS:
        raise Error("invalid_goal", "请选择已登记的运行目标。")
    codec, opts = raw["codec_policy"], raw["inference"]
    if codec not in CODECS:
        raise Error("invalid_codec", "请选择已登记的压缩与驻留策略。")
    model = model_id or opts.get("model_id")
    for field in LIMITS:
        integer(raw[field], field, 0 if field in ("pinned_mib", "reserve_mib", "kv_pool_tokens") else 1)
    if host and "physical_cores" in host:
        integer(raw["cores"], "cores", 1, host["physical_cores"])
    integer(raw["parallel"], "parallel", 1, 8)
    if model in (QWEN, BONSAI27, FLASH):
        integer(raw["context"], "上下文", 1, 262144)
    if raw["max_tokens"] >= raw["context"] or raw["pinned_mib"] > raw["ram_mib"]:
        raise Error("invalid_budget", "输出上限需小于上下文，锁页内存需计入 RAM。")
    pool, context, lanes = raw["kv_pool_tokens"], raw["context"], raw["parallel"]
    capacity = ((context + 63) // 64) * 64 * lanes
    if pool and (lanes < 2 or context <= 2048 or pool % 64 or not context <= pool <= capacity):
        raise Error("invalid_budget", "共享 KV 池要求多路、每路上下文大于 2048，"
                    f"池大小为 {context}–{capacity} 之间的 64 倍数。填 0 可关闭。")

    if model:
        if model != QWEN and codec in ("elastic", "mapped", "adaptive"):
            raise Error("invalid_codec", "动态专家缓存和 GPU 直取只支持 Qwen4。")
        if model != FLASH and codec == "phase-fused":
            raise Error("invalid_codec", "实验性融合计算只支持 Flash Next。")
        if model == BONSAI27 and codec not in ("baseline", "representation"):
            raise Error("invalid_codec", "Bonsai 27B 仅支持默认分配或表示优化。")
    if matmul(raw) in MIXED and not qwen_boost_layout(raw):
        raise Error("invalid_matmul", "Boost 的低显存或双卡分层方案需单路。辅助预填需分阶段布局。")
    if model == BONSAI27 and pool:
        raise Error("invalid_budget", "Bonsai 需要独立上下文，请关闭共享 KV 池。")
    if (model == FLASH or (model == BONSAI27 and opts)) and lanes != 1:
        raise Error("invalid_draft", "Bonsai 草稿和 Flash 推理选项仅支持单路。")
    if opts.get("ahead") and (codec != "phase" or raw["cores"] < 2):
        raise Error("flash_ahead", "提前验证需要分阶段驻留和至少两个 CPU 核心。")
    if opts.get("cpu_experts") and codec == "elastic":
        if lanes != 2 or pool or raw["cores"] < 4 or context < 512:
            raise Error("cpu_experts", "动态缓存的 CPU 协助需要双路、独立 KV、至少 4 个物理核和每路 512 个上下文位置。")
    elif opts.get("cpu_experts"):
        pair = lanes == 2 and pool
        if pair and opts["mtp"] != "0":
            raise Error("cpu_experts", "双路 CPU 协助需关闭 MTP。请改为单路或关闭草稿。")
        if codec != "mapped" or raw["cores"] < 4 or (lanes != 1 and not pair):
            raise Error("cpu_experts", "CPU 协助需要 GPU 直取专家、至少 4 个物理核，选择单路或开启共享 KV 池的双路。")
    if opts.get("replica_lanes"):
        count = opts.get("replica_count", 2)
        integer(context, "多副本每路上下文", 4096, 262144)
        if pool or raw["cores"] < count or codec != "baseline":
            raise Error("replicas", f"多副本需要默认分配、独立上下文和至少 {count} 个物理核，请关闭共享 KV 池。")
    if opts.get("batch_verify") and lanes < 2:
        raise Error("batch_verify", "联合验证需要 2–8 路并发。")
    if opts.get("wide_cache") and (
            raw["goal"] not in ("balanced", "decode") or codec not in ("baseline", "phase")
            or context < 4096 or (codec == "phase" and lanes != 1)):
        raise Error("invalid_wide_cache", "单卡宽窗需均衡或连续生成、至少 4,096 个上下文位置，支持默认布局或单路分阶段驻留。")


def _check_layout(raw):
    opts, count = raw["inference"], len(raw["gpus"])
    if opts.get("replica_lanes"):
        if raw["parallel"] == 4 and count != 2:
            raise Error("replicas", "四路双副本需要两张显卡，每组独占一张。")
        if count < opts.get("replica_count", 2):
            raise Error("replicas", "每组副本至少需要一张独立显卡。")
    if raw["codec_policy"] == "elastic" and raw["parallel"] == 2 and (not opts.get("cpu_experts") or count != 1):
        raise Error("cpu_experts", "双路动态缓存需选一张显卡并指定 CPU 协助预算，或切回默认分配。")
    if opts.get("cpu_experts") and count > 1 and (count != 2 or raw["parallel"] != 1):
        raise Error("cpu_experts", "CPU 协助支持单卡或双卡单路 Qwen4。请调整配置或关闭协助。")
    if opts.get("wide_cache") and count != 1:
        raise Error("invalid_wide_cache", "单卡宽窗仅支持一张显卡。请重新选卡或关闭此预设。")
    if opts.get("batch_verify") and count != 1:
        raise Error("batch_verify", "工作台的联合验证仅支持单卡。请重新选卡或关闭此选项。")
    if opts.get("prefill_helper"):
        if raw["codec_policy"] not in ("baseline", "phase"):
            raise Error("manual_codec", "辅助预填支持默认分配与按长度分段。请切回默认后重新预览。")
        if count < 2 or raw["cores"] < count:
            raise Error("helper_devices", "辅助预填需要 2–4 张显卡，每张卡至少分配一个物理核。")
        if opts["split"] and count != 2:
            raise Error("helper_split", "双卡层数只适用于两卡。三、四卡请按顺序指定分界或改为自动分层。")
        if opts.get("cuts") and len(opts["cuts"]) != count-1:
            raise Error("helper_cuts", "每张辅助卡都需要一个分界。请核对显卡顺序或改为自动分层。")
    if opts.get("draft_dir") and (count != 2 or not opts["graph"] or not opts["checkpoint_mib"]):
        raise Error("flash_draft", "使用 RT 草稿请选两张卡、打开 Graph 并预留断点。")


def deployment(source, *, model_id=None, host=None, require_weights=True):
    """Shared schema for local presets, previews and launches. No hardware or file access."""
    raw = normalize(source, model_id=model_id)
    if not require_weights:
        raw.setdefault("weights", "")
    if set(raw) != {"weights", "gpus", "port", *FIELDS} or not isinstance(raw["weights"], str):
        raise Error("invalid_config", "请提交完整的设备、预算、目标和模型路径。")
    integer(raw["port"], "port", 0, 65535)
    if not isinstance(raw["gpus"], list) or not 1 <= len(raw["gpus"]) <= 4:
        raise Error("invalid_gpu", "请选择 1 到 4 张可用显卡。")
    seen = set()
    for grant in raw["gpus"]:
        if not isinstance(grant, dict) or set(grant) != {"gpu", "vram_mib"}:
            raise Error("invalid_gpu", "每张卡都需要设备编号和显存上限。")
        gpu = integer(grant["gpu"], "gpu", 0)
        if gpu in seen:
            raise Error("invalid_gpu", "显卡编号重复，请重新选择。")
        seen.add(gpu)
        integer(grant["vram_mib"], "vram_mib")
    model_id = model_id or source.get("inference", {}).get("model_id")
    check_limits(raw, host, model_id=model_id)
    check_kv(raw, model_id)
    _check_layout(raw)
    return raw


def compact_config(config):
    """New default controls must not fork old state or invalidate old presets."""
    result = {k: v for k, v in config.items() if k not in LEGACY_DEFAULTS or v != LEGACY_DEFAULTS[k]}
    if not result.get("inference"):
        result.pop("inference", None)
    return result
