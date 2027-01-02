"""Pure checks linking the user's grants, native placement and Studio controls."""

if __package__:
    from . import device_inventory
    from .studio_config import (BOOST_LAYOUTS, BOOST_MODES, FLASH, FLASH_IQ, MIXED, PERFORMANCE, QWEN,
                                Error, check_kv, expert_pair, matmul, normalize, qwen_boost_layout)
else:
    import device_inventory
    from studio_config import (BOOST_LAYOUTS, BOOST_MODES, FLASH, FLASH_IQ, MIXED, PERFORMANCE, QWEN,
                               Error, check_kv, expert_pair, matmul, normalize, qwen_boost_layout)


KV_FIELDS = ("kv_format", "kv_layers", "kv_fp16_layers", "kv_i8_layers", "kv_bytes", "kv_f32_bytes",
             "kv_prefix_tokens", "kv_fp16_prefix_tokens")
LAYOUT = (*KV_FIELDS, "model_id", "variant", "matmul", "codec_policy", "context_per_lane", "kv_pool_tokens", "kv_pool_bytes",
          "prefill_window", "flash_prefill_split", "resident_expert_layers", "projection_cache_bytes", "vram_bytes",
          "expert_cache_slots", "mapped_expert_bytes", "mapped_embedding_bytes", "peak_pinned_bytes", "pinned_bytes",
          "file_embedding_bytes", "embedding_staging_bytes", "stages", "prefill_helper", "ssd_backing_bytes",
          "cpu_gate_slots", "cpu_gate_workers", "cpu_upload_workers", "elastic_slots", "batch_decode", "prefill_slice",
          "prefix_cache", "share_prefix", "document_slots", "document_bytes", "handoff",
          "flash_ahead", "flash_packed_experts", "flash_fused_fp32",
          "graph", "sgemm", "batch_verify", "flash_checkpoint_bytes", "flash_draft_bytes", "flash_turn_cache",
          "mtp_max", "adaptive_mtp", "mtp_cost", "lookup_max", "bunny_profile", "bunny_revision")


def changed_layout(expected, actual):
    """Compare execution choices, excluding load times and free memory snapshots."""
    if expected is actual:
        return False
    # A requested Flash duet may fall back to a single stream at launch.
    fallback = (expected.get("flash_duet") and actual.get("flash_duet") is False
                and actual.get("flash_duet_reason") and actual.get("parallel") == 1)
    if not fallback and any(expected.get(k) != actual.get(k) for k in ("parallel", "flash_duet")):
        return True
    if any(expected.get(k) != actual.get(k) for k in LAYOUT):
        return True
    old, new = expected.get("replicas") or (), actual.get("replicas") or ()
    return len(old) != len(new) or any(changed_layout(a, b) for a, b in zip(old, new))


def qwen_initial_layout(config):
    """Translate single-lane layouts exactly representable by Bunny's recipe axes."""
    opts, codec = config.get("inference", {}), config.get("codec_policy")
    cards = len(config.get("gpus", ()))
    if (opts.get("model_id") != QWEN or codec not in BOOST_LAYOUTS or config.get("goal") != "balanced"
            or config.get("parallel") != 1 or cards not in (1, 2)
            or (cards == 2 and (codec == "elastic" or opts.get("wide_cache")))
            or (opts.get("cpu_experts") and codec != "mapped")
            or opts.keys() - {"model_id", "matmul", "wide_cache", "cpu_experts", "mtp", "lookup"}):
        return None
    mtp, lookup = opts.get("mtp", "engine"), opts.get("lookup")
    if mtp not in ("engine", "auto", "0", "1", "2") or lookup not in (None, 0, 7, 15):
        return None
    recipe = dict(codec=codec)
    if matmul(config) in MIXED or opts.get("wide_cache"):
        recipe["cache"] = "auto"
    if opts.get("wide_cache"):
        recipe["window"] = 4096
    if opts.get("cpu_experts"):
        recipe["cpu_experts"] = opts["cpu_experts"]
    if mtp != "engine":
        recipe["mtp"] = mtp
    if lookup is not None:
        recipe["lookup"] = lookup
    return recipe


def bunny_layout(config):
    """Both Flash Boost and ahead require phase for the entire trial."""
    if qwen_initial_layout(config):
        return True
    required = "phase" if matmul(config) == FLASH_IQ or config.get("inference", {}).get("ahead") else "baseline"
    return config.get("codec_policy", "baseline") == required


def bunny_owner_options(config):
    """Return options owned by the operator, or None for a conflicting manual plan."""
    opts = config["inference"]
    if not opts or qwen_initial_layout(config):
        return []
    if (opts.get("model_id") == QWEN and len(config["gpus"]) in (1, 2)
            and opts.keys() <= {"model_id", "matmul", "mtp", "lookup", "wide_cache"}
            and opts["mtp"] == "engine" and opts["lookup"] is None):
        if opts.get("wide_cache"):
            # Native recipes always start from the balanced goal.
            return [] if len(config["gpus"]) == 1 and config["goal"] == "balanced" and config["parallel"] == 1 else None
        if matmul(config) in MIXED and config["parallel"] == 1:
            return []
    if (opts.get("model_id") == FLASH and opts["draft_dir"] and opts.get("turn_cache")
            and len(config["gpus"]) == 2 and not opts.get("duet")):
        flags = ["--flash-checkpoint-mib", str(opts["checkpoint_mib"]), "--flash-draft", opts["draft_dir"]]
        if opts.get("ahead") and opts.get("rt_chain") == "auto" and config["goal"] == "balanced":
            return [*flags, "--flash-ahead"]
        if not opts.get("rt_chain"):
            return flags
    return None


def qwen_tuning_base(config, plan=None, *, keep_cache=True):
    """Keep the operator's precision and grants. Bunny owns layout, draft and CPU work."""
    opts = config["inference"]
    keep = {k: opts[k] for k in ("matmul", "wide_cache") if k in opts}
    if not keep_cache or (plan and plan.get("projection_cache_bytes") == 0):
        keep.pop("wide_cache", None)
    if keep:
        keep["model_id"] = QWEN
    return normalize(dict(config, inference=keep, codec_policy="baseline", goal="balanced"))


def bunny_handoff(config, *, supports_ahead=False, plan=None):
    """Offer a separate calibration setup without changing the saved deployment."""
    opts = config["inference"]
    if opts.get("model_id") == FLASH and opts.get("draft_dir") and config["codec_policy"] in ("baseline", "phase"):
        if supports_ahead and opts.get("ahead"):
            keep, mode = dict(opts, rt_chain="auto"), "phase"
        else:
            keep = {k: v for k, v in opts.items() if k not in ("rt_chain", "ahead")}
            mode = "phase" if matmul(config) == FLASH_IQ else "baseline"
        target = normalize(dict(config, inference=keep, codec_policy=mode, goal="balanced"))
    elif (opts.get("model_id", (plan or {}).get("model_id", QWEN)) == QWEN
          and config["parallel"] == 1 and len(config["gpus"]) <= 2
          and not opts.get("prefill_helper") and (opts or config["codec_policy"] in BOOST_LAYOUTS)):
        target = qwen_tuning_base(config, plan)
    else:
        return None
    if target != config and bunny_owner_options(target) is not None:
        return dict(inference=target["inference"], codec_policy=target["codec_policy"], goal=target["goal"])


def helpers(plan):
    head = plan.get("prefill_helper")
    return [head, *head.get("following", ())] if head else []


def flash_rt_pair(config, devices):
    return device_inventory.flash_rt_pair(device_inventory.selected(config, devices))


def helper_sms(config, devices):
    return [d.get("sm", 0) for d in device_inventory.selected(config, devices)]


def qwen_boost_mode(config, devices):
    """Choose a candidate on known devices. The native preview confirms feasibility."""
    if config.get("inference", {}).get("model_id", QWEN) != QWEN or not qwen_boost_layout(config):
        return None
    cards = device_inventory.selected(config, devices)
    modes = [device_inventory.capabilities(d)["qwen_boost"] for d in cards]
    if not cards or not all(modes):
        return None
    if config.get("inference", {}).get("prefill_helper"):
        return PERFORMANCE if device_inventory.staged_helpers(cards) else None
    return "guarded" if "guarded" in modes else PERFORMANCE


def needs_phase(config, devices):
    return config["inference"].get("prefill_helper") and (
        matmul(config) == PERFORMANCE or 70 in helper_sms(config, devices))


def check_volta_cuts(config, devices, ends):
    for sm, end in zip(helper_sms(config, devices)[1:], ends):
        if sm == 70 and end > 20:
            raise Error("helper_cuts", "高性能档的 SM 70 副卡只能处理第 0–19 层。请将其结束切点调至 20 以内或恢复自动分段。")


def check_staged_helpers(config, plan, devices, chain):
    primary = plan["stages"][0]
    parts = [primary, *chain]
    ends = [s.get("layers", s.get("end", 0)) for s in chain]
    if (not plan.get("sgemm") or plan.get("batch_verify") or plan.get("codec_policy") != "phase"
            or plan.get("resident_expert_layers") != 40 or primary.get("end") != 40 or primary.get("begin") != 0
            or ends[0] < 2 or any(s.get("begin", 0) != a or not a < b < 40
                                  for s, a, b in zip(chain, [0, *ends[:-1]], ends))
            or any(not 0 < s.get("bytes", 0) <= (g["vram_mib"] << 20) for s, g in zip(parts, config["gpus"]))
            or plan.get("vram_bytes") != sum(s["bytes"] for s in parts)):
        raise Error("helper_mismatch", "混合预填未按所选显存分配、主卡全驻留和连续分层执行。请重新预览或改用日用。")
    check_volta_cuts(config, devices, ends)


def replica_specs(config):
    gpus, first = config["gpus"], config["inference"]["replica_lanes"]
    if config["inference"].get("replica_count") == 3:
        return ((gpus[:1], first, 4096), (gpus[1:-1], 7-first, 2048), (gpus[-1:], 1, 2048))
    return ((gpus[:1], first, 4096), (gpus[1:], config["parallel"]-first, 2048))


def check_replicas(config, plan):
    specs = replica_specs(config)
    count = len(specs)
    groups = plan.get("replicas") or []
    expected = dict(model_id=QWEN, matmul="strict", context_per_lane=config["context"], kv_pool_tokens=0,
                    sgemm=True, adaptive_mtp=True, lookup_max=7,
                    resident_expert_layers=40, max_expert_h2d_per_step=0)
    if (plan.get("replica_count") != count or len(groups) != count or plan.get("parallel") != config["parallel"]
            or not plan.get("batch_decode") or not plan.get("batch_verify")
            or any(p.get(k) != v for p in [plan, *groups] for k, v in expected.items())
            or any(p.get("prefill_helper") or p.get("cpu_gate_slots") for p in [plan, *groups])):
        raise Error("replicas", "副本数量、计算档、独立上下文或联合验证与设置不符。请重新预览。")

    def share(n, i):
        return n // count + (i < n % count)

    ram = sum(p.get("ram_limit_bytes", 0) for p in groups)
    pinned = peak = total = 0
    stages = []
    for i, (grants, lanes, window) in enumerate(specs):
        p = groups[i]
        required = dict(replica=i, parallel=lanes, prefill_window=window, codec_policy="baseline",
                        batch_decode=lanes > 1, batch_verify=lanes > 1,
                        cores=share(config["cores"], i), ram_limit_bytes=share(ram, i),
                        pinned_limit_bytes=share(config["pinned_mib"] << 20, i))
        if (any(p.get(k) != v for k, v in required.items()) or ram > config["ram_mib"] << 20
                or not 0 <= p.get("pinned_bytes", -1) <= p.get("peak_pinned_bytes", -1) <= p["pinned_limit_bytes"]
                or max(p.get("peak_host_bytes", 0), p["peak_pinned_bytes"] + p.get("ple_mapping_bytes", 0)
                       + (256 << 20)) > p["ram_limit_bytes"]
                or any(p.get(k) for k in ("mapped_embedding_bytes", "mapped_expert_bytes", "ssd_backing_bytes",
                                          "expert_cache_slots", "decode_extra_slots"))):
            raise Error("replicas", f"副本 {'ABC'[i]} 的并发、窗口、驻留或主机配额与预算不符。")
        # Stages may be reordered within a group. Charge each physical GPU exactly once.
        caps = {g["gpu"]: g["vram_mib"] << 20 for g in grants}
        end = used = 0
        for s in p.get("stages", ()):
            if (s.get("replica") != i or s.get("begin") != end or s.get("end", 0) <= end
                    or not 0 < s.get("bytes", 0) <= caps.pop(s.get("gpu"), 0)
                    or s.get("kv_loan_slots") or s.get("decode_extra_slots")):
                raise Error("replicas", f"副本 {'ABC'[i]} 的显卡、分层或显存用量与预算不符。")
            end = s["end"]
            used += s["bytes"]
            stages.append(s)
        if caps or end != 40 or used != p.get("vram_bytes"):
            raise Error("replicas", f"副本 {'ABC'[i]} 未按选卡和显存额度常驻全部 40 层。")
        total += used
        if plan.get("parallel_load"):
            peak += p["peak_pinned_bytes"]
        else:
            peak = max(peak, pinned + p["peak_pinned_bytes"])
        pinned += p["pinned_bytes"]
    if (stages != plan.get("stages") or total != plan.get("vram_bytes")
            or pinned != plan.get("pinned_bytes") or peak != plan.get("peak_pinned_bytes")):
        raise Error("replicas", "各组分配与副本总账不符。请重新预览。")


def check_kv_plan(config, plan):
    # A Bunny grant opens a choice. An omitted action still runs the FP32 control.
    requested = chosen = config.get("kv_format", "f32")
    grant = plan.get("bunny", {})
    if grant.get("format") == "bunny-service-v2":
        chosen = plan.get("bunny_recipe", {}).get("kv", "f32")
        if grant.get("requested_kv_format", "f32") != requested or chosen not in ("f32", requested):
            raise Error("kv_mismatch", "Bunny 的 KV 授权与当前配置不同。请重新预览并校准。")
    elif grant and requested != "f32":
        raise Error("kv_mismatch", "自适应 KV 需要 Bunny v2。请重新校准或改用 FP32。")
    if chosen == "f32" and any(p.get("kv_format", "f32") != "f32" or p.get("kv_fp16_layers")
                               or p.get("kv_i8_layers") for p in (plan, *plan.get("replicas", ()))):
        raise Error("kv_mismatch", "本次应使用 FP32 历史，引擎却报告了压缩的 KV。请重新预览。")
    if requested == "f32":
        return

    model = plan.get("model_id")
    check_kv(config, model)
    if (model not in (QWEN, FLASH) or plan.get("parallel") != 1 or plan.get("context_per_lane") != config["context"]
            or plan.get("kv_pool_tokens") != 0 or plan.get("batch_decode") or plan.get("batch_verify")
            or plan.get("prefill_helper") or plan.get("flash_duet") or (model == FLASH and not plan.get("graph"))):
        raise Error("kv_mismatch", "引擎未按配置提供单路私有 KV。请核对模型、上下文和 Graph 设置。")
    layers, half, i8 = (plan.get(k, -1) for k in ("kv_layers", "kv_fp16_layers", "kv_i8_layers"))
    if i8 == layers:
        layout = "prefix8" if plan.get("kv_prefix_tokens") else "i8"
    elif half == layers:
        layout = "f16"
    else:
        layout = "mixed" if half or i8 else "f32"
    used, full = plan.get("kv_bytes", 0), plan.get("kv_f32_bytes", 0)
    if (layers <= 0 or min(half, i8) < 0 or half + i8 > layers or plan.get("kv_format") != layout
            or not 0 < used <= full or (layout == "f32") != (used == full)):
        raise Error("kv_mismatch", "引擎返回的 KV 精度、层数或占用不完整或不一致。请升级引擎后重新预览。")


def check_stage_cuts(config, plan):
    stages = plan.get("stages") or []
    grants = config["gpus"]
    bounds = [0, *config["inference"]["stage_cuts"], 40]
    if (plan.get("prefill_helper") or len(stages) != len(grants) or len(bounds) != len(stages) + 1
            or (len(stages) >= 3 and plan.get("resident_expert_layers") != 40)
            or any(stage.get("gpu") != grant["gpu"] or stage.get("begin") != bounds[i]
                   or stage.get("end") != bounds[i+1] or not 0 < stage.get("bytes", 0) <= (grant["vram_mib"] << 20)
                   for i, (stage, grant) in enumerate(zip(stages, grants)))
            or plan.get("vram_bytes") != sum(stage["bytes"] for stage in stages)):
        raise Error("stage_mismatch", "引擎未按指定显卡顺序、切点和显存预算分配 40 层。请重新预览。")


def _check_cpu(config, plan):
    opts = config["inference"]
    assist = opts
    if (plan.get("bunny", {}).get("format") == "bunny-service-v2"
            and (not opts or (opts.get("model_id") == QWEN and bunny_layout(config)
                              and bunny_owner_options(config) is not None))):
        assist = plan.get("bunny_recipe", {})
    cpu = assist.get("cpu_experts", 0)
    if plan.get("cpu_gate_slots", 0) != cpu:
        raise Error("cpu_experts", "CPU 协助预算与所选设置不符。请核对 AVX2/FMA、锁页额度和显存，或关闭协助。")
    if expert_pair(config):
        # The native plan sees the actual upload slots after other reservations.
        loaders = plan.get("cpu_upload_workers", 0)
        workers = config["cores"] - 1 - loaders
        expected = dict(model_id=QWEN, matmul="strict", codec_policy="elastic", parallel=2,
                        batch_decode=True, batch_verify=False, graph=False, sgemm=True,
                        prefill_window=512, prefill_slice=512, prefix_cache=False, kv_pool_tokens=0,
                        mtp_max=0, lookup_max=0, adaptive_mtp=False, mapped_expert_bytes=0, cpu_gate_workers=workers)
        if (loaders < 0 or workers < 3 or any(plan.get(k) != v for k, v in expected.items())
                or plan.get("elastic_slots", 0) < 256
                or plan["elastic_slots"] != plan.get("expert_cache_slots")):
            raise Error("cpu_experts", "双路动态缓存的合批、预填窗口或 CPU 分工与所选设置不符。请重新预览。")
    elif cpu and plan.get("model_id") == FLASH:
        stages = plan.get("stages", [])
        if (len(stages) != 1 or not stages[0].get("host_slots") or plan.get("codec_policy") != "phase"
                or plan.get("cpu_gate_workers") != config["cores"] - 3 or plan.get("parallel") != 1
                or config["parallel"] != 1 or plan.get("graph") or plan.get("mtp_max")):
            raise Error("cpu_experts", "Flash 预填协助需要单卡、单路和主存专家缓存。请重新预览。")
    elif cpu:
        depth = plan.get("mtp_max", 0)
        single = plan.get("parallel") == 1 and plan.get("model_id") == QWEN and plan.get("codec_policy") == "mapped"
        expected = str(assist.get("mtp", "0"))
        auto = expected == "auto"
        if (str(depth) != ("2" if auto else expected) or bool(plan.get("adaptive_mtp")) != auto or plan.get("lookup_max")
                or plan.get("batch_verify") or (depth and (not single or depth not in (1, 2)))):
            raise Error("cpu_experts", "CPU 协助时，单路 MTP 可选自动、1 或 2 步。请核对计划并关闭原文查找。")
        # MTP verification stays on the GPU, releasing the decode coordinator for prefill.
        workers = config["cores"] - (1 if depth else 2)
        if (plan.get("cpu_gate_workers") != workers or plan.get("parallel") != config["parallel"]
                or not plan.get("graph") or not plan.get("mapped_expert_bytes")):
            raise Error("cpu_experts", "未按指定核数和路数启用 CPU 协助和 GPU 直取。请重新预览。")
    if cpu and not expert_pair(config) and config["parallel"] == 2 and (plan.get("batch_decode")
            or plan.get("kv_pool_tokens") != config["kv_pool_tokens"]):
        raise Error("cpu_experts", "双路直取需要按预算共享 KV，逐路执行解码。请重新预览。")
    return cpu


def _check_flash(config, plan):
    opts = config["inference"]
    ahead = opts.get("ahead", False)
    cap = opts["checkpoint_mib"] << 20
    calibrated = plan.get("bunny", {}).get("format") == "bunny-service-v2"
    if calibrated and plan["bunny"].get("flash_ahead", False) is not ahead:
        raise Error("flash_ahead", "Bunny 未按当前部署绑定提前验证，请重新校准。")
    chain = plan.get("bunny_recipe", {}).get("mtp", "1") if calibrated else opts.get("rt_chain")
    depth = 2 if chain in (True, "auto", "cost", "2") else 1
    if depth == 2:
        stages = plan.get("stages", [])
        if (plan.get("adaptive_mtp", False) != (chain in ("auto", "cost"))
                or plan.get("mtp_cost", False) != (chain == "cost")
                or plan.get("flash_rt_max_proposals", 1) != 2 or len(stages) != 2
                or not plan.get("resident_expert_layers") or plan["resident_expert_layers"] != stages[-1].get("end")
                or any(s.get("gpu") != g["gpu"] or not 0 < s.get("bytes", 0) <= (g["vram_mib"] << 20)
                       for s, g in zip(stages, config["gpus"]))):
            raise Error("flash_chain", "当前计划不支持所选双卡常驻三行验证。请核对显存或切回 RT 单步。")
    if opts.get("duet") and type(plan.get("flash_duet")) is not bool:
        raise Error("flash_duet", "引擎未报告双流交错状态，请升级引擎或关闭此选项。")
    if opts.get("turn_cache") and not plan.get("flash_turn_cache"):
        raise Error("flash_turn", "当前引擎未启用追问加速，请核对版本或关闭此选项。")
    if ((opts["graph"] and not plan["graph"])
            or (cap and not 0 < plan["flash_checkpoint_bytes"] <= cap)
            or (opts["draft_dir"] and (plan["mtp_max"] != depth or not plan["flash_draft_bytes"]))):
        raise Error("flash_mismatch", "实际计划未采用指定的 Graph、断点预算或 RT 草稿，请重新预览。")


def _check_placement(config, plan, cpu):
    """Bunny can use a subset of the grant. It cannot spend another card's budget."""
    math = matmul(config)
    adaptive = config.get("kv_format") == "adaptive"
    full = adaptive or cpu or (math in BOOST_MODES and not config["inference"].get("prefill_helper"))
    available = {g["gpu"]: g["vram_mib"] << 20 for g in config["gpus"]}
    cap = sum(available.values())
    stages = plan.get("stages", [])
    total = plan.get("vram_bytes", 0)
    code = "kv_mismatch" if adaptive else "matmul_mismatch" if full else "layout_mismatch"
    for stage in (*stages, *helpers(plan)):
        # Legacy reports sometimes omitted per-device allocations.
        if not full and "bytes" not in stage:
            continue
        gpu = stage.get("gpu")
        if not 0 < stage.get("bytes", 0) <= available.pop(gpu, 0):
            raise Error(code, f"GPU {gpu} 未获分配、重复使用或超出显存预算，请重新预览。")
    if total > cap or (full and (available or plan.get("prefill_helper") or not total
                                 or (math in BOOST_MODES and not plan.get("sgemm"))
                                 or (adaptive and not plan["kv_bytes"] <= total == sum(s["bytes"] for s in stages)))):
        raise Error(code, "计算方式、显卡或显存分配与所选设置不符。请重新预览。")


def check_inference(config, plan, devices=()):
    """Inspect both the engine's preview and its actual startup plan."""
    check_kv_plan(config, plan)
    if plan.get("model_id") == QWEN:
        limits = dict(context_per_lane=config["context"], parallel=config["parallel"],
                      kv_pool_tokens=config["kv_pool_tokens"])
        if any(k in plan and plan[k] != v for k, v in limits.items()):
            raise Error("layout_mismatch", "Qwen4 的上下文、并发或共享 KV 池与所选预算不同，请重新预览。")
    math = matmul(config)
    if plan.get("matmul", "strict") != math:
        raise Error("matmul_mismatch", "引擎报告的计算档与所选设置不同。请重新预览或改用日用。")
    opts = config["inference"]
    ahead = opts.get("ahead", False)
    if plan.get("flash_ahead", False) is not ahead or (ahead and (
            plan.get("parallel") != 1 or plan.get("codec_policy") != "phase"
            or plan.get("flash_duet") or plan.get("mtp_cost"))):
        raise Error("flash_ahead", "提前验证与引擎计划不符，请核对双卡单流设置或关闭此选项。")
    if opts.get("replica_lanes"):
        return check_replicas(config, plan)
    if plan.get("replicas"):
        raise Error("replicas", "当前配置未选择多副本。请重新预览。")
    cpu = _check_cpu(config, plan)
    if math == FLASH_IQ and plan.get("boost_matmul") != FLASH_IQ:
        raise Error("matmul_mismatch", "本次计划未确认 Flash Boost，请切回日用重新预览。")
    _check_placement(config, plan, cpu)
    if not opts:
        return
    if plan.get("model_id") != opts["model_id"]:
        raise Error("inference_model", "推理选项与当前模型不匹配，请重置推理参数后再预览。")
    if opts.get("stage_cuts"):
        check_stage_cuts(config, plan)
    if opts.get("wide_cache") and plan.get("prefill_window") != 4096:
        raise Error("wide_cache_mismatch", "引擎未采用 4096 行预填窗口，请核对预算或关闭单卡宽窗。")
    if opts.get("batch_verify") and not plan.get("batch_verify"):
        raise Error("batch_verify", "引擎未启用联合验证，请核对版本或关闭此选项。")
    if opts["model_id"] == FLASH:
        return _check_flash(config, plan)
    if opts.get("prefill_helper"):
        chain = helpers(plan)
        order = [stage["gpu"] for stage in (*plan["stages"], *chain)]
        requested = [opts["split"]] if opts["split"] else opts.get("cuts")
        if (len(plan["stages"]) != 1 or order != [g["gpu"] for g in config["gpus"]]
                or (requested and [s.get("layers", s.get("end")) for s in chain] != requested)
                or (opts["window"] and plan["prefill_window"] != opts["window"])):
            raise Error("helper_mismatch", "引擎未按所选顺序、分层和窗口分配辅助卡。请检查版本并重新预览。")
        if math == PERFORMANCE:
            check_staged_helpers(config, plan, devices, chain)
    mtp, lookup = opts["mtp"], opts["lookup"]
    if mtp == "engine" and lookup is None:
        return
    actual = "auto" if plan["adaptive_mtp"] else str(plan["mtp_max"])
    auto_depths = (2, 3) if plan.get("model_id") == QWEN and plan.get("lookup_max", 0) >= 3 else (2,)
    if ((mtp != "engine" and mtp != actual) or (mtp == "auto" and plan.get("mtp_max") not in auto_depths)
            or (lookup is not None and lookup != plan["lookup_max"])):
        raise Error("draft_mismatch", "引擎计划与手动指定的草稿参数不符，请核对权重及预算。")
