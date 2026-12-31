"""Run the two public Qwen4 exercises on a temporary, private service."""
if __package__:
    from . import benchmark_suite as suite, studio_runtime as native
else:
    import benchmark_suite as suite
    import studio_runtime as native


def eligible(config, plan):
    """Only the default strict layout or an explicit set of ordinary stage cuts."""
    if not plan or plan.get("model_id") != native.QWEN or plan.get("variant", "q6_k_xl") != "q6_k_xl":
        return False
    opts = config["inference"]
    fixed = (opts.get("stage_cuts") and opts.get("model_id") == native.QWEN
             and opts.keys() <= {"model_id", "mtp", "lookup", "stage_cuts"}
             and opts.get("mtp", "engine") == "engine" and opts.get("lookup") is None)
    return bool((not opts or fixed) and config["goal"] == "balanced"
                and config["context"] == plan.get("context_per_lane", 8192) == 8192
                and config["max_tokens"] >= suite.MAX_TOKENS
                and config["parallel"] == plan.get("parallel", 1) == 1
                and not config.get("kv_pool_tokens") and not plan.get("kv_pool_tokens")
                and config.get("kv_format", "f32") == plan.get("kv_format", "f32") == "f32"
                and config["codec_policy"] == plan.get("codec_policy", "baseline") == "baseline"
                and plan.get("matmul", "strict") == "strict" and not plan.get("bunny_profile")
                and not plan.get("prefill_helper") and not plan.get("replicas"))


def _case(service, reply, expected, seen):
    request = reply.get("request_id")
    rows = [r for r in service.snapshot()["recent"] if r["id"] == request]
    if not request or request in seen or len(rows) != 1:
        raise native.Error("benchmark_stats", "无法按请求编号匹配本题的唯一计时记录。")
    seen.add(request)
    row = rows[0]
    counts = ("input_tokens", "output_tokens", "cached_tokens")
    times = ("prompt_ms", "decode_ms", "total_ms", "model_first_ms")
    if (row.get("reason") not in ("stop", "length") or row["reason"] != reply["finish_reason"]
            or row.get("max_tokens") != suite.MAX_TOKENS or row.get("reasoning_effort") != "off"
            or any(row.get(k) is None for k in counts + times) or row["output_tokens"] < 2):
        raise native.Error("benchmark_stats", "本题未按标准参数完成，或缺少首词和生成计时。")
    result = {k: row[k] for k in counts}
    result.update({k: round(row[k], 3) for k in times})
    result["ttft_ms"] = result.pop("model_first_ms")
    result["passed"] = suite.passed(reply["text"], expected)
    return result


def _measure(app, config, changed):
    observer = app.observer
    app.emit("正在加载临时基准服务")
    service = native.Service(config, native.serve_args(app.ae, config, model_id=native.QWEN))
    try:
        observer.attach(service.child)
        actual = service.start()
        observer.check()
        native.check_inference(config, actual, app.devices)
        if changed(app.plan, actual) or not eligible(config, actual):
            raise native.Error("layout_mismatch", "临时服务的实际布局与预览不符，请重新预览。")

        def ask(prompt, limit):
            observer.check()
            # Keep both the streaming text and the conversation out of the Studio task.
            return service.chat(prompt, limit, lambda _: None, temperature=0, reasoning_effort="off")

        app.emit("正在预热模型")
        warmup = ask(suite.WARMUP, 8)
        if warmup["finish_reason"] not in ("stop", "length"):
            raise native.Error("benchmark_stats", "预热请求未完成，已停止本次基准。")
        seen = {warmup.get("request_id")}
        cases = []
        for index, (prompt, expected) in enumerate(suite.tasks(), 1):
            app.emit(f"正在执行标准题 {index}/2")
            reply = ask(prompt, suite.MAX_TOKENS)
            observer.check()
            cases.append(_case(service, reply, expected, seen))
    finally:
        service.close()

    # A two-card plan can run in reverse order. All report arrays follow the grants.
    layers = {s["gpu"]: s["end"] - s["begin"] for s in actual["stages"]}
    return dict(suite=suite.SUITE, model=suite.QWEN, weights=suite.WEIGHTS,
                precision=actual["matmul"], kv=actual["kv_format"], context=config["context"],
                ram_mib=config["ram_mib"], pinned_mib=config["pinned_mib"],
                grants_mib=[g["vram_mib"] for g in config["gpus"]],
                layers=[layers[g["gpu"]] for g in config["gpus"]],
                window=actual["prefill_window"], mtp=actual["mtp_max"], lookup=actual["lookup_max"],
                resident=actual["resident_expert_layers"], cases=cases)


def run(app, config, changed):
    """Return only benchmark fields. No user chat, saved service or deployment is edited."""
    if config != app.config or not eligible(config, app.plan):
        raise native.Error("preview_required", "请先预览 Qwen4 均衡单路方案，使用严格计算、FP32 历史和 8,192 上下文。")
    observer = app.observer
    try:
        observer.check()
        app.emit("正在核验标准权重的 SHA-256")
        recheck = suite.verify_weights(config["weights"], observer.check)
        observer.check()
        report = _measure(app, dict(config, port=0), changed)
        observer.check()
        recheck()
        return report
    finally:
        if observer.cancelled:
            raise native.Error("cancelled", "已取消本次基准，原部署保持不变。") from None
