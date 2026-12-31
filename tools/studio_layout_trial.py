"""Measure Qwen4 placements on private, sequential services. Never write a policy."""
import json
import time

if __package__:
    from . import studio_runtime as native, studio_partition as partition, studio_bunny as tuning
else:
    import studio_runtime as native
    import studio_partition as partition
    import studio_bunny as tuning


def layouts(app, config, rows, changed):
    """Only benchmark configurations the ordinary Studio preview can reproduce."""
    probe = native.probe_selected(app.ae, config, app.devices, app.engine_help)

    def preview(cfg):
        app.observer.check()
        return app.preview_offer(dict(config=cfg), probe)

    base = preview(dict(config, inference={}))
    fixed = config["inference"].get("stage_cuts")
    if not fixed and changed(app.plan, base.plan):
        raise native.Error("layout_mismatch", "预算或计划已变化，请重新预览。")
    choices = [("均衡分层", base)]
    # A tie in the balanced forecast can still separate long reads and short
    # answers. Test a pipeline candidate only in an explicitly requested trial.
    estimate = partition.suggest(base.config, base.plan, probe[0], rows) if not fixed else None
    title = "当前切点" if fixed else "标定分层"
    if not fixed and not estimate:
        estimate = partition.suggest(dict(base.config, goal="prefill"), base.plan, probe[0], rows, min_gain=.01)
        title = "预填分层"
    if fixed or estimate:
        try:
            candidate = preview(partition.fixed(base.config, fixed or estimate["cuts"]))
        except native.Error as exc:
            if fixed or native.explain(exc).code != "budget_shortfall":
                raise
        else:
            if fixed and changed(app.plan, candidate.plan):
                raise native.Error("layout_mismatch", "切点或计划已变化，请重新预览。")
            if (candidate.plan["stages"] != base.plan["stages"]
                    and (fixed or partition.preserves(base.plan, candidate.plan))):
                choices.append((title, candidate))
    advice = app.observatory.advice(base.config, probe[0], rows)
    cuts = advice and advice["cuts"]
    if cuts and all(cuts != [s["end"] for s in item.plan["stages"][:-1]] for _, item in choices):
        try:
            other = preview(partition.fixed(base.config, cuts))
        except native.Error as exc:
            if native.explain(exc).code != "budget_shortfall":
                raise
        else:
            if partition.preserves(base.plan, other.plan):
                choices.append(("社区候选", other))
    # Keep the same primary, CPU budget and precision. Never trade extra RAM
    # or host streaming for a nominally feasible single-device alternative.
    first = config["gpus"][0]
    if first["vram_mib"] << 20 >= partition.LAYERS * partition.EXPERT_LAYER:
        try:
            single = preview(dict(base.config, gpus=[first]))
        except native.Error as exc:
            if native.explain(exc).code != "budget_shortfall":
                raise
        else:
            if (not single.bunny.get("trial") and single.plan.get("resident_expert_layers") == partition.LAYERS
                    and not any(s.get("cold_bytes") for s in single.plan["stages"])):
                choices.append(("仅用主卡", single))
    if len(choices) == 1:
        raise native.Error("no_challenger", "未找到符合当前预算和精度约束的另一组布局，保留当前方案。")
    return choices


def measure(app, title, preview, tasks, changed):
    config = dict(preview.config, port=0)
    app.emit(f"{title} · 加载权重")
    app.observer.check()
    start = time.monotonic()
    service = native.Service(config, native.serve_args(app.ae, config, model_id=native.QWEN))
    try:
        app.observer.attach(service.child)
        actual = service.start()
        native.check_inference(config, actual, preview.devices)
        if changed(preview.plan, actual):
            raise native.Error("layout_mismatch", "启动时布局变化，请重新比较。")
        load_ms = (time.monotonic() - start) * 1000
        service.chat("只回答 3+4 的结果。", 8, lambda _: None)
        answers, timings = [], []
        for i, prompt in enumerate(tasks):
            app.observer.check()
            app.emit(f"{title} · 代码审查 {i + 1}/{len(tasks)}")
            reply = service.chat(prompt, 128, lambda _: None)
            row = next((r for r in service.snapshot()["recent"] if r["id"] == reply["request_id"]), None)
            if not row or not row["output_tokens"]:
                raise native.Error("layout_stats", "本次请求缺少输出或计时，无法对照。")
            answers.append((reply["text"], reply["finish_reason"], row["input_tokens"], row["output_tokens"]))
            timings.append({k: row[k] for k in ("input_tokens", "cached_tokens", "output_tokens", "total_ms",
                                                  "prompt_ms", "decode_ms")})
    finally:
        service.close()

    def total(key):
        return sum(r[key] for r in timings)

    decoded = total("output_tokens") - len(tasks)
    return dict(title=title, config=preview.config, layers=[s["end"]-s["begin"] for s in actual["stages"]],
                cases=timings, load_ms=load_ms, total_ms=total("total_ms"),
                prefill=1000*(total("input_tokens") - total("cached_tokens")) / total("prompt_ms"),
                decode=1000*decoded / total("decode_ms") if total("decode_ms") else None), answers


def compare(app, config, rows, changed):
    app.emit("正在核算分层与主卡独立运行的预算")
    choices = layouts(app, config, rows, changed)
    # Same installed source excerpts and greedy output cap on every layout.
    examples = tuning.bunny.service.examples(2560)
    tasks = [json.loads(next(examples))[0] for _ in range(2)]
    runs = []
    try:
        for title, preview in choices:
            run, answers = measure(app, title, preview, tasks, changed)
            if not runs:
                reference = answers
            runs.append(dict(run, matched=answers == reference))
    finally:
        if app.observer.cancelled:
            raise native.Error("cancelled", "已取消分层对照，原部署保持不变。")
    return dict(config=config, runs=runs)
