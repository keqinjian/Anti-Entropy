"""Bounded, reversible Bunny service trials for the loopback Studio."""
from contextlib import contextmanager
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading

if __package__:
    from . import bunny, bunny_placement, helper_tune, studio_recommend
    from .gguf_files import gguf_files
    from .studio_runtime import (BONSAI27, FLASH, PERFORMANCE, QWEN, Error, LIMITS, bunny_layout,
                                 bunny_owner_options, compact_config, helpers, integer, qwen_initial_layout)
else:
    import bunny
    import bunny_placement
    import helper_tune
    import studio_recommend
    from gguf_files import gguf_files
    from studio_runtime import (BONSAI27, FLASH, PERFORMANCE, QWEN, Error, LIMITS, bunny_layout,
                                bunny_owner_options, compact_config, helpers, integer, qwen_initial_layout)


TRIAL_ID = re.compile(r"[0-9a-f]{64}")
QUICK_INPUT = 2048
GOALS = (*bunny.GOALS, "complete")
PROFILES = bunny.service.REGISTERED
MODEL = QWEN
SINGLE = bunny.service.PROFILES
DUAL = (*SINGLE, *bunny.service.PRIMARY_ONLY, *bunny.service.HELPERS)
KV_FIELDS = ("kv_format", "kv_layers", "kv_fp16_layers", "kv_i8_layers", "kv_bytes", "kv_f32_bytes",
             "kv_prefix_tokens", "kv_fp16_prefix_tokens")
RUN_FIELDS = (*KV_FIELDS, "matmul", "mtp_max", "adaptive_mtp", "mtp_cost", "lookup_max")


class PrefillAdvice:
    """One live plan and its last usable cold read, retained across stop."""
    def __init__(self, scope, config, plan):
        self.scope, self.config, self.plan = scope, config, plan
        self.sample = self.result = None
        self.lock = threading.Lock()

    def read(self, state):
        if (state["bunny"].get("scope") != self.scope or state["config"] != self.config
                or state["plan"] != self.plan or not state["capabilities"]["prefill_cuts"]):
            return None
        svc = state["service"]
        if svc["status"] == "stopped":
            return self.result
        if svc["config"] != self.config or svc["plan"] != self.plan:
            return None
        sample = helper_tune.latest(self.plan, state["recent"])
        with self.lock:
            if sample and sample != self.sample:
                self.result = dict(helper_tune.propose(self.plan, sample),
                                   automatic=not self.config["inference"].get("cuts"))
                self.sample = sample
            return self.result


def prefill_notes(config, plan):
    if not (chain := helpers(plan)):
        return []
    minimum = chain[0].get("while_decoding_minimum", chain[0]["minimum_tokens"])
    if config["context"] <= minimum:
        return [dict(code="helper_context", level="warning",
                     message=f"冷输入要达到 {minimum:,} token 才能借用辅助卡。当前上下文放不下输入和回答，请缩小窗口或关闭辅助预填。")]
    if len(chain) > 1:
        return [dict(code="helper_experiment", level="warning",
                     message="三、四卡接力仍在试验。建议用相同长文冷读对比双卡的首字和整轮耗时，短输入和缓存命中仍由主卡处理。")]
    return []


def codec_policies(plan, devices):
    """Advertise only layouts possible with this model and the real baseline."""
    modes = ["baseline"]
    if not plan or "codec_policy" not in plan:
        return modes
    model = plan.get("model_id")
    mixed = plan.get("matmul", "strict") != "strict"
    if mixed and (model != QWEN or plan.get("parallel") != 1 or
                  plan.get("matmul") not in (PERFORMANCE, "guarded")):
        return modes
    if model == BONSAI27:
        return [*modes, "representation"]
    if model == QWEN and (head := plan.get("prefill_helper")):
        primary = plan["stages"][0]["gpu"]
        if ("min_step" in head and plan.get("sgemm") and plan["prefill_window"] == 4096
                and any(d["gpu"] == primary and d.get("sm") == 89 for d in devices)):
            modes.append("phase")
        return modes
    slots = plan.get("expert_cache_slots", 0)
    if "flash_fused_fp32" in plan and plan.get("stages"):
        if (model == QWEN and plan["parallel"] == 2 and plan.get("kv_pool_tokens")
                and len(plan["stages"]) == 1 and slots and "cpu_gate_workers" in plan
                and "mapped_expert_bytes" in plan and not plan.get("mtp_max") and not plan.get("lookup_max")):
            modes.append("mapped")
        if model == QWEN and plan["parallel"] == 1:
            sms = {d["gpu"]: d.get("sm", 0) for d in devices}
            # Volta can keep the resident bank in Q6x4 even without a cache.
            stages = [sms.get(s["gpu"], 0) for s in plan["stages"]]
            if (slots or len(stages) > 1 or stages == [70]) and min(stages) >= 70:
                modes.append("phase")
                if slots and "elastic_slots" in plan:
                    modes.append("elastic")
                    if "mapped_expert_bytes" in plan:
                        modes.append("mapped")
                        if "adaptive_layers" in plan:
                            modes.append("adaptive")
        if model == FLASH and plan["graph"]:
            if plan["sgemm"]:
                modes.extend(("phase", "phase-fused"))
            elif slots == 512 and len(plan["stages"]) == 2:
                # Resident two-card phase cuts and RT packing do not need SGEMM.
                # Boost enables it on the target plan, independently of this quote.
                modes.append("phase")
        elif model == FLASH and 0 < slots < 512 and "mapped_expert_bytes" in plan:
            modes.append("phase")
    if mixed:
        return modes
    if model == QWEN:
        stages = plan["stages"]
        if (len(stages) != 1 or plan["parallel"] != 1 or not slots
                or not any(d["gpu"] == stages[0]["gpu"] and d.get("sm") == 89 for d in devices)):
            return modes
        residency = bool(plan["ssd_backing_bytes"])
        panels = plan["sgemm"]
    elif model == FLASH:
        residency = 0 < slots < 512 and not plan["graph"]
        panels = plan["sgemm"] and plan["prefill_window"] >= 128
    else:
        return modes
    if residency:
        modes.append("residency")
    if panels:
        modes.append("representation")
    # Promoted Qwen layers can use Q6x4 even when no panel fits.
    if residency and (panels or model == QWEN):
        modes.append("joint")
    return modes


def check_codec(plan, mode):
    if mode == "baseline":
        return
    model = plan.get("model_id")
    applied = plan.get("codec_policy") == mode
    if mode in ("elastic", "mapped", "adaptive"):
        field = "elastic_slots" if mode == "elastic" else "mapped_expert_bytes"
        full = mode != "adaptive" and bunny_placement.resident_via_embedding(plan)
        applied = (applied and model == QWEN and (plan.get(field, 0) > 0 or full)
                   and (mode != "adaptive" or plan.get("adaptive_layers", 0) > 0)
                   and "unchanged:" not in plan.get("codec_decision", ""))
        if not applied and mode in ("mapped", "adaptive"):
            if max(plan.get("mtp_max", 0), plan.get("lookup_max", 0)) > 2:
                raise Error("codec_inactive", "GPU 直取要求 MTP 和原文查找各不超过 2。请在推理参数中调整，或使用动态专家缓存。")
            if mode == "adaptive" and plan.get("mapped_expert_bytes", 0) > 0:
                raise Error("codec_inactive", "自适应驻留未生效。请为整层专家留出更多显存，或改用 GPU 直取专家。"
                            + plan.get("codec_decision", ""))
            raise Error("codec_inactive", "GPU 直取未生效。请检查锁页内存、主存与显存额度，或改用动态专家缓存。"
                        + plan.get("codec_decision", ""))
    elif mode in ("phase", "phase-fused"):
        applied = (applied and plan.get("flash_fused_fp32") == (mode == "phase-fused")
                   and bool(plan.get("codec_decision")) and "unchanged:" not in plan["codec_decision"])
        if model == QWEN and (head := plan.get("prefill_helper")):
            step = head.get("min_step", 0)
            if plan.get("matmul") == PERFORMANCE:
                applied = applied and step == plan["prefill_window"] == 4096
            else:
                applied = applied and 0 < step < plan["prefill_window"]
    elif model == QWEN:
        applied = bunny.service.codec_applied(plan, mode)
    elif model == FLASH and mode in ("representation", "joint"):
        applied = applied and plan["projection_cache_bytes"] > 0
    elif model == BONSAI27:
        applied = applied and mode == "representation"
    if not applied:
        raise Error("codec_inactive", "这个预算未改变所选布局。请换用基线或调整预算。"
                    + plan.get("codec_decision", ""))


class Observer:
    """One task owns at most one active child. Never cancel by PID or port."""

    def __init__(self, emit):
        self.emit = emit
        self.lock = threading.Lock()
        self.child = None
        self.cancelled = False

    def check(self):
        if self.cancelled:
            raise bunny.BudgetEnd("cancelled")

    def begin(self, case, profile, repeat=False):
        self.check()
        phase = ("选拔", "留出甲", "留出乙")[case]
        if repeat:
            phase += "复核"
        self.emit(f"{phase} · {profile}", case=case, profile=profile)

    def measured(self, stats):
        self.emit("已完成一轮测量", stats=stats)
        self.check()

    def attach(self, child):
        with self.lock:
            self.check()
            self.child = child

    def spawn(self, command, **kwargs):
        # Starting and registering a short-lived probe must be atomic with cancellation.
        with self.lock:
            self.check()
            self.child = subprocess.Popen(command, **kwargs)
            return self.child

    def cancel(self):
        with self.lock:
            self.cancelled = True
            if self.child and self.child.poll() is None:
                self.child.terminate()


def _run_summary(run, plans):
    row = {k: run[k] for k in ("case", "profile", "seconds", "startup_s", "stats", "activity",
                               "history", "failures", "reused", "repeat") if k in run}
    plan = run.get("plan") or plans.get(run["profile"], {})
    # A fixed and an adaptive draft can have identical depth limits.
    row.update({k: plan[k] for k in RUN_FIELDS if k in plan})
    if not run.get("turns"):
        return row
    # Keep only counters. The original ledger also has fingerprints and local bindings.
    stages = plan.get("stages", ())
    if type(plan.get("prefill_window")) is int and plan["prefill_window"] > 0:
        row["window"] = plan["prefill_window"]
    if plan.get("model_id") == FLASH and len(stages) == 2:
        if type(plan.get("flash_prefill_split")) is int and plan["flash_prefill_split"]:
            row["prefill_split"] = plan["flash_prefill_split"]
        if type(stages[0].get("end")) is int:
            row["decode_split"] = stages[0]["end"]
    if type(run.get("warmup_ms")) in (float, int) and math.isfinite(run["warmup_ms"]):
        row["warmup_ms"] = run["warmup_ms"]
    row["turns"] = []
    for turn in run["turns"]:
        counts = {k: turn[k] for k in ("input_tokens", "cached_tokens", "output_tokens", "first_ms",
                                       "prompt_ms", "decode_ms", "total_ms", "handoff_ms", "queue_ms")
                  if type(turn.get(k)) in (int, float) and math.isfinite(turn[k])}
        if "input_tokens" in counts and "cached_tokens" in counts:
            counts.update(bunny.service._prefill_trace(turn))
            if not counts.get("prefill_step"):
                counts.pop("prefill_step", None)
        row["turns"].append(counts)
    return row


def kv_contract(report):
    return dict(requested_kv_format=report.get("scope", {}).get("requested_kv_format", "f32"),
                fp32_control_unavailable=bool(report["baseline"].get("fp32_control_unavailable")))


def summary(trial, report):
    # Show the same verdict that activation will enforce on archived trials.
    if report.get("decision", {}).get("status") == "eligible":
        verified = bunny.review(report)
        if verified != report["decision"]:
            report = dict(report, decision=verified if verified["status"] != "eligible" else dict(status="invalid_runs"))
    result = {k: report[k] for k in ("goal", "started_unix", "seconds", "elapsed", "max_runs",
                                      "decision", "screening_order", "rejected", "selection", "attempt",
                                      "aborted", "history") if k in report}
    base = report["baseline"]
    if report.get("scope", {}).get("format") == "bunny-service-v2":
        result.update(bunny.search.features(report))
        if not report.get("aborted"):
            cost = bunny.report_cost(report)
            result.update(holdouts=cost.get("holdouts"), loads=cost.get("launches"), load_ms=cost.get("load_ms"))
            if investigation := bunny.draft.investigate(report):
                result["draft_analysis"] = investigation
    return dict(trial=trial, baseline=dict(profile=base["profile"], revision=base["revision"]),
                runs=[_run_summary(run, report.get("plans", {})) for run in report["runs"]],
                **kv_contract(report), **result)


def stamp(path, *, sample=False):
    stat = path.stat()
    key = [os.path.normcase(str(path)), stat.st_size, stat.st_mtime_ns]
    if sample:
        # Replacing a file or copying over it can preserve both size and mtime.
        key.extend((stat.st_dev, stat.st_ino, bunny.identity(path)["sampled_sha256"]))
    return key


class Capture:
    """One process, possibly many model reloads. No disk I/O on the request path."""
    def __init__(self, workspace, profile):
        self.workspace, self.profile = workspace, profile
        self.previous = {}
        self.lock = threading.Lock()

    def live(self, policy, buckets):
        # Reuse the dashboard's account snapshot. Do not query the engine twice
        # or combine process totals with already persisted unloads.
        if not buckets or policy.get("scope") != self.workspace.scope or policy["profile"] != self.profile:
            return policy
        stats = bunny.usage.summary(buckets)
        if stats.get("mean_load_ms"):
            stats["quote"] = bunny.economy.quote(2*stats["mean_request_ms"], stats["mean_load_ms"])
        return dict(policy, live=dict(requests=bunny.usage.count(buckets), **stats))

    def flush(self, service):
        with self.lock:
            current = service.call("/v1/requests").get("observations", {})
            fresh = bunny.usage.delta(current, self.previous)
            if fresh:
                self.workspace.observe(self.profile, fresh)
                self.previous = current
                return self.workspace.demand(self.profile)


class Workspace:
    def __init__(self, root, ae, config, devices, cases=()):
        self.ae, self.config, self.cases = ae, config, cases
        self.initial = bunny.START
        self.layout = qwen_initial_layout(config)
        if self.layout:
            self.initial = bunny.initial_recipe(None, bunny.recipe.name(self.layout))
        elif config.get("inference", {}).get("wide_cache") and bunny_owner_options(config) is not None:
            self.initial = bunny.initial_recipe(bunny.WIDE_CACHE)
        if config.get("inference", {}).get("ahead") and bunny_owner_options(config) is not None:
            self.initial = bunny.initial_recipe(bunny.FLASH_AHEAD)
        by_id = {d["gpu"]: d for d in devices}
        self.cards = {g["gpu"]: bunny.service.card_identity(by_id[g["gpu"]]) for g in config["gpus"]}
        self.pci = [card["pci"] for card in self.cards.values()]
        weights = Path(config["weights"])
        files = gguf_files(weights)
        if draft := config.get("inference", {}).get("draft_dir"):
            files.extend(bunny.draft_files(Path(draft)))
        # Keep old approvals intact. Changing the listening port does not change a plan.
        budget = compact_config(config)
        budget.pop("port")
        self.scope = bunny.digest(dict(config=budget, devices=list(self.cards.values()),
                                       executable=stamp(ae, sample=True), weights=[stamp(p, sample=True) for p in files]))
        self.folder = root / self.scope
        self.pointer = self.folder / "active.json"
        self.usage_path = self.folder / "observations.json"

    def matches_devices(self, devices):
        current = {d["gpu"]: d for d in devices}
        return all(bunny.service.same_card(card, current.get(gpu, {})) for gpu, card in self.cards.items())

    def _observations(self, profile):
        doc = json.loads(self.usage_path.read_bytes()) if self.usage_path.is_file() else dict(enabled=True)
        # After rollback the controller keeps its v2 baseline name, but Studio
        # launches the original deployment without --bunny-state.
        key = profile
        if profile.startswith("v2"):
            active = self.active()
            if active["profile"] == profile and not active.get("trial"):
                key = self.initial["profile"]
        # Preserve the previous single-profile file on its first update.
        if "profile" in doc:
            old = key if doc["profile"] == profile else doc["profile"]
            entry = dict(requests=doc["requests"], buckets=doc["buckets"])
            doc = dict(enabled=doc["enabled"], profiles={old: entry})
        profiles = doc.setdefault("profiles", {})
        return doc, profiles.setdefault(key, dict(requests=0, buckets={}))

    def history(self, profile):
        doc, entry = self._observations(profile)
        return dict(enabled=doc["enabled"], **entry)

    def learning(self, enabled):
        with bunny.exclusive(self.folder):
            if enabled and self.usage_path.is_file() and json.loads(self.usage_path.read_bytes())["enabled"]:
                return
            bunny.write(self.usage_path, dict(enabled=enabled))

    def observe(self, profile, fresh):
        with bunny.exclusive(self.folder):
            doc, entry = self._observations(profile)
            if not doc["enabled"]:
                return
            entry["buckets"] = bunny.usage.combine(entry["buckets"], fresh)
            entry["requests"] += bunny.usage.count(fresh)
            bunny.write(self.usage_path, doc)

    def demand(self, profile):
        doc = self.history(profile)
        return dict(enabled=doc["enabled"], requests=doc["requests"], **bunny.usage.summary(doc["buckets"]))

    def active(self):
        if self.pointer.is_file():
            return json.loads(self.pointer.read_bytes())
        return self.initial

    def read(self):
        active = self.active()
        trials = []
        files = (p for p in self.folder.glob("*.json") if TRIAL_ID.fullmatch(p.stem))
        for path in sorted(files, key=lambda p: p.stat().st_mtime_ns, reverse=True)[:8]:
            report = json.loads(path.read_bytes())
            if bunny.digest(report) == path.stem:
                trials.append(summary(path.stem, report))
        previous = (dict(profile=active["previous"], trial=active.get("previous_trial"))
                    if active.get("previous") else None)
        return dict(revision=active["revision"], profile=active["profile"], previous=previous,
                    can_rollback=bool(previous), trial=active.get("trial"),
                    scope=self.scope, trials=trials, demand=self.demand(active["profile"]))

    @contextmanager
    def trial_cases(self, quick):
        if self.cases or not quick:
            yield self.cases
            return
        # Shorten the bundled documents, not the deployment's token grant.
        # Activation and rollback require the exact same service limits.
        with tempfile.TemporaryDirectory(dir=self.folder) as folder:
            cases = []
            for i, text in enumerate(bunny.service.examples(QUICK_INPUT)):
                path = Path(folder) / f"{i}.json"
                path.write_text(text, encoding="utf-8")
                cases.append(path)
            yield cases

    def quick_options(self, data):
        c = self.config
        if c["cores"] < 2:
            raise Error("invalid_budget", "快速实测至少需要两个物理核。请调整核心上限并重新预览。")
        # Without an approval, Bunny starts from balanced FP32. Never label a
        # different layout as the user's current deployment.
        if not self.active().get("trial") and (c["goal"] != "balanced" or c.get("kv_format", "f32") != "f32"):
            raise Error("quick_baseline", "首次快速实测以均衡目标和 FP32 KV 为基线。保留当前设置可用完整校准。")
        options = studio_recommend.quick_cost()
        seconds, count = options["seconds"], options["max_runs"]
        options["seconds"] = integer(data.get("seconds", seconds), "实测秒数", 10, seconds)
        # Four runs are reserved for validation. A smaller grant permits
        # screening only, never extra challengers or an eligible result.
        if integer(data.get("max_runs", count), "实测次数", 2, count) < count:
            options["max_runs"] = 2
        return options

    def arguments(self, action, data, *, v2=False, cases=()):
        c = self.config
        gpus = c["gpus"]
        kv = c.get("kv_format", "f32")
        if kv != "f32" and not v2:
            raise Error("bunny_kv", "自适应 KV 需使用 Bunny v2 自动选择。旧版命名方案仅支持 FP32。")
        if not bunny_layout(c):
            raise Error("manual_codec", "Flash Boost 与提前验证需分阶段驻留，其余方案请切回基线后重新预览。")
        owner = bunny_owner_options(c)
        if owner is None or (c.get("inference") and not v2):
            raise Error("manual_inference", "Bunny 使用自己的草稿方案。请将推理参数交给引擎并重新预览。")
        if len(gpus) > 2:
            raise Error("unsupported_devices", "Bunny 热服务校准仅支持一张或两张显卡。")
        argv = [action, "--service", "--state", str(self.folder), "--ae", str(self.ae),
                "--weights", c["weights"]]
        if v2:
            argv += ["--v2", *owner]
            if kv != "f32":
                argv += ["--kv-format", kv]
            if self.layout:
                argv += ["--initial-layout", self.initial["profile"]]
            elif c["inference"].get("wide_cache"):
                argv += ["--wide-cache"]
            if c["inference"].get("matmul"):
                argv += ["--matmul", "boost"]
        for i, grant in enumerate(gpus):
            prefix = "--helper-" if i else "--"
            argv += [prefix + "gpu", str(grant["gpu"]), prefix + "vram-mib", str(grant["vram_mib"])]
        for field in LIMITS:
            argv += ["--" + field.replace("_", "-"), str(c[field])]
        if action in ("plan", "trial"):
            quick = data.get("quick", False)
            if quick:
                if not v2:
                    raise Error("quick_v2", "快速实测需要 Bunny v2 和自动选样。请先预览可用的部署配置。")
                data = self.quick_options(data)
            goal = data.get("goal", "complete")
            seconds = integer(data.get("seconds", 300), "seconds", 10, 1800)
            count = integer(data.get("max_runs", 6), "max_runs", 2, 16)
            if goal not in GOALS:
                raise Error("invalid_goal", "两轮对话仅支持 balanced、decode、ttft、prefill、complete。")
            inputs = QUICK_INPUT if quick and cases else 4096
            if c["max_tokens"] < 2 or (not self.cases and c["context"] < inputs + 2*c["max_tokens"]):
                raise Error("trial_context", f"校准须给两轮回答各留至少 2 个 token，内置材料另需 {inputs} 个位置。")
            argv += ["--seconds", str(seconds), "--max-runs", str(count), "--goal", goal]
            if v2:
                search = data.get("search", "active")
                if search not in ("active", "fixed"):
                    raise Error("invalid_search", "请选择主动选样或固定顺序。")
                argv += ["--search", search]
                if search == "active":
                    for key in ("horizon", "load_span"):
                        if data.get(key) is not None:
                            argv += ["--" + key.replace("_", "-"), str(integer(data[key], key, 1, 1000000))]
                if data.get("recheck", search == "active" and count >= 8):
                    argv += ["--recheck"]
                if search == "fixed":
                    argv += ["--reload-each"]
                elif (not quick or action == "trial") and bunny.search.probe_path(self.ae).is_file():
                    argv += ["--probe"]
            name = data.get("candidate")
            if name not in (None, "", "auto"):
                if v2:
                    raise Error("invalid_candidate", "组合校准请使用自动选择。")
                allowed = DUAL if len(gpus) == 2 else SINGLE
                if len(gpus) == 1 and c["parallel"] == 1:
                    allowed += bunny.service.CODECS
                if name not in allowed:
                    raise Error("invalid_candidate", "所选方案不适用于这组显卡。")
                argv += ["--candidate", name]
            for path in cases or self.cases:
                argv += ["--case", str(path)]
        else:
            if data.get("scope", self.scope) != self.scope:
                raise Error("stale_scope", "引擎、权重、显卡顺序或资源预算已变化，请重新预览。")
            revision = integer(data.get("expect"), "expect", 0)
            argv += ["--seconds", "30", "--expect", str(revision)]
            if action == "activate":
                trial = data.get("trial")
                if not isinstance(trial, str) or not TRIAL_ID.fullmatch(trial):
                    raise Error("invalid_trial", "请指定本机已完成的试验。")
                argv += ["--trial", trial]
        args = bunny.arguments(argv)
        args.expected_pci = self.pci
        args.expected_cards = list(self.cards.values())
        mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        if mask is not None:
            visible = [v.strip() for v in mask.split(",")]
            if any(gpu >= len(visible) or not visible[gpu] for gpu in self.cards):
                raise Error("device_changed", "CUDA 可见设备列表已变化，请重新探测并确认显卡顺序。")
            args.visible_devices = [visible[gpu] for gpu in self.cards]
        return args

    def execute(self, action, data, observer, recent=(), *, v2=False, calibration=None,
                knowledge=None, operators=None):
        command = "plan" if action == "trial_plan" else action
        quick = data.get("quick", False)
        if type(quick) is not bool or (quick and command not in ("plan", "trial")):
            raise Error("invalid_quick", "快速实测仅适用于预览校准和开始校准。")
        with bunny.exclusive(self.folder), self.trial_cases(quick) as cases:
            args = self.arguments(command, data, v2=v2, cases=cases)
            args.operator_table = operators
            args.local_view = True
            args.observer = observer
            args.recent_trials = [row["trial"] for row in recent if not row.get("aborted")]
            if v2 and command in ("plan", "trial"):
                args.observations = self.history(self.active()["profile"])["buckets"]
                if args.search == "active":
                    args.quick = quick
                    args.calibration = calibration
                    if knowledge:
                        args.prior, args.knowledge = True, knowledge
            try:
                result = bunny.execute(args)
            except ValueError as exc:
                if quick and str(exc).startswith("no other feasible profile"):
                    raise Error("no_challenger", "当前预算下没有不同且可行的候选方案，保留原部署。") from exc
                raise
        if command == "plan":
            # The trial process remaps the selected GPUs to consecutive IDs.
            # Display the same ordinals as the native deployment plan.
            plans = deepcopy(result["plans"])
            for plan in plans.values():
                plan.pop("bunny", None)
                for stage in (*plan["stages"], *helpers(plan)):
                    stage["gpu"] = self.config["gpus"][stage["gpu"]]["gpu"]
            base = result["baseline"]
            return dict(config=self.config, quick=quick, candidate=data.get("candidate") or "auto", plans=plans,
                        goal=args.goal, seconds=args.seconds, search=result.get("search"), probe=args.probe,
                        calibration_source=result.get("calibration_source"),
                        recheck=args.recheck, workload=result.get("workload"), economy=result.get("economy"),
                        horizon=args.horizon, load_span=args.load_span,
                        max_runs=args.max_runs, baseline=dict(profile=base["profile"], revision=base["revision"]),
                        screening_order=result["screening_order"], rejected=result["rejected"],
                        selection=result["selection"], history=result.get("history"), **kv_contract(result))
        if command == "trial":
            trial = result["trial"]
            report = json.loads((self.folder / (trial + ".json")).read_bytes())
            return dict(config=self.config, quick=quick, **summary(trial, report))
        return {k: result.get(k) for k in ("profile", "revision", "previous", "trial")}
