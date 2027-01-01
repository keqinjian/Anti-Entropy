"""Project Bunny 19C. Bounded local trials over registered AE profiles."""
import argparse
from contextlib import nullcontext, suppress
from functools import cached_property
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

if __package__:
    from .gguf_files import gguf_files
    from .local_lock import exclusive
    from . import bunny_policy as policy, bunny_search as search
    from . import bunny_validation as validation
    from . import bunny_usage as usage
    from . import bunny_economy as economy, bunny_draft as draft
    from . import bunny_recipe as recipe
    from . import bunny_service as service
    from .bunny_cost import report_cost
    from .compare_engines import identity, sha
    from .local_service import check_benchmark_host
else:
    from gguf_files import gguf_files
    from local_lock import exclusive
    import bunny_policy as policy
    import bunny_search as search
    import bunny_validation as validation
    import bunny_usage as usage
    import bunny_economy as economy
    import bunny_draft as draft
    import bunny_recipe as recipe
    import bunny_service as service
    from bunny_cost import report_cost
    from compare_engines import identity, sha
    from local_service import check_benchmark_host

# Cold trials use only the recipes below. Service recipes live in apps/bunny.hpp.
LARGE = ("--window", "512")
SGEMM = (*LARGE, "--sgemm")
PROFILES = {
    "default":  ("--window", "256"),
    "small":    ("--window", "64"),
    "medium":   ("--window", "128"),
    "large":    LARGE,
    "sgemm":    SGEMM,
    "mtp1":     (*LARGE, "--mtp", "1"),
    "mtp2":     (*LARGE, "--mtp", "2"),
    "sgemm-mtp1": (*SGEMM, "--mtp", "1"),
    "sgemm-mtp2": (*SGEMM, "--mtp", "2"),
    "eager":    ("--window", "256", "--eager"),
    "expanded": ("--window", "256", "--ple", "expanded"),
    "cpu2":     ("--window", "256", "--cpu-experts", "2"),
    "cpu4":     ("--window", "256", "--cpu-experts", "4"),
    "cpu8":     ("--window", "256", "--cpu-experts", "8"),
    "lookup":   ("--window", "256", "--lookup", "4"),
    "mtp":      ("--window", "256", "--mtp", "2"),
}
GOALS = ("balanced", "decode", "ttft", "prefill")
START = {"revision": 0, "profile": "default"}
V2_START = {"revision": 0, "profile": "v2"}
FLASH_AHEAD = dict(codec="phase", mtp="auto")
WIDE_CACHE = dict(cache="auto", window=4096)
clock = time.monotonic


def initial_recipe(fixed, layout=None):
    if layout:
        return dict(V2_START, profile=layout)
    return dict(V2_START, profile=recipe.name(fixed)) if fixed else V2_START


def initial_control(session, initial):
    """Keep the operator's layout when the optional projection cache is empty."""
    fmt = session.scope.get("requested_kv_format", "f32")
    profile = initial["profile"]
    optional_cache = profile.startswith("v2:cache=auto,codec=")
    if fmt == "f32" and not optional_cache:
        return initial
    try:
        session.plan(profile)
    except RuntimeError as error:
        if optional_cache and 'Bunny action not applied: cache resolved to "off"' in str(error):
            return dict(initial, profile=profile.replace("cache=auto,", "", 1))
        if fmt == "f32" or "no feasible strategy: Flash graph needs permanent slots" not in str(error):
            raise
        actions = dict(session.scope.get("fixed_recipe", {}), kv=fmt)
        return dict(initial, profile=recipe.name(actions), fp32_control_unavailable=True)
    return initial


def control_notice(state):
    return {"fp32_control_unavailable": True} if state.get("fp32_control_unavailable") else {}


def goals(a):
    if getattr(a, "workflow", False):
        return (*GOALS, "complete", "throughput")
    return (*GOALS, "complete") if getattr(a, "service", False) else GOALS


def encode(x):
    return json.dumps(x, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(x):
    return sha(encode(x).encode())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(encode(data) + "\n", encoding="utf8")
    # On Windows a reader can briefly deny rename access to a live snapshot.
    for delay in (.01, .04, .15):
        try:
            tmp.replace(path)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32):
                raise
            time.sleep(delay)
    tmp.replace(path)


def synthetic_cases(capacity):
    # Exercise more than one 512-row window when the context allows it.
    rows = max(2, min(88, (capacity - 64) // 20))
    yield ("请用 Python 编写解析器，按批次号合并重复记录并给出三项单元测试。\n" +
           "\n".join(f"batch={i%7} total={11*i} errors={i%5}" for i in range(rows)))
    yield ("分析以下设备的等待情况并按优先级给出具体的调度建议，解释排序依据。\n" +
           "\n".join(f"机器{i} 可用显存{12+i}GB，延迟{i%3+1}毫秒。" for i in range(rows//2)))
    yield ("Translate these status lines into a JSON array. Preserve each id and value.\n" +
           "\n".join(f"id:{i} state:{'idle' if i%3 else 'busy'} value:{i*i}" for i in range(rows)))


def file_ids(files):
    return [{**identity(p), "mtime": p.stat().st_mtime_ns} for p in files]


def weights_id(path):
    files = gguf_files(path)
    if not files or any(p.suffix.lower() != ".gguf" for p in files):
        raise ValueError("expected a GGUF file or a directory of GGUF shards")
    return file_ids(files)


def draft_files(directory):
    """Mirror the RT files bound by apps/bunny.hpp, excluding unrelated logs."""
    names = ("dense.bin", "dense.txt", "draft_vocab.bin", "experts.bin", "experts.txt")
    return [p for name in names if (p := directory / name).is_file()]


class BudgetEnd(Exception):
    pass


def benchmark_environment(visible, cores):
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDA_VISIBLE_DEVICES=",".join(map(str, visible)), OMP_NUM_THREADS=str(cores))
    # CLI-only experiments are not registered Bunny profiles.
    for name in ("AE_TURING_MMA", "AE_TURING_Q5_DP4A", "AE_QWEN_PROMPT_WINDOW", "AE_TEST_EXPECT_TURING", "AE_BUNNY_DEMAND"):
        env.pop(name, None)
    return env


class Session:
    def __init__(self, a):
        self.started = clock()
        self.a = a
        self.end = self.started + a.seconds - min(10, a.seconds * .1)
        helper = getattr(a, "helper_gpu", None)
        selected = [a.gpu] if helper is None else [a.gpu, helper]
        # Studio grants use ordinals within its inherited CUDA visibility mask.
        visible = getattr(a, "visible_devices", selected)
        self.env = benchmark_environment(visible, a.cores)
        if hasattr(a, "operator_table"):
            self.env.pop("AE_BUNNY_OPS", None)
            if a.operator_table:
                self.env["AE_BUNNY_OPS"] = a.operator_table
        self.limits = {k: getattr(a, k) for k in
                       ("gpu", "cores", "vram_mib", "ram_mib", "pinned_mib", "reserve_mib", "context", "max_tokens")}
        self.service = getattr(a, "service", False)
        v2 = getattr(a, "v2", False)
        self.options = ["--matmul", a.matmul if v2 else "strict"]
        if v2 and a.kv_format != "f32":
            self.options.extend(["--kv-format", a.kv_format])
        if v2 and a.flash_checkpoint_mib:
            self.options.extend(["--flash-checkpoint-mib", str(a.flash_checkpoint_mib)])
        if v2 and a.flash_draft:
            self.options.extend(["--flash-draft", str(a.flash_draft.resolve(strict=True))])
        if v2 and getattr(a, "flash_ahead", False):
            self.options.append("--flash-ahead")
        if self.service:
            self.limits.update(parallel=a.parallel, kv_pool_tokens=a.kv_pool_tokens)
            for k in ("AE_API_KEY", "AE_CLIENT_KEYS", "AE_CONTROL_KEY"):
                self.env.pop(k, None)
        else:
            self.options = ["--temperature", "0", "--seed", "1", "--ple-source", "auto"]
        for k, v in self.limits.items():
            if k not in ("context", "gpu"):
                self.options.extend(["--" + k.replace("_", "-"), str(v)])
        if helper is not None:
            # Keep both grants even when a candidate executes only on the primary.
            self.limits.update(helper_gpu=helper, helper_vram_mib=a.helper_vram_mib)
            self.options.extend(["--gpu", "1", "--vram-mib", str(a.helper_vram_mib)])
        self.command = [str(a.ae.resolve(strict=True)), "serve" if self.service else "run",
                        str(a.weights.resolve(strict=True)), "--gpu", "0", "--context", str(a.context), *self.options]
        version = self.invoke([self.command[0], "--version"]).stdout.decode().strip()
        devices = json.loads(self.invoke([self.command[0], "devices"]).stdout)["devices"]
        if ([d["gpu"] for d in devices] != list(range(len(selected))) or
                len({d["pci"] for d in devices}) != len(selected)):
            raise ValueError("expected the selected GPUs in CUDA order")
        if ((getattr(a, "expected_pci", None) and [d["pci"] for d in devices] != a.expected_pci)
                or any(not service.same_card(old, new) for old, new in zip(getattr(a, "expected_cards", ()), devices))):
            raise ValueError("selected GPU identity changed; refresh the device inventory")
        smi = shutil.which("nvidia-smi")
        self.scope = {"limits": self.limits, "version": version,
                      "controller": sha(Path(__file__).read_bytes()),
                      "executable": identity(a.ae, True), "strategy": digest(PROFILES),
                      "weights": weights_id(a.weights)}
        for device, key, driver in zip(devices, ("device", "helper"), ("driver", "helper_driver")):
            device.pop("free_bytes", None)  # transient availability is checked by every plan
            self.scope[key] = device
            self.scope[driver] = self.invoke([smi, "--id=" + device["pci"], "--query-gpu=driver_version",
                                             "--format=csv,noheader"]).stdout.decode().strip() if smi else None
        if self.service:
            scripts = ("bunny_policy.py", "bunny_service.py", "local_service.py", "workflow_bench.py")
            workload = "workflow-v1" if a.workflow else "http-followup-v2"
            if a.session:
                workload = "session-extra-v1" if a.extra else "session-v1"
                scripts += ("session_bench.py",)
            self.scope.update(workload=workload,
                              strategy=digest(service.profiles(a)),
                              workflow={p: sha(Path(__file__).with_name(p).read_bytes()) for p in scripts})
            if v2:
                draft = file_ids(draft_files(a.flash_draft)) if a.flash_draft else None
                if getattr(a, "fixed_recipe", None):
                    self.scope["fixed_recipe"] = a.fixed_recipe
                if getattr(a, "flash_ahead", False):
                    self.scope["flash_ahead"] = True
                if a.kv_format != "f32":
                    self.scope["requested_kv_format"] = a.kv_format
                self.scope.update(format="bunny-service-v2", matmul=a.matmul,
                                  flash_checkpoint_mib=a.flash_checkpoint_mib, flash_draft=draft,
                                  strategy=digest({Path(m.__file__).name: sha(Path(m.__file__).read_bytes())
                                                   for m in (recipe, search, search.model, search.model.placement,
                                                             search.transfer, validation, usage, economy)}))

    def invoke(self, args, visible=False):
        check_benchmark_host()
        if getattr(self.a, "observer", None):
            self.a.observer.check()
        remaining = self.end - clock()
        if remaining <= 0:
            raise BudgetEnd("time")
        try:
            p = subprocess.run(args, capture_output=not visible, env=self.env, timeout=remaining)
        except subprocess.TimeoutExpired:
            raise BudgetEnd("timeout") from None
        if p.returncode:
            msg = p.stderr[-500:].decode(errors="replace") if p.stderr else "engine exited"
            raise RuntimeError(msg.strip())
        return p

    @cached_property
    def stream_boost(self):
        return b"qwen-stream-boost" in self.invoke([self.command[0], "--help"]).stdout

    def plan(self, profile):
        if "cpu_experts=" in profile and "mtp=auto" in profile and "codec=mapped" in profile and not self.stream_boost:
            raise RuntimeError("CPU-assisted adaptive drafts require qwen-stream-boost")
        options = ["--bunny-trial", profile] if self.service else PROFILES[profile]
        p = self.invoke([*self.command, *options, "--plan"])
        plan = self.records(p)[0]
        if self.service and plan.get("bunny_profile") != profile:
            raise RuntimeError("native service did not select the requested profile")
        return plan

    def records(self, p):
        rows = [json.loads(line) for line in p.stderr.splitlines() if line.startswith(b"{")]
        plan = record(rows, "stages")
        self.check_plan(plan)
        return plan, rows

    def check_plan(self, plan):
        live = getattr(self, "service", False)
        expected_math = "strict"
        if live:
            service.check_placement(plan, self.scope)
            if getattr(self.a, "v2", False):
                expected_math = service.check_recipe(plan, self.a)
                if getattr(self.a, "initial_layout", None) and plan["model_id"] != "qwen4-35b-a3b":
                    raise RuntimeError("initial layout needs a Qwen4 model")
                if any(plan["bunny_recipe"].get(k) != v for k, v in self.scope.get("fixed_recipe", {}).items()):
                    raise RuntimeError("native recipe dropped a fixed deployment setting")
        elif plan["vram_bytes"] > self.a.vram_mib << 20 or [s["gpu"] for s in plan["stages"]] != [0]:
            raise RuntimeError("execution plan outside requested GPU budget")
        pinned = max(plan["pinned_bytes"], plan.get("peak_pinned_bytes", 0))
        host = max(plan.get("peak_host_bytes", 0), plan["host_weights"] + pinned + plan["ple_mapping_bytes"])
        if (plan.get("matmul", None if live else "strict") != expected_math or
                pinned > self.a.pinned_mib << 20 or
                host > self.a.ram_mib << 20 or plan["context_per_lane"] != self.a.context or
                plan["parallel"] != (self.a.parallel if live else 1) or plan["prefix_cache"] != live or
                (live and plan["kv_pool_tokens"] != self.a.kv_pool_tokens)):
            raise RuntimeError("execution plan outside requested budget")

    def measure(self, profile, path):
        if self.service:
            return service.measure(self, profile, path)
        start = clock()
        p = self.invoke([*self.command, *PROFILES[profile], "--prompt-file", str(path), "--trace-input"])
        plan, rows = self.records(p)
        ids = record(rows, "input_ids")["input_ids"]
        stats = record(rows, "finish")
        metrics = [stats.get(k) for k in ("decode_tps", "ttft_ms", "prefill_tps")]
        count = stats["sampled_tokens"]
        if not p.stdout.strip():
            raise RuntimeError("no_visible_output")
        if (len(ids) != stats["prompt_tokens"] or stats["finish"] not in ("length", "stop")
                or not 2 <= count <= self.a.max_tokens or len(ids) + count > self.a.context
                or (stats["finish"] == "length" and count != self.a.max_tokens)
                or not all(x and math.isfinite(x) and x > 0 for x in metrics)):
            raise RuntimeError("incomplete measurement")
        return {"profile": profile, "plan": plan, "input": digest(ids), "output": sha(p.stdout),
                "stats": stats, "seconds": clock() - start}


def record(rows, key):
    for row in rows:
        if key in row:
            return row
    raise RuntimeError(f"missing engine record: {key}")


def compare(a, b, goal, tasks=None, first_ms=None):
    x, y = a["stats"], b["stats"]
    same = (a["input"] == b["input"] and a.get("output") is not None and a["output"] == b.get("output") and
            x["sampled_tokens"] == y["sampled_tokens"] and x["finish"] == y["finish"])
    failures = {row["profile"]: problem for row in (a, b) if (problem := service.issues(row))}
    if failures:
        return dict(matched=same, regression=False, score=0., ratios={}, failures=failures)
    ratios = {"decode": y["decode_tps"] / x["decode_tps"],
              "ttft": x["ttft_ms"] / y["ttft_ms"],
              "prefill": y["prefill_tps"] / x["prefill_tps"]}
    interactive = statistics.geometric_mean(ratios.values())
    if "turns" in a or "workflow" in a or "session" in a:
        ratios.update(service.ratios(a, b))
    score = interactive if goal == "balanced" else ratios[goal]
    result = dict(matched=same, ratios=ratios)
    if first_ms:
        before, after = (policy.first_budget(row, first_ms) for row in (a, b))
        result["workflow_first_ms"] = dict(limits=first_ms, baseline=before, candidate=after)
        ratios["workflow_first"] = before["worst_fraction"] / after["worst_fraction"]
        if goal == "ttft":
            score = ratios["workflow_first"]
    if tasks or ("startup_s" in a and "startup_s" in b):
        result["load"] = policy.costs(a, b, tasks)
        if tasks:
            ratios["amortized"] = result["load"]["amortized_ratio"]
            score = min(score, ratios["amortized"])
    return dict(**result, score=score, regression=min(ratios.values()) < .95)


def assess(report, base, challenger):
    prefs = report.get("policy", {})
    pair = compare(base, challenger, report["goal"], prefs.get("tasks_per_load"), prefs.get("workflow_first_ms"))
    if (pair["matched"] and not pair.get("failures") and challenger.get("plan", {}).get("adaptive_mtp")
            and recipe.mapped_draft_pair(base.get("plan", {}), challenger["plan"])):
        # Attribution is possible only when the storage and worker grants
        # stayed fixed. A short answer can end before the first draft.
        left, right = (r.get("verification", {}) for r in (base, challenger))
        work = ("drafted", "proposed", "batches", "rows")
        if not left or not right or all(left.get(k) == right.get(k) for k in work):
            pair["failures"] = {challenger["profile"]: {"draft": "no_adaptive_work"}}
    if (report.get("check_mtp_cost") and base["case"] == 0 and pair["matched"]
            and not pair.get("failures") and draft.inactive_cost(base, challenger)):
        pair["inactive_mtp_cost"] = True
    return pair


def review(report):
    if report.get("aborted"):
        return {"status": "aborted"}
    base = report["baseline"]["profile"]
    runs = report["runs"]
    rows = {(r["case"], r["profile"]): r for r in runs if "repeat" not in r}
    identities = {(r["case"], r["profile"], r.get("repeat", 0)) for r in runs}
    if len(identities) != len(runs) or len(runs) > report.get("max_runs", 16):
        return {"status": "invalid_runs"}
    if any("repeat" in r and (not report.get("paired_check") or r["case"] not in (1,2)
                               or r["repeat"] != 1) for r in runs):
        return {"status": "invalid_runs"}
    if rows and ((0, base) not in rows or any(i not in (0, 1, 2) for i, _ in rows)):
        return {"status": "invalid_runs"}
    if "plans" in report and any(report["plans"].get(r["profile"]) != r["plan"] for r in runs):
        return {"status": "invalid_runs"}

    def pair(i, p):
        return assess(report, rows[i,base], rows[i,p])

    screening = {p: pair(0,p) for i,p in rows if i == 0 and p != base}
    decision = {"screening": screening, "status": "inconclusive"}
    for (i, name), row in rows.items():
        if name == base and (failures := service.issues(row)):
            decision.update(status="incomplete", baseline_case=i, baseline_failures=failures)
            if limits := report.get("policy", {}).get("workflow_first_ms"):
                steps = row.get("workflow", {}).get("steps", {})
                measured = {n: ms for n, ms in limits.items() if steps.get(n, {}).get("first_ms")}
                waits = (policy.first_budget(row, measured) if measured
                         else dict(actual_ms={}, missed=[], worst_fraction=None))
                decision["baseline_first_ms"] = dict(
                    limits=limits, missing=sorted(limits.keys() - measured.keys()), **waits)
            return decision
    _, best = search.model.challenger(screening)
    if not best:
        if any(r.get("failures") for r in screening.values()):
            decision["status"] = "incomplete"
        elif screening and not any(r["matched"] for r in screening.values()):
            decision["status"] = "output_changed"
        elif any(validation.missed_budget(r) for r in screening.values()):
            decision["status"] = "workflow_first_missed"
        return decision
    decision["challenger"] = best
    decision.update(validation.review(report, best, assess))
    return decision


def suggest(plan, version, goal):
    # Dispatch on actual model capabilities, not the name of the weight file.
    if not plan["ple_h2d_per_step"]:
        return ["large", "medium", "small"]
    plain, first, second = "large", "mtp1", "mtp2"
    if "+cublas" in version.split():
        plain, first, second = "sgemm", "sgemm-mtp1", "sgemm-mtp2"
    names = [first, second, plain] if goal == "decode" else [plain, first, second]
    if plan["expert_cache_slots"]:
        names.extend(["cpu2", "cpu4"])
    return [*names, "large", "mtp1", "mtp2", "small"]


def admit(session, name, plans, rejected, trial=None):
    if trial is None:
        try:
            trial = session.plan(name)
        except RuntimeError as error:
            rejected[name] = str(error)
            return
    if getattr(session.a, "service", False):
        if name.startswith("prefill-aligned") and not service.aligned(next(iter(plans.values())), trial):
            rejected[name] = "window, cache, projection or decoding controls differ from baseline"
            return
        if getattr(session.a, "policy", {}).get("resident_experts") and not policy.resident(trial):
            rejected[name] = "requires resident experts"
            return
        v2 = getattr(session.a, "v2", False)
        if v2 and next(iter(plans.values()))["matmul"] != trial["matmul"]:
            rejected[name] = "resolved arithmetic differs from baseline"
            return
        fingerprint = recipe.equivalence(trial) if v2 else trial
        for p, other in plans.items():
            if (recipe.equivalence(other) if v2 else other | {"bunny_profile": name}) == fingerprint:
                rejected[name] = "duplicate native placement: " + p
                return p
    plans[name] = trial
    return name


def candidates(session, base, approved=None, context=None, *, fp32_unavailable=False):
    a = session.a
    anchor = session.plan(base)
    if approved is not None and anchor != approved:
        raise ValueError("active service plan changed; recalibrate in a new --state")
    plans, rejected = {base: anchor}, {}
    if getattr(a, "v2", False):
        fixed = getattr(a, "fixed_recipe", None)
        if fp32_unavailable and not a.proposal:
            # initial_control already tried the default graph. Keep automatic
            # neighbours in the granted layout. External recipes stay literal.
            fixed = dict(fixed or {}, kv=session.scope["requested_kv_format"])
        stream_boost = not a.proposal and recipe.can_adapt_mapped(anchor) and getattr(session, "stream_boost", False)
        names = recipe.propose(anchor, a.goal, a.proposal, context, fixed, stream_boost=stream_boost)
        default = recipe.name(fixed)
        # A new native baseline must be able to retire an older personal choice.
        # An explicit proposal has first use of the available trial slots.
        order = (*names, default) if a.proposal else (default, *names)
        for name in dict.fromkeys(order):
            if name != base:
                admit(session, name, plans, rejected)
        return plans, rejected
    # Reserve two paired holdouts. Smaller budgets are screening-only.
    limit = a.max_runs - 4 if a.max_runs >= 6 else a.max_runs
    live = getattr(a, "service", False)
    if live:
        available = service.profiles(a)
        names = a.candidate or getattr(a, "policy", {}).get("profiles")
        if getattr(a, "learn_split", False):
            names = [a.split_source, *(names or ())]
        # Layout changes require an explicit candidate or a named policy.
        names = names or [p for p in available if p not in service.CODECS]
    else:
        names = a.candidate or ["default", *suggest(anchor, session.scope["version"], a.goal)]
    for p in dict.fromkeys(names):
        if not live and len(plans) == limit:
            break
        if live and p not in available:
            rejected[p] = "profile unavailable for these devices"
            continue
        p = service.resolve(p, anchor)
        if p == base:
            continue
        admit(session, p, plans, rejected)
    return plans, rejected


def inputs(a, folder, report):
    """Freeze all sources before measurement. History can see only scenario 0."""
    if getattr(a, "workflow", False) or getattr(a, "session", False):
        cases, meta = service.workflow_cases(a)
        report["session" if a.session else "workflow"] = meta
        report["scenario"] = meta["scenarios"][0]
        return cases
    if getattr(a, "service", False):
        source = ([p.read_text(encoding="utf-8-sig") for p in a.case] if a.case
                  else service.examples(a.context - 2*a.max_tokens))
        texts = [encode(service.read_case(t)).encode() for t in source]
    elif a.case:
        texts = [p.read_bytes() for p in a.case]
    else:
        texts = [t.replace("\n", os.linesep).encode() for t in synthetic_cases(a.context - a.max_tokens)]
    if len(set(texts)) != 3 or not all(t.strip() for t in texts):
        raise ValueError("use three distinct nonempty prompts")
    report["scenario"] = sha(texts[0])
    paths = [folder / f"{i}.txt" for i in range(3)]
    for path, text in zip(paths, texts):
        path.write_bytes(text)
    return paths


def evidence(folder, trial):
    data = json.loads((folder / f"{trial}.json").read_bytes())
    if digest(data) != trial or data.get("aborted"):
        raise ValueError("stale or incomplete trial")
    return data


def history(report, folder, trial):
    """Re-score the original selection task under the current goal, never its holdouts."""
    old = evidence(folder, trial)
    if any(old.get(k) != report[k] for k in ("scope", "baseline", "scenario")):
        raise ValueError("STALE_HISTORY: changed environment, baseline or selection task")
    plans, base = report["plans"], report["baseline"]["profile"]
    rows = {}
    for row in old["runs"]:
        p = row["profile"]
        if row["case"] != 0 or p not in plans:
            continue
        if p in rows or row["plan"] != plans[p] or old["plans"][p] != plans[p]:
            raise ValueError("STALE_HISTORY: changed or ambiguous native plan")
        rows[p] = row
    if base not in rows or service.issues(rows[base]):
        raise ValueError("history requires a complete selection baseline")
    anchor = rows[base]
    scores, seconds = {}, {base: anchor["seconds"]}
    timing = {}
    prior_windows = {}
    work = search.model.screen_work(anchor) if report.get("search") == "active" else None
    for name, row in rows.items():
        if name == base:
            continue
        pair = assess(report, anchor, row)
        if pair["matched"] and not pair.get("failures"):
            seconds[name] = row["seconds"]
            if pair.get("inactive_mtp_cost"):
                continue  # Budget the run, but do not learn a gain from unchanged work.
            scores[name] = 0. if pair["regression"] or validation.missed_budget(pair) else pair["score"]
            if report.get("search") == "active" and (load := pair.get("load")):
                # Reprice only the matched first task. No previous trial cost is due again.
                quote = economy.screening(report, load["hot_saved_ms"], load["extra_startup_ms"])
                net = quote.get("net_ms", quote.get("net_per_task_ms"))
                quote["deprioritize"] = net is not None and net <= 0
                quote["hot_ratio"] = pair["ratios"]["complete"]
                timing[name] = quote
                # Reuse only a negative screen of this exact native plan.
                # A lower loading cost can still pay for slower hot requests.
                if (work and search.model.window_only(plans[base], plans[name])
                        and search.model.flat_window(anchor, row, pair)
                        and search.model.screen_work(row) == work):
                    prior_windows[name] = dict(trial=trial, work=work, task_ms=anchor["stats"]["total_ms"],
                                               score=pair["score"], seconds=row["seconds"])
    report["history"] = dict(trial=trial, case=0, screening=scores, seconds=seconds, attempted=list(rows),
                             fresh_tokens=service.fresh_tokens(anchor))
    if timing:
        report["history"]["timing"] = timing
    if prior_windows:
        report["window_history"] = prior_windows
    if "workflow" in anchor:
        limits = report.get("policy", {}).get("workflow_first_ms", {})
        report["history"]["workflow"] = {p: policy.workflow_sample(rows[p], limits) for p in seconds}
    source = report.get("split_source")
    if source in seconds:
        return service.balanced_prefix(rows[source])


def recent_history(report, folder, trials):
    """Studio supplies newest first. Keep the latest direct test of each window."""
    base = report["plans"][report["baseline"]["profile"]]
    pending = {p for p, plan in report["plans"].items()
               if report.get("search") == "active" and search.model.window_only(base, plan)}
    for trial in trials:
        sample = dict(report, window_history={})
        try:
            history(sample, folder, trial)
        except (FileNotFoundError, ValueError):
            continue
        report.setdefault("history", sample["history"])
        for name in pending.intersection(sample["window_history"]):
            report.setdefault("window_history", {})[name] = sample["window_history"][name]
        pending.difference_update(sample["history"]["attempted"])
        if not pending:
            break


def propose(session, report, proposal):
    report["proposal"] = proposal
    if not proposal:
        return
    p = proposal["profile"]
    if p in report["plans"]:
        return p
    plans, rejected = report["plans"], report["rejected"]
    selected = admit(session, p, plans, rejected)
    # A small helper may hold fewer layers than the balanced estimate.
    # Ask the native planner for the largest fitting prefix, then run just one.
    capacity = "prefill helper cannot fit the requested prefix"
    if not selected and capacity in rejected[p]:
        lo, hi = proposal["original"], proposal["layers"] - 1
        best = None
        while lo <= hi:
            cut = (lo + hi) // 2
            name = service.split_name(report["split_source"], cut)
            try:
                best = session.plan(name)
            except RuntimeError as error:
                if capacity not in str(error):
                    rejected[name] = str(error)
                    return
                hi = cut - 1
            else:
                lo = cut + 1
        if best:
            proposal.update(requested_layers=proposal["layers"], layers=best["prefill_helper"]["layers"])
            selected = admit(session, best["bunny_profile"], plans, rejected, best)
    if selected:
        proposal["profile"] = selected
    return selected


def calibrate(session, report, paths, pending):
    a = session.a
    plans, rows = report["plans"], report["runs"]
    base = report["baseline"]["profile"]
    live = getattr(a, "service", False)
    observer = getattr(a, "observer", None)

    def run(case, profile, *, repeat=False):
        estimate = policy.forecast(report, [profile]) or 0
        if report.get("reuse") and session.paired.profile == profile:
            estimate = 1.1 * max(0, rows[-1]["seconds"] - rows[-1]["startup_s"])
        if len(rows) >= a.max_runs or session.end - clock() < estimate:
            raise BudgetEnd("insufficient resources for the next trial")
        report["attempt"] = {"case": case, "profile": profile}
        if repeat:
            report["attempt"]["repeat"] = 1
        write(pending, report)
        if observer:
            observer.begin(**report["attempt"])
        else:
            print(f"{'recheck' if repeat else 'case'} {case} {profile}", file=sys.stderr, flush=True)
        try:
            row = session.measure(profile, paths[case])
        except service.Incomplete as error:
            if not getattr(a, "v2", False) or not error.evidence:
                raise
            # Keep a failed dialogue visible to the reviewer and to the owner.
            # Its failed checks still disqualify it from selection or release.
            row = error.evidence
        rows.append({**report["attempt"], **row})
        if row["plan"] != plans[profile]:
            raise RuntimeError("execution plan changed during calibration")
        del report["attempt"]
        write(pending, report)
        stats = {**row["stats"], "failures": service.issues(row)}
        if observer:
            observer.measured(stats)
        else:
            print(encode(stats), file=sys.stderr, flush=True)
        return row

    anchor = run(0, base)
    if service.issues(anchor):
        return
    if "economy" in report:
        economy.price(report, "anchor", anchor["stats"]["total_ms"], 1000*anchor["startup_s"])
        if report["economy"].get("deferred"):
            return
    order = report["screening_order"]
    if live:
        order = policy.schedule(report, service.fresh_tokens(anchor), explicit=explicit_order(a),
                                available=session.end - clock() + anchor["seconds"])
    if report.get("search") == "active":
        if a.prior:
            report["prior"] = search.transfer.hints(report, a.knowledge)
        slots = len(order) - 1
        order[:] = [base]
        for _ in range(slots):
            p = search.select(report, review(report), session.end - clock())
            if not p:
                break
            order.append(p)
            run(0, p)
        report.setdefault("stop_reason", "screening_limit")
    else:
        for p in order[1:]:
            run(0, p)
    if report.get("learn_split") and "history" not in report:
        sample = next((r for r in rows if r["profile"] == report["split_source"]), None)
        profile = propose(session, report, service.balanced_prefix(sample) if sample else None)
        if profile and profile not in order:
            order.append(profile)
            run(0, profile)
    winner = review(report).get("challenger")
    if winner and a.max_runs >= 6:
        pilot = next(r for r in rows if r["profile"] == winner)
        if not economy.screen(report, anchor, pilot):
            return
        # Freeze one candidate. Reverse the order on the second unseen task.
        for i, pair in enumerate(((winner, base), (base, winner)), 1):
            for p in pair:
                row = run(i, p)
                if p == base and service.issues(row):
                    return
        check = review(report).get("paired_check", {})
        if check.get("status") != "required":
            return
        extra = validation.schedule(check["cases"], base, winner)
        names = [p for _,p in extra]
        if len(rows) + len(extra) > a.max_runs:
            report["paired_skip"] = "run_budget"
        elif policy.batch_forecast(report, names, winner) > session.end - clock():
            report["paired_skip"] = "time_budget"
        else:
            for i, p in extra:
                run(i, p, repeat=True)


def explicit_order(a):
    return bool(a.candidate or getattr(a, "proposal", None))


def context_id(scope, state):
    return digest(dict(scope=digest(scope), revision=state["revision"], profile=state["profile"]))


def experiment(session, state):
    a = session.a
    baseline = state["profile"]
    v2 = getattr(a, "v2", False)
    context = context_id(session.scope, state) if v2 else None
    plans, rejected = candidates(session, baseline, state.get("service_plan"), context,
                                 fp32_unavailable=state.get("fp32_control_unavailable", False))
    report = {"scope": session.scope, "baseline": state, "goal": a.goal, "seconds": a.seconds,
              "started_unix": int(time.time()), "max_runs": a.max_runs, "plans": plans, "rejected": rejected,
              "screening_order": list(plans), "runs": []}
    if v2:
        report.update(context=context, revision=state["revision"])
        report["reuse"] = not (a.reload_each or a.workflow or a.session)
        if a.recheck:
            report["paired_check"] = True
        search.prepare(report, a)
        # Persist the screening rule so archived trials replay their original decision.
        if report["search"] == "active" and any(p.get("mtp_cost") for p in plans.values()):
            report["check_mtp_cost"] = True
    if getattr(a, "policy", None):
        report["policy"] = a.policy
    if getattr(a, "learn_split", False):
        source = service.resolve(a.split_source, plans[baseline])
        if source not in plans:
            raise ValueError("no feasible helper to calibrate: " + rejected[source])
        report.update(learn_split=True, split_source=source)
    pending = a.state / f"pending-{time.time_ns()}.json"
    with tempfile.TemporaryDirectory(dir=a.state) as temp:
        paths = inputs(a, Path(temp), report)
        observations = getattr(a, "observations", None)
        if v2:
            economy.begin(report, usage.summary(observations) if observations else {})
        if getattr(a, "history", None):
            proposal = history(report, a.state, a.history)
            if report.get("learn_split"):
                if not proposal:
                    raise ValueError(f"history needs a matching, completed {source} run with measured stages")
                propose(session, report, proposal)
        elif getattr(a, "recent_trials", None):
            # Studio can estimate the next budget from a verified selection run.
            # An explicitly supplied --history above still requires an exact match.
            recent_history(report, a.state, a.recent_trials)
        if getattr(a, "service", False):
            fresh = report.get("history", {}).get("fresh_tokens")
            policy.schedule(report, fresh, explicit=explicit_order(a), available=session.end - clock())
        deferred = report.get("economy", {}).get("deferred")
        def personalize():
            if report.get("search") == "active" and observations:
                report["workload"] = usage.predict(report, observations)

        if a.action == "plan":
            personalize()
            if v2 and not getattr(a, "local_view", False):
                return public_plan(report)
            return report
        learn_from_base = "history" not in report and baseline == report.get("split_source")
        if len(report["screening_order"]) < 2 and not learn_from_base:
            raise ValueError("no other feasible profile; inspect plan, selection and rejected candidates")
        try:
            if v2 and a.probe and not deferred:
                search.probe(session, report)
            personalize()
            if not deferred:
                with service.PairedServices() if report.get("reuse") else nullcontext() as resident:
                    session.paired = resident
                    calibrate(session, report, paths, pending)
        except (BudgetEnd, RuntimeError, KeyboardInterrupt, json.JSONDecodeError) as e:
            report["aborted"] = str(e) or "interrupted"
    report["elapsed"] = clock() - session.started
    if getattr(a, "observer", None) and a.observer.cancelled:
        report["aborted"] = "cancelled"
    elif report["elapsed"] > a.seconds:
        report["aborted"] = "time"
    report["decision"] = review(report)
    if "economy" in report and not report.get("aborted"):
        economy.settle(report, report_cost(report).get("holdouts"))
    trial = digest(report)
    # Publishing evidence must not depend on closing a progress reader.
    write(a.state / f"{trial}.json", report)
    with suppress(PermissionError):
        pending.unlink(missing_ok=True)
    if v2 and not getattr(a, "local_view", False):
        return public_result(report, trial)
    return {"trial": trial, "baseline": state, "elapsed": report["elapsed"],
            "runs": len(report["runs"]), "decision": report["decision"], "aborted": report.get("aborted"),
            "attempt": report.get("attempt"), "screening_order": report["screening_order"],
            **{k: report[k] for k in ("history", "proposal", "selection") if k in report}}


def public_devices(scope):
    """Map the operator's requested numbers to the engine's CUDA ordinals."""
    keys = ("gpu", "name", "sm", "vram_bytes")
    limits = scope["limits"]
    return [dict(requested_gpu=limits[prefix + "gpu"], budget_mib=limits.get(prefix + "vram_mib"),
                 **{k: scope[device][k] for k in keys})
            for device, prefix in (("device", ""), ("helper", "helper_")) if device in scope]


def public_plan(report):
    """Local bindings, raw histories and task fingerprints stay in the state directory."""
    return dict(context=report["context"], revision=report["revision"], goal=report["goal"],
                devices=public_devices(report["scope"]),
                baseline=report["baseline"]["profile"], screening_order=report["screening_order"],
                rejected=report["rejected"], selection=report["selection"], plans={
                    name: dict(recipe.describe(plan)["runtime"], bunny_recipe=plan["bunny_recipe"])
                    for name, plan in report["plans"].items()}, **control_notice(report["baseline"]),
                **search.features(report))


def public_result(report, trial, *, horizon=None, load_span=None):
    result = dict(context=report["context"], revision=report["revision"], trial=trial,
                  devices=public_devices(report["scope"]),
                  baseline=report["baseline"]["profile"], goal=report["goal"],
                  elapsed=report["elapsed"], runs=len(report["runs"]), decision=report["decision"],
                  screening_order=report["screening_order"], selection=report["selection"])
    if report.get("aborted"):
        result.update(aborted=report["aborted"], attempt=report.get("attempt"))
    else:
        result.update(cost=report_cost(report, horizon=horizon, load_span=load_span))
        if investigation := draft.investigate(report):
            result["draft_analysis"] = investigation
        if report.get("search") == "fixed" and len(report["decision"].get("screening", {})) > 1:
            result["replay"] = search.replay(report)
    return result | control_notice(report["baseline"]) | search.features(report)


def execute(a):
    v2 = getattr(a, "v2", False)
    if a.action == "report":
        report = evidence(a.state, a.trial)
        if report["scope"].get("format") != "bunny-service-v2" or report["decision"] != review(report):
            raise ValueError("expected a valid v2 trial")
        return public_result(report, a.trial, horizon=a.horizon, load_span=a.load_span)
    pointer = a.state / "active.json"
    initial = initial_recipe(getattr(a, "fixed_recipe", None), getattr(a, "initial_layout", None)) if v2 else START
    saved = pointer.exists()
    state = json.loads(pointer.read_text(encoding="utf8")) if saved else initial
    if a.action == "describe" and not v2:
        result = {"profiles": service.profiles(a) if a.service else PROFILES, "goals": goals(a), "active": state}
        if a.service:
            result["policy"] = dict(format=policy.FORMAT, max_bytes=policy.MAX_BYTES,
                                    profiles=service.REGISTERED, goal=goals(a),
                                    tasks_per_load=[1, policy.MAX_TASKS], resident_experts="boolean")
            if a.workflow:
                result["policy"]["workflow_first_ms"] = list(service.workflow.LIMIT)
        return result
    if a.action in ("activate", "rollback") and state["revision"] != a.expect:
        raise ValueError("STALE_REVISION")
    session = Session(a)
    if v2 and not saved:
        state = initial_control(session, initial)
    if state.get("context") and state["context"] != digest(session.scope):
        raise ValueError("STALE_CONTEXT: revalidate in a fresh profile directory")
    if a.action == "describe":
        plan = session.plan(state["profile"])
        if state.get("service_plan", plan) != plan:
            raise ValueError("active service plan changed; recalibrate in a new --state")
        return dict(recipe.describe(plan), context=context_id(session.scope, state), revision=state["revision"],
                    devices=public_devices(session.scope),
                    profile=state["profile"], goals=goals(a), **control_notice(state))
    if a.action in ("plan", "trial"):
        return experiment(session, state)
    current = state["profile"]
    if a.action == "run":
        session.invoke([*session.command, *PROFILES[current], "--prompt-file", str(a.prompt_file)], visible=True)
        return None
    if a.action == "activate":
        report = evidence(a.state, a.trial)
        if report["scope"] != session.scope or report["baseline"] != state:
            raise ValueError("stale or incomplete trial")
        decision = review(report)
        if decision["status"] != "eligible" or decision != report["decision"]:
            raise ValueError("insufficient evidence")
        if getattr(a, "service", False):
            anchor = report["plans"][current]
            if state.get("service_plan", anchor) != anchor or session.plan(current) != anchor:
                raise ValueError("baseline service plan changed since calibration")
        profile = decision["challenger"]
    else:
        if not state.get("previous"):
            raise ValueError("no previous profile")
        profile = state["previous"]
    plan = session.plan(profile)
    if a.action == "activate" and plan != report["plans"][profile]:
        raise ValueError("execution plan changed since calibration")
    active = {"profile": profile, "previous": current, "revision": state["revision"] + 1,
              "context": digest(session.scope), "previous_trial": state.get("trial"),
              "trial": a.trial if a.action == "activate" else state.get("previous_trial")}
    if getattr(a, "service", False):
        previous = report["plans"][current] if a.action == "activate" else state["service_plan"]
        if a.action == "rollback" and plan != state["previous_plan"]:
            raise ValueError("prior service plan has changed")
        active.update(service_plan=plan, previous_plan=previous, **control_notice(state))
    write(pointer, active)
    if v2 and not getattr(a, "local_view", False):
        return dict(revision=active["revision"], profile=profile, previous=current,
                    context=context_id(session.scope, active), trial=active.get("trial"))
    return active


def add_v2_options(p):
    p.add_argument("--v2", action="store_true", help="use native composable recipes; implies --service")
    p.add_argument("--matmul", choices=("strict", "boost"), default="strict")
    p.add_argument("--kv-format", choices=("f32", "fit", "fit-i8", "prefix8", "adaptive"), default="f32",
                   help="allow one lossy KV policy alongside the FP32 control in v2")
    p.add_argument("--flash-draft", type=Path, help="operator-supplied Flash RT directory")
    p.add_argument("--flash-checkpoint-mib", type=int, default=0)
    p.add_argument("--flash-ahead", action="store_true", help="keep Flash RT ahead, phase and automatic depth in every trial")
    p.add_argument("--wide-cache", action="store_true", help="keep the Qwen4 4096-row window and automatic projection cache")


def check_v2_options(p, a):
    if not a.v2:
        if (a.matmul != "strict" or a.kv_format != "f32" or a.flash_draft or a.flash_checkpoint_mib
                or a.flash_ahead or a.wide_cache):
            p.error("matrix, KV, Flash and wide-cache overrides require --v2")
        return
    a.service = True
    if a.kv_format != "f32":
        if a.parallel not in (None, 1) or a.kv_pool_tokens:
            p.error("compact KV requires one lane with private KV storage")
        a.parallel = 1
    if a.flash_checkpoint_mib < 0:
        p.error("--flash-checkpoint-mib cannot be negative")
    if a.flash_draft and not (a.flash_checkpoint_mib and getattr(a, "helper_gpu", None) is not None):
        p.error("--flash-draft needs --helper-gpu and a positive --flash-checkpoint-mib")
    if a.flash_ahead:
        if not a.flash_draft or (a.cores or 0) < 2 or a.parallel not in (None, 1):
            p.error("--flash-ahead needs --flash-draft, at least two cores and one lane")
        a.parallel = 1
        a.fixed_recipe = FLASH_AHEAD
    if a.wide_cache:
        if (a.flash_draft or a.flash_checkpoint_mib or a.helper_gpu is not None or a.parallel not in (None, 1)
                or (a.context is not None and a.context < 4096)):
            p.error("--wide-cache needs single-GPU, single-lane Qwen4 and at least 4096 context positions")
        a.parallel = 1
        a.fixed_recipe = WIDE_CACHE


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("action", choices=("describe", "plan", "trial", "report", "activate", "rollback", "run"))
    add_v2_options(p)
    p.add_argument("--initial-layout", type=recipe.initial_layout,
                   help="start a fresh Qwen4 v2 comparison from a deployed recipe, e.g. v2:codec=phase,window=4096")
    p.add_argument("--proposal", type=Path, help="v2 strategy for a service plan or trial")
    p.add_argument("--reload-each", action="store_true", help="restart between every trial instead of pairing isolated dialogues")
    p.add_argument("--recheck", action="store_true", help="one reverse-order repeat per borderline holdout (v2 dialogues)")
    p.add_argument("--search", choices=("active", "fixed"), help="re-estimate each v2 experiment or keep the original order")
    p.add_argument("--probe", action="store_true", help="measure local memory and computation with adjacent ae_calibrate")
    p.add_argument("--prior", type=Path, help="portable prior from bunny_transfer.py, ranking only")
    p.add_argument("--horizon", type=int, help="expected similar tasks over the tuning lifetime")
    p.add_argument("--load-span", type=int, help="expected tasks per load for active tuning or offline repricing")
    p.add_argument("--state", type=Path, default=Path(".local/bunny"))
    p.add_argument("--ae", type=Path)
    p.add_argument("--weights", type=Path)
    for name in ("gpu", "seconds", "vram-mib", "ram-mib", "cores", "helper-gpu", "helper-vram-mib"):
        p.add_argument("--" + name, type=int)
    p.add_argument("--pinned-mib", type=int, default=64)
    p.add_argument("--reserve-mib", type=int, default=512)
    p.add_argument("--context", type=int)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--max-runs", type=int)
    p.add_argument("--service", action="store_true", help="measure fresh and incremental SSE via isolated ae serve")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--workflow", action="store_true", help="grade overlapping clients; implies --service")
    modes.add_argument("--session", action="store_true", help="grade a five-step long session; implies --service")
    p.add_argument("--extra", action="store_true", help="use the extended built-in --session source")
    p.add_argument("--source-rev", help="use historical workflow or session sources instead of bundled tools")
    p.add_argument("--parallel", type=int)
    p.add_argument("--kv-pool-tokens", type=int, default=0)
    p.add_argument("--candidate", action="append")
    p.add_argument("--policy", type=Path, help="UTF-8 bunny-policy-v1 preferences for a service plan or trial")
    p.add_argument("--history", help="reuse a matching local trial ID for scheduling only")
    p.add_argument("--learn-split", action="store_true",
                   help="propose a measured helper split for --session or --workflow")
    p.add_argument("--case", type=Path, action="append")
    p.add_argument("--prompt-file", type=Path)
    p.add_argument("--goal", choices=(*GOALS, "complete", "throughput"))
    p.add_argument("--trial")
    p.add_argument("--expect", type=int)
    a = p.parse_args(argv)
    check_v2_options(p, a)
    if a.initial_layout:
        if (not a.v2 or a.parallel not in (None, 1) or a.workflow or a.kv_pool_tokens or
                a.wide_cache or a.flash_draft or a.flash_checkpoint_mib):
            p.error("--initial-layout needs single-lane Qwen4 --v2 without --wide-cache or Flash settings")
        a.parallel = 1
    structured = a.session or a.workflow
    a.service |= structured
    planning = a.action in ("plan", "trial")
    if a.recheck and not (a.v2 and planning and not structured):
        p.error("--recheck requires a v2 dialogue plan or trial")
    if (a.search or a.probe or a.reload_each or a.prior) and not (a.v2 and planning):
        p.error("search controls require a v2 plan or trial")
    a.search = a.search or "active"
    active = planning and a.search == "active" and not a.proposal
    if a.prior and not active:
        p.error("prior only affects automatic search")
    if a.horizon is not None or a.load_span is not None:
        if not a.v2 or not (active or a.action == "report"):
            p.error("--horizon and --load-span require active v2 tuning or a v2 report")
        if any(n is not None and n < 1 for n in (a.horizon, a.load_span)):
            p.error("--horizon and --load-span must be positive")
    if a.prior:
        try:
            a.knowledge = search.transfer.load(a.prior)
        except (OSError, ValueError) as error:
            p.error(str(error))
    if a.proposal and not (a.v2 and planning):
        p.error("--proposal requires a v2 plan or trial")
    if a.v2 and (a.candidate or a.learn_split):
        p.error("use --proposal for v2, not --candidate or --learn-split")
    if a.action in ("activate", "report") and (not a.trial or len(a.trial) != 64 or
                                              set(a.trial) - set("0123456789abcdef")):
        p.error("supply --trial <trial id>")
    if a.action == "report":
        if not a.v2:
            p.error("report requires --v2")
        return a
    if a.helper_gpu is not None or a.helper_vram_mib is not None:
        if not a.service or a.helper_gpu is None or a.helper_vram_mib is None:
            p.error("--helper-gpu and --helper-vram-mib require each other and service mode")
        if a.helper_gpu < 0 or a.helper_gpu == a.gpu or a.helper_vram_mib <= 0:
            p.error("use a distinct helper GPU and a positive VRAM cap")
    if (a.policy or a.history is not None) and not (planning and a.service):
        p.error("--policy and --history are for service plans and trials only")
    if a.history is not None and (len(a.history) != 64 or set(a.history) - set("0123456789abcdef")):
        p.error("supply --history <trial id> from this --state")
    if a.policy:
        try:
            a.policy = policy.read(a.policy, service.REGISTERED, goals(a),
                                   service.workflow.LIMIT if a.workflow else ())
        except (ValueError, OSError) as error:
            p.error(str(error))
        if a.goal and a.policy.get("goal", a.goal) != a.goal:
            p.error("--goal conflicts with policy")
        if a.load_span and a.policy.get("tasks_per_load", a.load_span) != a.load_span:
            p.error("--load-span conflicts with tasks_per_load")
        if a.v2 and "profiles" in a.policy:
            p.error("named profiles are v1 only; use --proposal for v2")
        allowed = a.policy.get("profiles", service.REGISTERED)
        if a.candidate and not set(a.candidate).issubset(allowed):
            p.error("--candidate outside policy profiles")
    else:
        a.policy = {}
    a.goal = a.goal or a.policy.get("goal") or ("complete" if a.session else "balanced")
    if a.goal not in goals(a):
        p.error("complete requires --service and throughput requires --workflow")
    if a.source_rev is not None:
        if not structured or a.case or not planning or not a.source_rev.strip():
            p.error("use --source-rev <commit> only for a --workflow or --session plan/trial without --case")
        try:
            a.source_rev = service.checkout_revision(a.source_rev)
        except ValueError as error:
            p.error(str(error))
    if a.extra and (not a.session or a.case):
        p.error("--extra requires a built-in --session without --case")
    if a.session:
        defaults = (131072 if a.extra else 49152, max(service.workflow.LIMIT.values()), 2, 1)
    elif a.workflow:
        defaults = (16384, max(service.workflow.LIMIT.values()), 2, 4)
    elif a.service:
        defaults = (8192, 512, 6, 1)
    else:
        defaults = (2048, 64, 8, 1)
    for field, default in zip(("context", "max_tokens", "max_runs", "parallel"), defaults):
        if getattr(a, field) is None:
            setattr(a, field, default)
    if a.learn_split and not (planning and structured and a.helper_gpu is not None and
                              (a.history or a.max_runs >= 3 and a.max_runs != 6)):
        p.error("--learn-split needs a --session or --workflow plan/trial, helper GPU and 3–5 or 7+ runs "
                "(2 or 6 with --history)")
    if a.learn_split:
        names = [*(a.candidate or ()), *a.policy.get("profiles", service.HELPERS)]
        a.split_source = next((name for name in names if name in service.HELPERS), None)
        if not a.split_source:
            p.error("--learn-split requires prefill-helper or prefill-aligned in policy profiles")
    if a.action == "describe":
        if not a.v2:
            return a
        if a.seconds is None:
            a.seconds = 30
    if any(x is None for x in (a.ae, a.weights, a.seconds, a.gpu, a.vram_mib, a.ram_mib, a.cores)):
        p.error("supply --ae --weights --gpu --vram-mib --ram-mib --cores --seconds")
    if (min(a.gpu, a.reserve_mib, a.pinned_mib) < 0 or min(a.vram_mib, a.ram_mib, a.cores,
            a.context, a.max_tokens, a.seconds) < 1 or not 2 <= a.max_runs <= 16):
        p.error("invalid resource budget")
    if a.max_tokens >= a.context or (planning and a.max_tokens < 2):
        p.error("reserve room for the prompt and at least two tokens for timing")
    if a.case and len(a.case) != 3:
        p.error("specify --case three times")
    allowed = service.profiles(a) if a.service else PROFILES
    if a.candidate and not set(a.candidate).issubset(allowed):
        p.error("unknown candidate for this mode; check describe")
    if a.service:
        if a.action == "run":
            p.error("use ae serve --bunny-state DIR to run a service profile")
        if not 1 <= a.parallel <= 8 or a.kv_pool_tokens < 0:
            p.error("expected 1..8 lanes and a non-negative KV budget")
        if structured and a.max_tokens < max(service.workflow.LIMIT.values()):
            p.error("--workflow and --session require --max-tokens 1792 or more")
        if not structured and planning and not a.case and a.context < 4096 + 2*a.max_tokens:
            p.error("allow 4096 input tokens and both answers or supply three --case files")
    elif (a.parallel, a.kv_pool_tokens) != (1, 0):
        p.error("parallel and shared KV settings require --service")
    if a.action == "run" and not a.prompt_file:
        p.error("run requires --prompt-file")
    if a.action in ("activate", "rollback") and a.expect is None:
        p.error("supply --expect <revision>")
    return a


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = arguments()
    try:
        if args.action in ("describe", "report"):
            result = execute(args)
        else:
            with exclusive(args.state):
                result = execute(args)
        if result is not None:
            print(encode(result))
            if result.get("aborted"):
                raise SystemExit(1)
    except (OSError, RuntimeError, ValueError, BudgetEnd, subprocess.CalledProcessError) as error:
        print(encode({"error": str(error)}), file=sys.stderr)
        raise SystemExit(2)
