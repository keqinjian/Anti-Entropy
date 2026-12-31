"""Project Bunny 19C. Natural dialogues and mixed HTTP workflows on an isolated local service."""
from contextlib import ExitStack, nullcontext, redirect_stdout
import http.client
import json
import math
import secrets
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

if __package__:
    from . import bunny_recipe, session_bench, workflow_bench as workflow
    from .local_service import launch
    from .verification_work import verification_work
else:
    import bunny_recipe
    import session_bench
    import workflow_bench as workflow
    from local_service import launch
    from verification_work import verification_work


# Recipes and admission live in the C++ service. These labels can't carry flags.
PROFILES = ("default", "wide", "wide-cache", "compact", "no-draft")
PRIMARY_ONLY = ("primary", "primary-cache")
HELPERS = ("prefill-helper", "prefill-aligned")
CODECS = ("codec-residency", "codec-representation", "codec-joint")
REGISTERED = (*PROFILES, *PRIMARY_ONLY, *HELPERS, *CODECS)


def profiles(a):
    if getattr(a, "helper_gpu", None) is None:
        return (*PROFILES, *CODECS) if getattr(a, "parallel", 1) == 1 else PROFILES
    return ("default", *PRIMARY_ONLY, *HELPERS, *PROFILES[1:])


def resolve(name, plan):
    """Encode the baseline window and projection cache in a self-contained native recipe."""
    if name != "prefill-aligned":
        return name
    window = plan["prefill_window"]
    suffix = "" if window == 1024 else f"-{window}"
    return name + suffix + ("-cache" if plan["projection_cache_bytes"] else "")


def split_name(name, layers):
    return f"{name}-split-{layers}" if name.startswith("prefill-aligned") else f"prefill-helper-{layers}"


def aligned(base, candidate):
    keys = ("prefill_window", "prefill_slice", "sgemm", "matmul", "mtp_max", "adaptive_mtp",
            "lookup_max", "batch_decode", "batch_verify")
    return (all(base[k] == candidate[k] for k in keys) and
            base.get("mtp_cost", False) == candidate.get("mtp_cost", False) and
            bool(base["projection_cache_bytes"]) == bool(candidate["projection_cache_bytes"]))


def codec_applied(plan, mode):
    """In Qwen's automatic streaming layout only promoted layers are resident."""
    if (plan.get("codec_policy") != mode or not plan.get("expert_cache_slots")
            or plan.get("codec_decision", "").startswith("unchanged:")):
        return False
    if mode == "representation":
        return bool(plan.get("projection_cache_bytes"))
    # Joint also packs each newly resident Q6_K layer into Q6x4, even when
    # there is no room for an additional projection panel.
    return bool(plan.get("resident_expert_layers"))


def check_recipe(plan, args):
    """The owner chooses the numerical contract. Even a registered recipe cannot change it."""
    grant = plan["bunny"]
    actions = plan.get("bunny_recipe")
    ahead = getattr(args, "flash_ahead", False)
    if grant.get("flash_ahead", False) is not ahead or plan.get("flash_ahead", False) is not ahead:
        raise RuntimeError("Flash ahead differs from the requested deployment")
    if getattr(args, "wide_cache", False) and (plan.get("model_id") != "qwen4-35b-a3b"
            or plan.get("prefill_window") != 4096 or not plan.get("sgemm") or not plan.get("projection_cache_bytes")):
        raise RuntimeError("Qwen4 wide cache was not applied")
    if (grant.get("format") != "bunny-service-v2" or grant.get("requested_matmul") != args.matmul or
            grant.get("matmul") != plan.get("matmul") or grant.get("model_id") != plan.get("model_id") or
            not isinstance(plan.get("bunny_capabilities"), dict) or not isinstance(actions, dict) or
            bunny_recipe.name(actions) != plan.get("bunny_profile")):
        raise RuntimeError("native recipe or numerical contract differs from the request")
    requested = getattr(args, "kv_format", "f32")
    offered = plan["bunny_capabilities"].get("kv", ())
    chosen = actions.get("kv", "f32")
    if (grant.get("requested_kv_format", "f32") != requested or set(offered) - {"f32", requested}
            or (requested != "f32" and requested not in offered) or (chosen != "f32" and chosen not in offered)):
        raise RuntimeError("Bunny KV policy differs from the operator grant")
    physical = plan.get("kv_format", "f32" if requested == "f32" else None)
    if (physical not in ("f32", "f16", "mixed", "i8", "prefix8")
            or chosen == "f32" and (physical != "f32" or plan.get("kv_fp16_layers") or plan.get("kv_i8_layers"))
            or chosen == "fit" and (physical not in ("f32", "f16", "mixed") or plan.get("kv_i8_layers"))
            or chosen == "prefix8" and physical != "prefix8"):
        raise RuntimeError("Bunny KV storage differs from the selected recipe")
    if (args.session or args.workflow) and plan["model_id"].startswith("ternary-bonsai"):
        raise RuntimeError("Bonsai does not support tool tasks; use --service without --session or --workflow")
    if args.matmul == "boost" and not plan.get("boost_matmul"):
        raise RuntimeError("native boost is unavailable")
    return plan["boost_matmul"] if args.matmul == "boost" else "strict"


def card_identity(card):
    """Keep physical identity separate from CUDA ordinals and transient free memory."""
    return {k: card[k] for k in ("pci", "name", "sm", "sms", "vram_bytes", "uuid")
            if card.get(k) is not None}


def same_card(expected, observed):
    # Older probes can omit optional fields. PCI must always match.
    return expected["pci"] == observed.get("pci") and all(
        observed.get(key) in (None, value) for key, value in card_identity(expected).items())


def check_placement(plan, scope):
    """Validate both authorized devices even if the native plan uses just the first."""
    name = plan.get("bunny_profile", "")
    grant = plan.get("bunny", {})
    dual = "helper" in scope
    if ("helper" in grant) != dual or (name in PRIMARY_ONLY and not dual):
        raise RuntimeError("service GPU set differs from the approved budget")
    if name in CODECS:
        if dual or plan["parallel"] != 1 or not codec_applied(plan, name.removeprefix("codec-")):
            raise RuntimeError("codec profile not applied: " + plan.get("codec_decision", "unsupported build"))
    limits = scope["limits"]
    if (any(grant[k] != limits[k] for k in ("cores", "max_tokens")) or
            any(grant[k] != limits[k + "_mib"] << 20 for k in ("ram", "pinned", "reserve"))):
        raise RuntimeError("service resource grant changed")
    devices = [(scope["device"], grant, limits["vram_mib"])]
    if dual:
        devices.append((scope["helper"], grant["helper"], limits["helper_vram_mib"]))
    for device, binding, mib in devices:
        if not same_card(device, dict(binding, vram_bytes=binding.get("bytes"))) or binding.get("vram") != mib << 20:
            raise RuntimeError("service GPU identity or VRAM cap changed")
    stages = plan["stages"]
    helper = plan.get("prefill_helper")
    derived = name.startswith("prefill-helper-")
    same_window = name.startswith("prefill-aligned")
    if bool(helper) != (name == "prefill-helper" or derived or same_window):
        raise RuntimeError("service plan and requested prefill helper differ")
    if helper:
        if not dual or helper["gpu"] != 1 or not 2 <= helper["layers"] < 40:
            raise RuntimeError("invalid accelerated prefix")
        window = 2048 if derived or plan["parallel"] > 1 else 4096
        if same_window:
            window = plan["prefill_window"]
            recipe = resolve("prefill-aligned", plan)
            if name not in (recipe, split_name(recipe, helper["layers"])):
                raise RuntimeError("aligned prefill recipe changed")
        if plan["prefill_window"] != window or helper["minimum_tokens"] != 4 * window:
            raise RuntimeError("unexpected prefill helper window")
        if derived and name != f"prefill-helper-{helper['layers']}":
            raise RuntimeError("derived prefix differs from trial plan")
        stages = [*stages, helper]
    expected = [0, 1] if dual and name not in PRIMARY_ONLY else [0]
    if (sorted(s["gpu"] for s in stages) != expected or
            any(not 0 < s["bytes"] <= devices[s["gpu"]][2] << 20 for s in stages) or
            sum(s["bytes"] for s in stages) != plan["vram_bytes"]):
        raise RuntimeError("service stages outside per-GPU budget")


def examples(capacity):
    """Different real source files for selection and each holdout. No private traces."""
    here = Path(__file__).parent
    size = min(22000, 2 * (capacity - 512))
    works = (("throughput_service", "long_lanes", "context_run", "首字和端到端计时"),
             ("compare_engines", "compare_strata", "challenge_diff", "同精度、同工作量的对照"),
             ("replay_clients", "replay_service", "replay_lifecycle", "错误恢复和重复提交"))

    def source(name):
        return f"\n\n=== {name}.py ===\n" + (here / f"{name}.py").read_text(encoding="utf8")

    for main, extra, added, topic in works:
        prefix = "请审查下面的工程代码节选，重点检查" + topic + "。用约 100 字引用函数名说明风险和修复依据。"
        follow = "这是新增资料。请结合上文指出最重要的一处改进，用约 100 字给出最小修改和可复现的验证步骤。"
        yield json.dumps([prefix + (source(main) + source(extra))[:size],
                          follow + source(added)[:min(3500, size//4)]], ensure_ascii=False)


# The install tree contains tools but no engine sources. Give the same three
# independent documents to a source checkout, an unpacked archive and an install.
SESSION_SOURCES = {
    "tools-service-v1": ("local_service", "overlap_service", "throughput_service", "verify_service",
                         "session_overlap", "workflow_bench", "session_bench", "deadline_bench",
                         "flash_service", "quality_gate", "prefill_workloads"),
    "tools-studio-v1": ("studio_server", "studio_runtime", "studio_bunny", "studio_evidence",
                        "studio_presets", "replay_clients", "replay_service", "replay_lifecycle",
                        "compare_engines", "compare_strata", "long_lanes"),
    "tools-tuning-v1": ("bunny", "bunny_service", "bunny_policy", "bunny_search", "bunny_recipe",
                        "bunny_upgrade", "bunny_model", "bunny_transfer", "bunny_cost", "bunny_validation",
                        "bunny_placement", "bunny_economy", "bunny_usage"),
}


def session_excerpt(names, extra):
    remaining = 240000 if extra else 96000
    chunks = []
    for name in names:
        path = f"tools/{name}.py"
        chunks.append((f"=== {path} ===\n" + workflow.source(path, None) + "\n")[:remaining])
        remaining -= len(chunks[-1])
        if not remaining:
            break
    return "".join(chunks)


def checkout_revision(revision):
    """Resolve an explicit historical request before opening the engine."""
    root = workflow.HERE.parent
    if not (root / ".git").exists():
        raise ValueError("--source-rev requires a Git checkout here; omit it for bundled tasks or use --case three times")
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"],
            cwd=root, stderr=subprocess.PIPE, text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        raise ValueError("Git or the requested --source-rev is unavailable; omit it for bundled tasks") from None


def workflow_cases(a):
    """Freeze all fixtures before starting the first arm. Never persist supplied source."""
    revision = a.source_rev
    material = [None] * 3
    if a.case:
        material = [p.read_text(encoding="utf-8-sig") for p in a.case]
        if any(not t.strip() for t in material) or len(set(material)) != 3:
            raise ValueError("expected three distinct nonempty sources")
    single = getattr(a, "session", False)
    seeds = (47, 53, 61) if single and a.extra else (19, 23, 37)
    corpora = None
    if single and revision:
        corpora = session_bench.CORPORA
        material = [session_bench.material(revision, a.extra, corpus) for corpus in corpora]
    elif single and not a.case:
        corpora = list(SESSION_SOURCES)
        material = [session_excerpt(names, a.extra) for names in SESSION_SOURCES.values()]
    cases = [workflow.fixtures(seed, revision, material=text) for seed, text in zip(seeds, material)]
    if single:
        # Keep scenario IDs identical to session_bench.py, including the audit answers.
        cases = [(c, dict(small=session_bench.audit_rows(seed+101, 11),
                          medium=session_bench.audit_rows(seed+202, 134))) for seed, c in zip(seeds, cases)]
        ids = [workflow.digest([c, checks, workflow.TOOL, workflow.PATCH, workflow.LIMIT,
                                workflow.TOOL_MS, workflow.FOLLOW_MS]) for c, checks in cases]
    else:
        ids = [workflow.digest([c, workflow.PATCH, workflow.TOOL, workflow.LIMIT, workflow.ARRIVALS,
                                workflow.TOOL_MS, workflow.FOLLOW_MS]) for c in cases]
    return cases, dict(source_rev=revision, seeds=list(seeds), scenarios=ids, corpora=corpora)


class Incomplete(RuntimeError):
    """Diagnostic safe to publish without the prompt, answer or auth headers."""

    def __init__(self, message, *, evidence=None):
        super().__init__(message)
        self.evidence = evidence


TRAFFIC = ("expert_h2d_bytes", "expert_prefill_bytes", "kv_evicted_tokens", "joint_batches",
           "joint_proposed", "joint_accepted", "proposed", "accepted", "replayed",
           "lookup_proposed", "lookup_accepted", "drafted", "verified_batches", "verified_rows",
           "cpu_picks", "cpu_gate_batches", "cpu_gate_late", "expert_cpu_prefill",
           "expert_cpu_rows", "expert_cpu_single", "expert_cpu_wire_bytes", "expert_host_hit_bytes", "packed_prefill_tokens",
           "coalesced_tokens", "pipelined_tokens", "queue_ms", "scheduler_ms",
           "handoff_bytes", "handoff_ms", "prefix_stage_ms", "suffix_stage_ms")


def counters(engine):
    return {k: engine[k] for k in TRAFFIC if k in engine}


def activity(engines):
    """Count only metrics available for every request. Missing values are not zeros."""
    return {k: sum(row[k] for row in engines) for k in TRAFFIC if all(k in row for row in engines)}


def _prefill_trace(row):
    """Private per-turn counters. Stage intervals overlap each other and PLE reads."""
    trace = {"new_tokens": row["input_tokens"] - row["cached_tokens"]}
    for k in ("prefill_step", "handoff_wire_bytes", "ple_rows", "ple_hits", "ple_read_ms", "flash_iq_down_rows"):
        if type(row.get(k)) in (int, float) and math.isfinite(row[k]):
            trace[k] = row[k]
    stages = row.get("prefill_stage_ms")
    if isinstance(stages, list) and all(type(v) in (int, float) and math.isfinite(v) for v in stages):
        trace["prefill_stage_ms"] = stages
    chunks = row.get("prefill_chunks")
    if isinstance(chunks, list) and all(isinstance(c, list) and len(c) == 2
                                        and all(type(n) is int for n in c) for c in chunks):
        trace["prefill_chunks"] = chunks  # (rows, repetitions), not the allocation limit
    for k, paths in (("prefill_expert_rows", ("fp32", "f16", "i8", "i8x2", "i8x3", "i8x4", "flash_iq")),
                     ("prefill_dense_rows", ("fp32", "f16", "f16x2", "q8_digits", "q8_block32"))):
        counts = row.get(k)
        if isinstance(counts, dict):
            trace[k] = {p: counts[p] for p in paths if type(counts.get(p)) is int}
    return trace


def read_turn(client, history, limit, name, *, trace=False):
    body = dict(messages=history, stream=True, max_tokens=limit, reasoning_effort="off",
                stream_options={"include_usage": True})
    # Bonsai otherwise drops the generation-only framing at the next user
    # turn. Preserve the actual token prefix, including empty thought tags.
    if getattr(client, "model", "").startswith("ternary-bonsai"):
        body["chat_template_kwargs"] = {"preserve_thinking": True}
    result, answer = workflow.capture(client, time.perf_counter(), name, body)
    usage = result.get("usage") or {}
    finish = result.get("finish")
    counts = dict(input_tokens=usage.get("prompt_tokens"),
                  cached_tokens=usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                  output_tokens=usage.get("completion_tokens"))
    turn = {k: v if isinstance(v, int) else None for k, v in counts.items()}
    turn["reason"] = finish if finish in ("length", "stop", "cancelled", "error", "tool_calls") else None

    def fail(why):
        detail = f" ({turn['reason']}, {turn['output_tokens']} tokens)" if turn["reason"] else ""
        if why == "context_length_exceeded":
            detail = "，请扩大单路上下文，给追问和输出上限留出空间。"
        raise Incomplete(f"{name}: {why}{detail}", evidence={"turns": [turn], "failures": {name: why}})

    if "error" in result:
        code = result["error"]
        http_status = isinstance(code, str) and len(code) == 8 and code.startswith("HTTP_") and code[5:].isdigit()
        public = ("context_length_exceeded", "crossed_streams", "EOFError", "TimeoutError")
        fail(code if http_status or code in public else "stream_error")
    visible = result["first_ms"] is not None and answer["content"].strip()
    if not visible and not result.get("id"):
        fail("no_visible_output")
    try:
        row = client.call("requests")["recent"][0]
    except (http.client.HTTPException, OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError):
        fail("ledger_unavailable")
    mismatch = [k for k, v in turn.items() if v is None or row.get(k) != v]
    if not result.get("id") or row.get("id") != result["id"]:
        mismatch.append("id")
    for key in ("max_tokens", "reasoning_effort"):
        if key in row and row[key] != body[key]:
            mismatch.append(key)
    if mismatch:
        turn["mismatch"] = mismatch
        fail("ledger_mismatch")
    if trace:
        turn.update(_prefill_trace(row))
    for k in ("decode_ms", "prefill_tps", "model_first_ms", "prompt_ms", "shared_prefix_tokens",
              "history_common_tokens", "history_gap_tokens", "history_recomputed", "history_repair_ms"):
        if isinstance(row.get(k), (float, int)) and math.isfinite(row[k]):
            turn[k] = row[k]
    for key in ("draft_confidence", "draft_cost", "flash_ahead"):
        if key in row:
            turn[key] = row[key]
    turn.update(counters(row), first_ms=result["first_ms"], total_ms=result["total_ms"],
                max_gap_ms=result["max_gap_ms"], answer=result["output_sha256"])
    if "expert_demand_bytes" in row:
        turn["expert_demand_bytes"] = row["expert_demand_bytes"]
    if not visible:
        fail("no_visible_output")
    if (finish not in ("length", "stop") or not 2 <= row["output_tokens"] <= limit or
            (finish == "length" and row["output_tokens"] != limit) or
            not all(turn.get(k, 0) > 0 for k in ("model_first_ms", "prompt_ms", "decode_ms", "prefill_tps",
                                                "first_ms", "total_ms"))):
        fail("incomplete_timing")
    history.append(answer)
    return turn


def history_tokens(fresh):
    # The final sampled ID was not committed to KV.
    return fresh["input_tokens"] + fresh["output_tokens"] - 1


def history_check(fresh, delta):
    previous = history_tokens(fresh)
    # Older engines may omit the common count. Zero also means unmeasured.
    common = delta.get("history_common_tokens") or None
    hit = delta["cached_tokens"]
    return dict(previous_tokens=previous, common_tokens=common, cached_tokens=hit,
                reusable_missed_tokens=max(0, min(previous, common)-hit) if common else None,
                gap_tokens=delta.get("history_gap_tokens") if common else None,
                outside_common_tokens=max(0, previous-common) if common else None,
                shortfall_tokens=max(0, previous-hit))


def summarize(turns):
    fresh, delta = turns
    failures = {}
    if fresh["cached_tokens"]:
        failures["fresh_cache"] = "unexpected_hit"
    if delta["cached_tokens"] < history_tokens(fresh):
        failures["follow_cache"] = "missing_history"
    if delta["cached_tokens"] >= delta["input_tokens"]:
        failures["follow_cache"] = "no_uncached_input"
    if failures:
        raise Incomplete("expected a fresh prompt and a cached follow-up", evidence={"failures": failures})
    count = sum(t["output_tokens"] for t in turns)
    return dict(sampled_tokens=count, finish=[t["reason"] for t in turns],
                decode_tps=1000*(count-2)/sum(t["decode_ms"] for t in turns),
                ttft_ms=fresh["first_ms"], prefill_tps=delta["prefill_tps"],
                fresh_prefill_tps=fresh["prefill_tps"], follow_ms=delta["first_ms"],
                total_ms=sum(t["total_ms"] for t in turns))


def dialogue(client, case, limit):
    # The warmup touches no test inputs. It is not part of the two-turn score.
    start = time.perf_counter()
    client.call("chat/completions", {"messages": [workflow.user("只回答 OK。")],
                                     "max_tokens": min(8, limit), "reasoning_effort": "off"})
    warmup_ms = 1000 * (time.perf_counter() - start)
    history, turns = [], []
    row = dict(input=workflow.digest(case), turns=turns, warmup_ms=warmup_ms)
    try:
        for phase, text in zip(("fresh", "follow"), case):
            history.append(workflow.user(text))
            turns.append(read_turn(client, history, limit, phase, trace=True))
        signature = [[t[k] for k in ("input_tokens", "output_tokens", "reason", "answer")] for t in turns]
        row.update(output=workflow.digest(signature), activity=activity(turns))
        row["stats"] = summarize(turns)
        row["history"] = history_check(*turns)
        return row
    except Incomplete as error:
        if not error.evidence:
            raise
        turns.extend(error.evidence.get("turns", []))
        if len(turns) == 2 and "answer" in turns[1]:
            row["history"] = history_check(*turns)
        counts = [t["output_tokens"] for t in turns]
        row["stats"] = dict(sampled_tokens=sum(counts) if None not in counts else None,
                            finish=[t["reason"] for t in turns])
        row["failures"] = issues(row) | error.evidence["failures"]
        error.evidence = row
        raise


def read_case(text):
    case = json.loads(text)
    if not isinstance(case, list) or len(case) != 2 or not all(isinstance(t, str) and t.strip() for t in case):
        raise ValueError("expected two nonempty user messages as a JSON array")
    return case


def workflow_row(case, report):
    # All six requests belong to the timed job. No unaccounted warmup request.
    summary, requests = report["summary"], report["requests"]
    inputs, outputs, failures = workflow.graded_requests(requests, summary)
    steps = {}
    previous = 0
    review = requests.get("review", {})
    seen = set()
    for name in workflow.LIMIT:
        row = requests.get(name)
        if not row or "engine" not in row:
            failures.setdefault(name, "missing_ledger" if row else "skipped")
            continue
        eng = row["engine"]
        if (not row.get("id") or row["id"] != eng["id"] or row["id"] in seen or
                eng["max_tokens"] != workflow.LIMIT[name]):
            failures[name] = "ledger_mismatch"
        seen.add(row.get("id"))
        if row["finish"] != ("tool_calls" if name == "inspect" else "stop"):
            failures.setdefault(name, "unexpected_finish")
        hit, total = eng["cached_tokens"], eng["input_tokens"]
        step = steps[name] = dict(**counters(eng), cached_tokens=hit, new_tokens=total-hit,
                                  output_tokens=eng["output_tokens"], finish=row["finish"],
                                  input=row["input_sha256"], output=row["output_sha256"],
                                  start_ms=row["start_ms"], first_ms=row["first_ms"], total_ms=row["total_ms"],
                                  prompt_ms=eng["prompt_ms"], decode_ms=eng["decode_ms"])
        if name in workflow.ARRIVALS:
            if review:
                overlap = min(row["end_ms"], review["end_ms"]) - max(row["start_ms"], review["start_ms"])
                step["review_overlap_ms"] = round(max(0, overlap), 2)
        else:
            step["cache_shortfall"] = max(0, previous - hit)
            if name == "inspect" and hit:
                failures["cold"] = "unexpected_cache_hit"
            elif name != "inspect" and (not hit or step["cache_shortfall"] > 1):
                failures[name + "_cache"] = "missing_history"
            previous = total + eng["output_tokens"]
        if (not 0 <= hit < total or not 0 < eng["output_tokens"] <= workflow.LIMIT[name]
                or not step["prompt_ms"] or not step["first_ms"]):
            failures.setdefault(name, "incomplete_timing")
    totals = {k: sum(t[k] for t in steps.values()) for k in ("cached_tokens", "new_tokens", "output_tokens")}
    if (totals["cached_tokens"] != summary["cached_tokens"] or totals["new_tokens"] != summary["evaluated_tokens"]
            or totals["output_tokens"] != summary["output_tokens"] or requests.keys() - workflow.LIMIT.keys()):
        failures["ledger"] = "not_reconciled"
    if summary["peak_inflight"] < 2 or not any(t.get("review_overlap_ms") for t in steps.values()):
        failures["overlap"] = "missing"
    if not summary["review_pp"] or not summary["review_decode"]:
        failures.setdefault("review", "incomplete_timing")
    if not summary["complete"]:
        failures.update(dict.fromkeys(summary["skipped"], "skipped"))
    helper = report.get("plan", {}).get("prefill_helper")
    if helper:
        # A busy helper can decline a cold read. Attribute only actual transfers.
        eligible = [n for n, t in steps.items() if not t["cached_tokens"]
                    and t["new_tokens"] >= helper["minimum_tokens"]]
        relayed = [n for n, t in steps.items() if t.get("handoff_bytes")]
        summary = {**summary, "helper": dict(eligible=eligible, relayed=relayed)}
    stats = dict(sampled_tokens=summary["output_tokens"], finish={n: x[1] for n, x in outputs.items()},
                 total_ms=summary["workflow_ms"], throughput=None if failures else summary["total_tps"],
                 ttft_ms=summary["review_first_ms"], decode_tps=summary["review_decode"],
                 prefill_tps=summary["review_pp"])
    return dict(input=workflow.digest([case, inputs]), output=workflow.digest(outputs),
                stats=stats, workflow=dict(**summary, steps=steps), failures=failures)


def fresh_tokens(row):
    if "turns" in row:
        return row["turns"][0]["input_tokens"]
    if "session" in row:
        return row["session"]["steps"]["inspect"]["new_tokens"]
    # Only cold reads can use an auxiliary prefill stage.
    steps = row["workflow"]["steps"]
    return max(t["new_tokens"] for t in steps.values() if not t["cached_tokens"])


def issues(row):
    if row.get("failures"):
        return row["failures"]
    return {name: "truncated" for name, t in zip(("fresh", "follow"), row.get("turns", []))
            if t.get("reason") == "length"}


def balanced_prefix(row):
    """One proposal from a measured pipeline, using only the selection run."""
    name = row["profile"]
    same_window = name.startswith("prefill-aligned")
    if (name != "prefill-helper" and not same_window) or issues(row) or row.get("case", 0) != 0:
        return None
    plan = row["plan"]
    # A mixed run can offload the archive request as well as the initial read.
    steps = (row.get("session") or row["workflow"])["steps"]
    samples = [t for t in steps.values() if t.get("handoff_bytes") and not t.get("cached_tokens")]
    head = sum(t["prefix_stage_ms"] for t in samples)
    tail = sum(t["suffix_stage_ms"] for t in samples)
    if min(head, tail) <= 0:
        return None
    cut = plan["prefill_helper"]["layers"]
    # The suffix also prepares the draft's shifted state. Use the same
    # two-layer allowance as the placement planner for a resident MTP.
    work = plan["stages"][0]["end"] + (2 if plan["mtp_max"] else 0)
    a, b = head / cut, tail / (work - cut)
    # Balance a*x and b*(work-x). Aligned trials change only the split.
    layers = max(2, min(plan["stages"][0]["end"]-1, round(work*b/(a+b))))
    return dict(profile=split_name(name, layers), original=cut, layers=layers,
                window=plan["prefill_window"] if same_window else 2048, samples=len(samples),
                prefix_ms_per_layer=a, suffix_ms_per_layer=b)


def ratios(left, right):
    # Guard every latency even if the chosen objective only rewards throughput.
    a, b = left["stats"], right["stats"]
    values = {"complete": a["total_ms"] / b["total_ms"]}
    if "workflow" in left:
        values["throughput"] = b["throughput"] / a["throughput"]
        for key in ("inspect_ms", "task_ms", "archive_first_ms", "slowest_short_ms"):
            values[key] = left["workflow"][key] / right["workflow"][key]
    else:
        values.update(first_prefill=b["fresh_prefill_tps"] / a["fresh_prefill_tps"],
                      follow_ttft=a["follow_ms"] / b["follow_ms"])
        if "session" in left:
            values["first_text"] = a["text_ms"] / b["text_ms"]
    return values


class PairedServices(ExitStack):
    """One resident engine, two isolated accounts. Changing plans evicts the engine."""
    profile = None

    def acquire(self, args, session, profile, observer):
        if profile == self.profile:
            self.profile = None
            return self.client.with_token(self.guest), True
        self.close()
        self.guest = secrets.token_hex(24)
        env = dict(session.env, AE_CLIENT_KEYS=json.dumps({"second": self.guest}))
        self.client = self.enter_context(launch(args, env=env, deadline=session.end, observer=observer))
        self.profile = profile
        return self.client, False


def measure(session, profile, source):
    a = session.a
    mixed = getattr(a, "workflow", False)
    single = getattr(a, "session", False)
    if not (mixed or single):
        case = read_case(source.read_text(encoding="utf-8-sig"))
    args = SimpleNamespace(ae=a.ae, weights=a.weights, gpu=0, context=a.context,
                           options=[*session.options, "--bunny-trial", profile])
    started = time.monotonic()
    phase = "startup"
    observer = getattr(a, "observer", None)
    # The Studio worker shares its interpreter with the HTTP server.
    output = nullcontext() if observer else redirect_stdout(sys.stderr)
    try:
        with output, ExitStack() as stack:
            pair = getattr(session, "paired", None)
            if pair is not None:
                client, reused = pair.acquire(args, session, profile, observer)
            else:
                client = stack.enter_context(launch(args, env=session.env, deadline=session.end, observer=observer))
                reused = False
            phase = "plan"
            session.check_plan(client.plan)
            if client.plan.get("bunny_profile") != profile:
                raise Incomplete("native service did not select the requested profile")
            if single:
                phase = "session"
                requests, summary = session_bench.exercise(client, *source)
                row = session_bench.score(source, requests, summary)
            elif mixed:
                phase = "workflow"
                requests = workflow.exercise(client, source, solo=False)
                row = workflow_row(source, workflow.reconcile(client, requests))
            else:
                phase = "dialogue"
                row = dialogue(client, case, a.max_tokens)
            if single or mixed:
                ledgers = [r.get("engine", {}) for r in requests.values()]
                row["activity"] = activity(ledgers)
            else:
                ledgers = row["turns"]
            if work := verification_work(ledgers):
                row["verification"] = work
    except Incomplete as error:
        if error.evidence:
            error.evidence.update(profile=profile, plan=client.plan, startup_s=client.startup, reused=reused,
                                  seconds=time.monotonic()-started)
        raise
    except (http.client.HTTPException, OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as error:
        why = "timeout" if time.monotonic() >= session.end else type(error).__name__
        raise Incomplete(f"{phase}: {why}") from error
    return dict(**row, profile=profile, plan=client.plan, startup_s=client.startup, reused=reused,
                seconds=time.monotonic()-started)
