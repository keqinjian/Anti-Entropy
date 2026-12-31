"""Share coarse screening outcomes, never a runnable recipe or local approval."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean

if __package__:
    from . import bunny_service as service
else:
    import bunny_service as service


LEGACY = "bunny-prior-v1"
PREVIOUS = "bunny-prior-v2"
FORMAT = "bunny-prior-v3"
MAX_BYTES = 256 << 10
FAMILIES = {"qwen4-35b-a3b": "qwen4", "qwen3.8-flash-next-q8g": "flash",
            "ternary-bonsai-2-2b": "bonsai2", "ternary-bonsai-2.5-27b": "bonsai27"}
ARCH = ("pre80", "sm8x", "sm89", "sm9x+")
V1 = dict(family=FAMILIES.values(), math=("strict", "guarded", "staged"),
          goal=("balanced", "ttft", "prefill", "decode", "complete", "throughput"),
          workload=("http-followup-v2", "session-v1", "session-extra-v1", "workflow-v1"),
          pressure=("resident", "mapped", "ram", "disk"), lanes=("one", "few", "many"),
          gpu=ARCH, helper=(*ARCH, "none"), panels=("one", "few", "many", "unknown"))
BANDS = ("flops_per_byte", "bus_ratio", "map_ratio", "relative_compute", "relative_memory",
         "prefill_share", "acceptance", "upload_share")
V2 = dict(V1, draft=("native", "external"), first=("primary", "helper"),
          follow_panels=V1["panels"], **dict.fromkeys(BANDS, ("low", "mid", "high", "unknown")))
COUNTS = ("win", "tie", "loss")
EFFECTS = {k + "_effect": (*COUNTS, "unknown") for k in V1["goal"]}
FIELDS = dict(V2, deep_share=V2["acceptance"], **EFFECTS)
SCHEMAS = {LEGACY: V1, PREVIOUS: V2, FORMAT: FIELDS}
# This export vocabulary describes observations, not the engine's capability menu.
AXES = dict(window=("narrower", "wider"), slice=("smaller", "larger"), lookup=("less", "more"),
            split=("earlier", "later"), cache=("off", "auto"), sgemm=("off", "on"),
            batch=("off", "decode", "verify"), mtp=("0", "1", "2", "auto", "cost"),
            codec=("baseline", "residency", "representation", "joint", "phase", "adaptive", "mapped", "elastic"))


def _arch(sm):
    return "pre80" if sm < 80 else "sm8x" if sm < 89 else "sm89" if sm == 89 else "sm9x+"


def _size(n):
    return "one" if n <= 1 else "few" if n <= 4 else "many"


def _band(n, d, low=1/3, high=2/3):
    if n is None or not d:
        return "unknown"
    return "low" if n < low*d else "mid" if n < high*d else "high"


def _measurements(report, anchor):
    # Ratios survive changes of units and avoid exporting raw timings or rates.
    devices = report.get("calibration", ())
    gpu = devices[0] if devices else {}
    helper = devices[1] if len(devices) == 2 else {}
    memory, compute, copy = (gpu.get(k, 0) for k in ("device_gbps", "fp32_tflops", "copy_gbps"))
    turns = anchor.get("turns") or (anchor.get("session") or anchor.get("workflow", {})).get("steps", {}).values()
    prompt = sum(t.get("prompt_ms", 0) for t in turns)
    decode = sum(t.get("decode_ms", 0) for t in turns)
    activity = anchor.get("activity", {})
    issued = activity.get("proposed", 0) - activity.get("lookup_proposed", 0)
    hits = activity.get("accepted", 0) - activity.get("lookup_accepted", 0)
    costs = [c for turn in turns for c in turn.get("draft_cost", ())]
    # Compare ideal upload time to summed work. Transfers may overlap it.
    return dict(flops_per_byte=_band(1000*compute, memory, 24, 48),
                bus_ratio=_band(memory, copy, 48, 96),
                map_ratio=_band(gpu.get("mapped_gbps") or None, copy, .8, 1.25),
                relative_compute=_band(compute, helper.get("fp32_tflops"), .8, 1.25),
                relative_memory=_band(memory, helper.get("device_gbps"), .8, 1.25),
                prefill_share=_band(prompt, prompt + decode),
                acceptance=_band(hits, issued),
                deep_share=_band(sum(c["batches"] for c in costs if c["depth"] > 1),
                                 sum(c["batches"] for c in costs)),
                upload_share=_band(activity.get("expert_h2d_bytes"), copy*1e6*(prompt + decode)))


def _anchor(report):
    return next((r for r in report["runs"] if r["case"] == 0 and r["profile"] == "v2"), None)


def _context(report):
    base = report["baseline"]["profile"]
    if base != "v2" or report.get("policy", {}).keys() & {"tasks_per_load", "workflow_first_ms"}:
        return None
    scope, plan = report["scope"], report["plans"][base]
    family = FAMILIES.get(plan.get("model_id"))
    if scope.get("format") != "bunny-service-v2" or not family:
        return None
    anchor = _anchor(report)
    if not anchor or service.issues(anchor):
        return None
    n = service.fresh_tokens(anchor)
    turns = anchor.get("turns", ())
    added = turns[-1]["input_tokens"] - turns[-1].get("cached_tokens", 0) if len(turns) > 1 else 0
    window = plan["prefill_window"]
    # Backing files also exist on fully resident Flash deployments.
    pressure = ("mapped" if plan.get("mapped_expert_bytes") else
                "resident" if not plan.get("max_expert_h2d_per_step") else
                "disk" if plan.get("ssd_backing_bytes") else "ram")
    return dict(family=family, math=plan["matmul"], goal=report["goal"], workload=scope["workload"],
                pressure=pressure, lanes=_size(plan["parallel"]), gpu=_arch(scope["device"]["sm"]),
                helper=_arch(scope["helper"]["sm"]) if "helper" in scope else "none",
                first="helper" if plan.get("stages") and plan["stages"][0]["gpu"] else "primary",
                draft="external" if scope.get("flash_draft") else "native",
                panels=_size(n/window) if n else "unknown",
                follow_panels=_size(added/window) if added else "unknown",
                **_measurements(report, anchor))


def _action(base, plan):
    # An opt-in numerical choice never becomes a transferable tuning prior.
    if any(p.get("kv_format", "f32") != "f32" for p in (base, plan)):
        return {}
    if any(plan.get(k) != base.get(k) for k in ("matmul", "model_id", "parallel")):
        return {}
    # Compare directions relative to the owner's default. E.g. lookup=7 can
    # increase lookup depth, decrease it, or simply preserve the default.
    change = {}
    for key, value in plan.get("bunny_recipe", {}).items():
        if key in ("window", "slice", "lookup", "split"):
            if key == "split" and base["stages"][0]["gpu"] != 0:
                return {}  # Reordering devices is not a shift of the cut.
            start = (base["stages"][0]["end"] if key == "split" else
                     base["lookup_max" if key == "lookup" else "prefill_" + key])
            if value != start:
                lower, higher = AXES[key]
                change[key] = lower if value < start else higher
        elif key in AXES and value in AXES[key]:
            change[key] = value
        else:
            return {}
    return change


def _check(doc):
    if (not isinstance(doc, dict) or doc.keys() != {"format", "rows"} or not isinstance(doc["format"], str)
            or doc["format"] not in SCHEMAS
            or not isinstance(doc["rows"], list) or not doc["rows"]):
        raise ValueError(f"expected nonempty {FORMAT}")
    fields = SCHEMAS[doc["format"]]
    for row in doc["rows"]:
        if (not isinstance(row, dict) or row.keys() != fields.keys() | set(COUNTS) | {"action"}
                or any(row[k] not in options for k, options in fields.items())
                or any(type(row[k]) is not int or not 0 <= row[k] <= 100000 for k in COUNTS)
                or not any(row[k] for k in COUNTS)
                or not isinstance(row["action"], dict) or not row["action"]
                or any(v not in AXES.get(k, ()) for k, v in row["action"].items())):
            raise ValueError("invalid prior row")
    return doc


def load(path):
    with Path(path).open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("prior exceeds byte limit")
    try:
        return _check(json.loads(raw))
    except RecursionError:
        raise ValueError("nested prior") from None


def _vote(score, regression):
    return "loss" if regression or score < .97 else "win" if score >= 1.03 else "tie"


def _effects(pair):
    # The owner may optimize a different objective. Retain signs, never times.
    ratios = dict(pair.get("ratios", {}))
    metrics = ("ttft", "decode", "prefill")
    if all(k in ratios for k in metrics):
        ratios["balanced"] = geometric_mean(ratios[k] for k in metrics)
    return {goal + "_effect": _vote(ratios[goal], pair["regression"]) if goal in ratios else "unknown"
            for goal in V1["goal"]}


def summarize(reports, *, version=FORMAT):
    # Fold repeated inputs before binning noisy measurements. A run with and
    # without calibration still supplies one vote. Never serialize task IDs.
    samples = defaultdict(list)
    bands = (*BANDS, "deep_share") if version == FORMAT else BANDS
    for report in reports:
        if report.get("aborted") or not (context := _context(report)):
            continue
        if version == LEGACY and (context["draft"] != "native" or context["first"] != "primary"):
            continue
        task = _anchor(report).get("input") or report["scenario"]
        measured = {k: context.pop(k) for k in bands}
        context = {k: v for k, v in context.items() if k in SCHEMAS[version]}
        if version == FORMAT:
            # Re-scoring one conversation for a second objective is not a second vote.
            measured["goal"] = context.pop("goal")
        for name, pair in report["decision"]["screening"].items():
            if not pair["matched"] or pair.get("failures") or pair.get("inactive_mtp_cost"):
                continue
            action = _action(report["plans"]["v2"], report["plans"][name])
            if action:
                key = json.dumps(dict(context, action=action), sort_keys=True)
                outcome = _vote(pair["score"], pair["regression"])
                effects = _effects(pair) if version == FORMAT else {}
                samples[key, task].append(dict(measured, outcome=outcome, **effects))

    cells = defaultdict(lambda: dict.fromkeys(COUNTS, 0))
    for (key, _), group in samples.items():
        row = json.loads(key)
        if version == FORMAT:
            row["goal"] = min(r["goal"] for r in group)
        for k in sorted(SCHEMAS[version].keys() - row.keys()):
            values = {r[k] for r in group} - {"unknown"}
            fallback = "tie" if k in EFFECTS and values else "unknown"
            row[k] = values.pop() if len(values) == 1 else fallback
        outcomes = {r["outcome"] for r in group if r.get("goal", row["goal"]) == row["goal"]}
        cells[json.dumps(row, sort_keys=True)][outcomes.pop() if len(outcomes) == 1 else "tie"] += 1
    rows = [dict(json.loads(k), **counts) for k, counts in sorted(cells.items())]
    return _check(dict(format=version, rows=rows))


def _similarity(row, target, same_arch):
    if "flops_per_byte" not in row:  # v1
        return (1. if same_arch else .5) * (1. if row["panels"] == target["panels"] else .6)
    action = row["action"]
    # A full two-bin difference halves the weight. Missing data carries a
    # one-bin penalty. Only compare channels relevant to the action.
    axes = ["flops_per_byte", "prefill_share"]
    if "window" in action or "cache" in action:
        if target["goal"] != "prefill" or row["workload"] != "http-followup-v2":
            axes.append("panels")
        if target["goal"] != "ttft" and row["workload"] == "http-followup-v2":
            axes.append("follow_panels")
    if "mtp" in action:
        axes.append("acceptance")
        if "deep_share" in row:
            # Fixed two-token drafting changes a very different amount of work
            # when the baseline already drafts two almost all the time.
            if {row["deep_share"], target["deep_share"]} == {"low", "high"}:
                return 0.
            axes.append("deep_share")
    if row["pressure"] != "resident" or "codec" in action:
        axes.extend(("bus_ratio", "map_ratio", "upload_share"))
    if row["helper"] != "none":
        axes.extend(("relative_compute", "relative_memory"))
    distance = 0
    for k in axes:
        a, b = row[k], target[k]
        distance += 1 if "unknown" in (a, b) else abs(FIELDS[k].index(a) - FIELDS[k].index(b))
    calibrated = "unknown" not in (row["flops_per_byte"], target["flops_per_byte"])
    arch = 1. if same_arch else .8 if calibrated else .5
    return arch * 2**(-distance/2)


def _votes(row, goal):
    effect = row.get(goal + "_effect", "unknown")
    if effect == "unknown":
        if row["goal"] != goal:
            return None
        return row["win"], row["loss"]
    # Avoid crediting a decode-only switch for prompt timing jitter and vice versa.
    axes = row["action"].keys()
    if (goal in ("ttft", "prefill") and axes <= {"mtp", "lookup"} or
            goal == "decode" and row["pressure"] == "resident" and axes <= {"cache", "window", "slice"}):
        return None
    n = sum(row[k] for k in COUNTS)
    return (n if effect == "win" else 0, n if effect == "loss" else 0)


def hints(report, knowledge):
    """Only nudge locally admitted challengers. Never use current holdouts."""
    if not knowledge or not (target := _context(report)):
        return {}
    scores = {}
    for name, plan in report["plans"].items():
        action = _action(report["plans"]["v2"], plan)
        if not action:
            continue
        closest = (0., False)
        wins = losses = 0.
        support = 0
        for row in knowledge["rows"]:
            if (row["action"] != action or (row["helper"] == "none") != (target["helper"] == "none")
                    or row.get("draft", "native") != target["draft"] or row.get("first", "primary") != target["first"]
                    or any(row[k] != target[k] for k in ("family", "workload", "math", "pressure", "lanes"))):
                continue
            votes = _votes(row, target["goal"])
            if votes is None:
                continue
            arch = row["gpu"] == target["gpu"] and row["helper"] == target["helper"]
            weight = _similarity(row, target, arch)
            if not weight:
                continue
            support += sum(row[k] for k in COUNTS)
            closest = max(closest, (weight, arch))
            wins += weight * votes[0]
            losses += weight * votes[1]
        if support:
            strength, same_arch = closest
            balance = wins - losses
            if knowledge["format"] == FORMAT and wins and losses:
                balance *= abs(balance) / (wins + losses)
            scores[name] = dict(bias=round(balance/(support + 2), 4), support=support,
                                match="exact" if strength == 1 else "adjacent" if same_arch else "cross_arch")
    return scores


def _reports(paths):
    # Lazy import so reading a prior never depends on the trial controller.
    if __package__:
        from . import bunny
    else:
        import bunny
    for path in paths:
        for file in path.glob("*.json") if path.is_dir() else [path]:
            if len(file.stem) != 64 or set(file.stem) - set("0123456789abcdef"):
                if path.is_dir():
                    continue
                raise ValueError("supply a complete trial named by its digest")
            report = json.loads(file.read_bytes())
            if bunny.digest(report) != file.stem:
                raise ValueError("trial digest mismatch")
            if report.get("scope", {}).get("format") == "bunny-service-v2":
                yield report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["export"])
    p.add_argument("sources", type=Path, nargs="+", help="v2 trial files or state directories")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--format", choices=SCHEMAS, default=FORMAT, help="select an older reader when needed")
    args = p.parse_args()
    try:
        result = summarize(_reports(args.sources), version=args.format)
        blob = json.dumps(result, separators=(",", ":")).encode()
        if len(blob) > MAX_BYTES:
            raise ValueError("select fewer trials")
        with args.out.open("xb") as f:
            f.write(blob)
        print(json.dumps({"format": result["format"], "groups": len(result["rows"])}))
    except (ValueError, OSError, KeyError) as e:
        p.error(str(e))
