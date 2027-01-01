"""Qwen4 single-card recommendation audit. Only 'run' touches a local engine."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import secrets
from statistics import median
from tempfile import TemporaryDirectory

if __package__:
    from . import compare_preview as view, local_service, preview_bench as bench, studio_runtime as native
    from .studio_bunny import check_codec
else:
    import compare_preview as view, local_service, preview_bench as bench, studio_runtime as native
    from studio_bunny import check_codec


FORMAT = "ae.field.qwen.v1"
HOST = ("cores", "ram_mib", "pinned_mib", "reserve_mib")
PRIMARY = ("fast", "balanced")
ENGINES = ("strict", "boost", "llama", "strata", "maya")
WORKSPACES = ("projection_cache_bytes", "hc_verify_bytes", "winner_bytes")


def action(app, name, config):
    app.submit(dict(action=name, config=config))
    app.worker.join()
    if app.task["status"] != "done":
        raise RuntimeError(f"{name} failed: {app.task['message']}")
    return app.task["result"]


def challenger(config, mode, plan):
    """Retain precision and grants. Drop switches tied to the old layout."""
    if mode == "none":
        return
    if mode == "auto":
        mode = "baseline" if config["codec_policy"] != "baseline" else ("mtp0" if plan["mtp_max"] else "mtp2")
    opts = config["inference"].copy()
    if mode == "baseline":
        if config["codec_policy"] == "baseline":
            return
        opts.pop("cpu_experts", None)
        return mode, dict(config, codec_policy="baseline", inference=opts)
    depth = int(mode[-1])
    if plan["mtp_max"] == depth and not plan.get("adaptive_mtp"):
        return
    opts.update(model_id=native.QWEN, mtp=str(depth))
    if not depth and not opts.get("lookup"):
        opts.pop("batch_verify", None)
    return mode, dict(config, inference=opts)


def recommended(offers):
    for kind in PRIMARY:
        if row := next((r for r in offers if r["kind"] == kind and r["ok"]), None):
            return row
    raise ValueError("Studio found no runnable fast or balanced recipe within this budget")


def inspect_plan(config, plan, devices, variant):
    if plan["model_id"] != native.QWEN:
        raise ValueError("expected Qwen4 35B A3B")
    if plan.get("variant", "q6_k_xl") != variant:
        raise ValueError("engine and GGUF quantization differ")
    native.check_inference(config, plan, devices)
    check_codec(plan, config["codec_policy"])
    grant, = config["gpus"]
    stage, = plan["stages"]
    if (stage["gpu"] != grant["gpu"] or not 0 < plan["vram_bytes"] <= grant["vram_mib"] << 20
            or plan.get("peak_pinned_bytes", 0) > config["pinned_mib"] << 20):
        raise ValueError("engine allocation differs from selected device or exceeds its budget")


def measure(app, config, ceiling, kind, meta, case):
    config = native.configuration(config, app.host, app.devices)
    grant, = config["gpus"]
    cap, = ceiling["gpus"]
    if (grant["gpu"] != cap["gpu"] or grant["vram_mib"] > cap["vram_mib"]
            or any(config[k] > ceiling[k] for k in ("cores", "ram_mib", "pinned_mib"))
            or any(config[k] != ceiling[k] for k in ("reserve_mib", "parallel", "context", "max_tokens", "port"))):
        raise ValueError("configuration outside the authorized limits")
    command = native.serve_args(app.ae, config, model_id=native.QWEN)
    # Studio already previewed the original offer. Check the control before loading it.
    if kind not in PRIMARY:
        try:
            inspect_plan(config, native.preview(command), app.devices, meta["variant"])
        except native.Error as err:
            # A control can be infeasible even when the primary fits. Never
            # swallow a host fault or an error after the engine has started.
            issue = native.explain(err)
            if issue.code not in ("budget_shortfall", "unsupported_matmul", "codec_inactive"):
                raise
            print(f'{kind} skipped: {issue.code}', flush=True)
            return
    print(f'{kind} {grant["vram_mib"]} MiB {native.matmul(config)} {config["codec_policy"]}', flush=True)
    with local_service.launch_command(command, env=native.environment()) as server:
        inspect_plan(config, server.plan, app.devices, meta["variant"])
        data = bench.exercise(server, case=case)
    view.measure(data)  # Validate the complete seven-turn ledger before saving it.
    for row in data["records"].values():
        row.pop("host", None)
        row.pop("id", None)
        row["engine"].pop("id", None)
    plan = data["plan"]
    data["plan"] = {k: plan[k] for k in ("model_id", "variant", "matmul", "kv_format", "codec_policy", "parallel",
                                         "context_per_lane", "prefill_window", "resident_expert_layers",
                                         "expert_cache_slots", "cpu_gate_slots", "vram_bytes", "peak_pinned_bytes",
                                         "mtp_max", "adaptive_mtp", "lookup_max", "goal", *WORKSPACES) if k in plan}
    data["plan"]["stages"] = [{k: s[k] for k in ("gpu", "begin", "end", "bytes") if k in s}
                              for s in plan["stages"]]
    data.update(meta, format=FORMAT, load_id=secrets.token_hex(8), recipe=kind,
                vram_mib=grant["vram_mib"], requested_mib=cap["vram_mib"],
                grants={k: config[k] for k in (*HOST, "gpus")},
                settings_sha256=bench.wf.digest(command[3:]))
    return data


def run(args):
    local_service.check_benchmark_host()
    if __package__:
        from .studio_server import Studio
    else:
        from studio_server import Studio
    weights = native.local_path(str(args.weights))
    identity = bench.doctor.qwen4_receipt(weights)
    case = bench.workload()
    args.out.mkdir(parents=True)
    reports = []
    with TemporaryDirectory() as tmp, closing(Studio(args.ae.resolve(), Path(tmp))) as app:
        device = next((d for d in app.devices if d["gpu"] == args.gpu), None)
        if not device:
            raise ValueError("GPU not visible in Studio")
        limits = dict(app.config, context=16384, max_tokens=1024, parallel=1, port=0, inference={})
        for key in HOST:
            if (value := getattr(args, key, None)) is not None:
                limits[key] = value
        meta = dict(identity, batch=secrets.token_hex(8), limits={k: limits[k] for k in HOST},
                    devices=[{k: device[k] for k in ("gpu", "name", "sm", "vram_bytes")}],
                    weights=[{k: w[k] for k in ("bytes", "sampled_sha256")}
                             for w in bench.quality_gate.weight_identities(weights)],
                    exe_sha256=bench.wf.identity(app.ae, True)["sha256"])
        for budget in sorted(set(args.vram_mib)):
            current = dict(limits, gpus=[dict(gpu=args.gpu, vram_mib=budget)])
            if not app.measurements(current)["rows"]:
                action(app, "calibrate", current)
            offers = action(app, "recommend", dict(current, weights=str(weights)))["recommendations"]
            selected = recommended(offers)
            trials = [(selected["kind"], selected["config"])]
            if control := challenger(selected["config"], args.against, selected["plan"]):
                trials.append(control)
            for kind, cfg in trials:
                data = measure(app, cfg, current, kind, meta, case)
                if data is None:
                    continue
                path = args.out / f"{budget}-{kind}.json"
                path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                reports.append(data)
                print(f'{path.name}: {data["summary"]["total_s"]:.2f} s', flush=True)
    return reports


def _share(delta, first, second):
    """One term of the exact identity d(x*y) = dx*mean(y) + mean(x)*dy."""
    return delta * (first + second) / 2


def compare(base, control):
    """Six timed turns. Input and output differences invalidate a wall-time win."""
    a, b = view.measure(base), view.measure(control)
    diff = view.differences(base, control)

    def timed(key):
        return key.split(".")[0] in view.TURNS

    changed = [key for part in ("inputs", "outputs") for key in diff.get(part, []) if timed(key)]
    missing = [key for key in diff.get("missing", []) if timed(key) and key.split(".")[-1] not in view.WORK]
    fresh_match = not any(key.startswith("review") for key in (*diff.get("inputs", []), *missing))
    reason = ("missing evidence" if missing else "changed output or history" if changed else
              "truncated" if a["truncated"] or b["truncated"] else None)
    # Exact symmetric decomposition of the measured n/r difference. Separate
    # longer answers from a slower rate, whichever trial is the reference.
    count = a["generated"] - b["generated"]
    length_s = _share(count, 1/a["decode_tps"], 1/b["decode_tps"])
    return dict(reason=reason, output_delta=count, length_s=length_s,
                rate_s=(a["decode_ms"] - b["decode_ms"]) / 1000 - length_s,
                prompt_s=(a["prompt_ms"] - b["prompt_ms"]) / 1000,
                fresh_pct=100 * (a["fresh_tps"] / b["fresh_tps"] - 1) if fresh_match else None,
                decode_pct=100 * (a["decode_tps"] / b["decode_tps"] - 1),
                wall_pct=100 * (a["total_s"] / b["total_s"] - 1) if not reason else None)


def comparisons(reports):
    """Compare within one hardware session. Smaller grants are feasible at a larger cap."""
    sessions = {}
    for i, run in enumerate(reports, 1):
        if run.get("format") != FORMAT:
            continue
        plan = run["plan"]
        signature = [run[k] for k in ("batch", "limits", "devices", "exe_sha256", "weights", "scenario", "model")]
        signature.append(run.get("variant", "unknown"))
        signature += [plan[k] for k in ("matmul", "kv_format", "parallel", "context_per_lane")]
        if not all(signature) or run.get("round", 1) != 1:
            raise ValueError("missing session, model, hardware or precision evidence")
        sessions.setdefault(bench.wf.digest(signature), []).append((i, run))
    for group in sessions.values():
        previous = None
        for i, base in sorted(group, key=lambda pair: pair[1]["vram_mib"]):
            if base["recipe"] not in PRIMARY:
                continue
            delta = {}
            for j, alt in group:
                if alt["vram_mib"] <= base["vram_mib"] and base["load_id"] != alt["load_id"]:
                    delta[j] = compare(base, alt)
            peers = {j: d["wall_pct"] for j, d in delta.items() if d["wall_pct"] is not None}
            fresh = {j: d["fresh_pct"] for j, d in delta.items() if d["fresh_pct"] is not None}
            # Each metric needs an independent, comparable challenger.
            if peers:
                peers[i] = 0.
            if fresh:
                fresh[i] = 0.
            best = max(peers, key=peers.get, default=None)
            fastest = min(fresh, key=fresh.get, default=None)
            prev = previous if previous and reports[previous - 1]["vram_mib"] < base["vram_mib"] else None
            yield dict(index=i, best=best, gap_pct=peers.get(best), fastest=fastest,
                       fresh_pct=fresh.get(fastest), previous=prev, deltas=delta)
            previous = i


def label(data):
    if data.get("format") == FORMAT:
        return data["recipe"], data["vram_mib"]
    name = data.get("recipe")
    selected = data.get("grants", {}).get("gpus", [])
    if len(selected) == 1:
        return name if name in bench.RECIPES else "preview", selected[0].get("vram_mib")
    # Old single-card reports sometimes bind the exact flags. Never infer a
    # grant from a recipe name alone, or from the number of bytes allocated.
    cards = data.get("devices") or []
    if name in bench.RECIPES and len(cards) == 1:
        context, flags = bench.RECIPES[name]
        args = flags.split() + ["--max-tokens", "1024"]
        if ("--vram-mib" in args and data.get("settings_sha256")
                == bench.wf.digest([cards[0]["gpu"], context, args])):
            return name, int(args[args.index("--vram-mib") + 1])
    return "preview", None


def preview_line(i, data):
    row = view.measure(data)
    plan = data["plan"]
    kind, cap = label(data)
    hardware = " + ".join(card["name"] for card in data.get("devices") or [] if card.get("name"))
    if data.get("requested_mib", cap) != cap:
        cap = f'{data["requested_mib"]}->{cap}'
    grants = data.get("grants", {})
    check = data["records"]["select"]
    grade = row["grade"]
    if check.get("fenced"):
        grade += "/" + check["grade_with_fence"]
    wire = row.get("decode_expert_bytes")
    traffic = f'{wire/2**30:.2f} GiB' if wire is not None else "?"
    quant = data.get("quantization") or plan.get("variant", "?")
    print(f'#{i} {hardware or "?"} | {quant} | {kind} {cap or "?"} MiB | {plan["matmul"]}/{plan["codec_policy"]} '
          f'MTP{plan["mtp_max"]} | window {plan.get("prefill_window", "?")} slots {plan.get("expert_cache_slots", "?")}')
    if grants:
        print(f'   cores {grants.get("cores", "?")} | RAM {grants.get("ram_mib", "?")} MiB '
              f'| pinned {grants.get("pinned_mib", "?")} MiB')
    print(f'   {row["phase"]} load {row["startup_s"]:.2f}s | six {row["total_s"]:.2f}s / {row["generated"]} out '
          f'| fresh/follow/decode {row["fresh_tps"]:.0f}/{row["follow_tps"]:.0f}/{row["decode_tps"]:.1f} tok/s '
          f'| TTFT {median(row["first_ms"]):.0f}/{median(row["follow_ms"]):.0f} ms'
          f'\n   decode expert payload {traffic} | check {grade} ({row["correct"]}/{len(check.get("fields", {})) or "?"}) '
          f'| truncated {len(row["truncated"])}')
    batches = [data["records"][n]["engine"].get("verified_batches") for n in view.TURNS]
    if None not in batches and sum(batches) and row.get("proposed") and "accepted" in row:
        count = sum(batches)
        payload = f' | {wire / 2**20 / count:.1f} MiB/batch' if wire is not None else ""
        print(f'   draft {row["accepted"]/row["proposed"]:.1%} accepted | {count} verified batches '
              f'| {(row["generated"]-len(view.TURNS))/count:.2f} steps/batch '
              f'| {row["decode_ms"]/count:.2f} ms decode/batch{payload}')


def engines(i, report):
    """Keep the visible-text and pipe-ID output namespaces separate."""
    name = report.get("device", {}).get("name", "?")
    print(f'#{i} {name} | {report.get("quantization", "?")} | {report["prompt_tokens"]} input '
          f'| uncached | HTTP first text / pipe first token | no common VRAM cap')
    outputs = {}
    for name, pair in report["runs"].items():
        engine = name.removesuffix("-mtp")
        if engine not in ENGINES:
            continue
        pipe = engine in ("strata", "maya")
        for phase in ("first", "warm"):
            row = pair.get(phase)
            if not row or row.get("cached_tokens") != 0 or row.get("prompt_tokens") != report["prompt_tokens"]:
                print(f'  {name} {phase}: missing timing or cache/input mismatch')
                continue
            digest = row.get("output_ids_sha256" if pipe else "output_sha256")
            key = ("ids" if pipe else "text", digest)
            signature = outputs.setdefault(key, f'{key[0]}{len(outputs)+1}') if digest else "?"
            ttft = f'{row["first_ms"]:.0f}' if row.get("first_ms") is not None else "?"
            rate = f'{row["decode_tps"]:.1f}' if row.get("decode_tps") and row["sampled_tokens"] > 1 else "?"
            print(f'  {name:12} {phase:5} TTFT {ttft} ms '
                  f'| prefill/decode {row["prefill_tps"]:.0f}/{rate} tok/s '
                  f'| out {row["sampled_tokens"]}/{report["max_tokens"]} {row["finish"]} {signature}')


def show_delta(label, d):
    pp = f'{d["fresh_pct"]:+.1f}%' if d["fresh_pct"] is not None else "?"
    wall = d["reason"] or f'{d["wall_pct"]:+.1f}% time'
    print(f'  {label}: {wall} | fresh {pp}, decode {d["decode_pct"]:+.1f}% '
          f'| generated {d["output_delta"]:+d} | prompt {d["prompt_s"]:+.2f}s '
          f'decode length {d["length_s"]:+.2f}s rate {d["rate_s"]:+.2f}s')


def turn_delta(before, after):
    """Split each turn first so changes in answer mix don't masquerade as faster decoding."""
    a, b = before["engine"], after["engine"]
    x, y = a["output_tokens"] - 1, b["output_tokens"] - 1  # first token belongs to prefill
    if min(x, y, a["decode_ms"], b["decode_ms"]) <= 0:
        raise ValueError("--cross-quant needs timed decode steps for each turn")
    wall = after["total_ms"] - before["total_ms"]
    prompt = b["prompt_ms"] - a["prompt_ms"]
    decode = b["decode_ms"] - a["decode_ms"]
    length = _share(y - x, a["decode_ms"] / x, b["decode_ms"] / y)
    result = dict(wall=wall, prompt=prompt, length=length, rate=decode-length, other=wall-prompt-decode)
    # Decode ms/step = (ms/batch) / (steps/batch). Yield includes the ordinary
    # target steps and end effects, plus proposals/batch * acceptance.
    for e in (a, b):
        if not (e.get("verified_batches") and e.get("proposed") and e.get("accepted") is not None
                and 0 <= e["accepted"] <= e["proposed"]):
            return result
    u, v = a["verified_batches"], b["verified_batches"]
    ka, kb = a["decode_ms"] / u, b["decode_ms"] / v
    ya, yb = x / u, y / v
    pa, pb = a["proposed"] / u, b["proposed"] / v
    aa, ab = a["accepted"] / a["proposed"], b["accepted"] / b["proposed"]
    # d(1/y) = -dy/(y1*y2). Cost per batch includes all decode work.
    scale = -(x+y) * (ka+kb) / (4*ya*yb)
    result.update(batch=_share(kb-ka, 1/ya, 1/yb) * (x+y)/2,
                  acceptance=scale * _share(ab-aa, pa, pb),
                  depth=scale * _share(pb-pa, aa, ab),
                  remainder=scale * ((y-b["accepted"])/v - (x-a["accepted"])/u))
    return result


def quant_deltas(before, after, diff):
    """Match the original tasks. Follow-up histories legitimately include different answers."""
    def hardware(run):
        return [tuple(d.get(key) for key in ("gpu", "name", "sm", "vram_bytes")) for d in run.get("devices") or []]

    variants = {r.get("variant") for r in (before, after)}
    if (before["model"] != native.QWEN or len(variants) != 2 or not all(variants)
            or "weights" not in diff.get("setup", [])):
        raise ValueError("--cross-quant needs Qwen4 reports with distinct variants and weight samples")
    devices = hardware(before)
    if not devices or devices != hardware(after):
        raise ValueError("--cross-quant needs the same GPUs")
    missing = set(diff.get("missing", []))
    inputs = set(diff.get("inputs", []))
    for name in view.TURNS:
        if (f"{name}.input_sha256" in missing or f"{name}.output_sha256" in missing
                or {f"{name}.max_tokens", f"{name}.reasoning_effort"} & (missing | inputs)
                or name.startswith("review") and any(k.startswith(name + ".") for k in inputs)):
            raise ValueError("--cross-quant needs matching initial prompts, cache, output limits and thinking settings")
    turns = {n: turn_delta(before["records"][n], after["records"][n]) for n in view.TURNS}

    def totals(prefix):
        group = [t for n, t in turns.items() if n.startswith(prefix)]
        # Report a split only when every turn recorded its inputs.
        common = set(group[0]).intersection(*group[1:])
        return {k: sum(t[k] for t in group) for k in common}

    return dict(fresh=totals("review"), follow=totals("follow"), six=totals(""))


def show_quant(reports, diff, deltas):
    first, second = reports
    changes = [k for k in ("exe_sha256", "grants") if not first.get(k) or first[k] != second.get(k)]
    changes += [k for k in ("matmul", "codec_policy", "prefill_window", "resident_expert_layers",
                            "mtp_max", "lookup_max", "adaptive_mtp", "kv_format", "parallel", "context_per_lane")
                if first["plan"].get(k) != second["plan"].get(k)]
    histories = sum(k.endswith(".input_sha256") and k.startswith("follow") for k in diff.get("inputs", []))
    replies = sum(f"{name}.output_sha256" in diff.get("outputs", []) for name in view.TURNS)
    print(f'  cross-quant #2 minus #1, observed ms | {histories}/3 follow-up histories and {replies}/6 replies changed '
          f'| setup changed/unknown: {", ".join(changes) or "none flagged"}')
    for label, d in deltas.items():
        print(f'   {label:6} wall {d["wall"]:+.1f} | prefill {d["prompt"]:+.1f} | decode length {d["length"]:+.1f} '
              f'| decode rate {d["rate"]:+.1f} | other {d["other"]:+.1f}')
    d = deltas["six"]
    if "batch" in d:
        print(f'   within decode rate (ms): acceptance incl. lookup {d["acceptance"]:+.1f} '
              f'| proposals/batch {d["depth"]:+.1f} | other steps/batch {d["remainder"]:+.1f} '
              f'| decode ms/batch {d["batch"]:+.1f}')
    for i, data in enumerate(reports, 1):
        rows = [data["records"][name]["engine"] for name in view.TURNS]
        evidence = []
        for name, key in (("projection", "prefill_dense_rows"), ("expert", "prefill_expert_rows")):
            if all(r.get(key) for r in rows):
                counts = Counter()
                for r in rows:
                    counts.update(r[key])
                shares = " ".join(f"{k} {v / counts.total():.1%}" for k, v in counts.items() if v)
                if shares:
                    evidence.append(f"{name} rows {shares}")
        if all("expert_prefill_bytes" in r for r in rows):
            evidence.append(f'prefill expert payload {sum(r["expert_prefill_bytes"] for r in rows)/2**30:.2f} GiB')
        if all("expert_miss_layers" in r and "expert_layers" in r for r in rows):
            if layers := sum(r["expert_layers"] for r in rows):
                evidence.append(f'layer misses {sum(r["expert_miss_layers"] for r in rows)}/{layers}')
        for key in WORKSPACES:
            if key in data["plan"]:
                evidence.append(f'{key.removesuffix("_bytes")} {data["plan"][key]/2**20:.1f} MiB')
        if evidence:
            print(f'   #{i} ' + " | ".join(evidence))


def report(reports, *, pair=False, cross_quant=False):
    if pair or cross_quant:
        flag = "--pair" if pair else "--cross-quant"
        if len(reports) != 2 or any("records" not in r for r in reports):
            raise ValueError(f"{flag} needs two preview_bench or field reports, before then after")
        before, after = reports
        diff = view.differences(before, after)
        if pair and (before.get("variant") and after.get("variant") and before["variant"] != after["variant"]
                or "weights" in diff.get("setup", []) or "weights" in diff.get("missing", [])):
            raise ValueError("--pair needs the same quantization and weight samples")
        if (any(not before.get(k) or before[k] != after.get(k) for k in ("scenario", "model"))
                or view.measure(before)["phase"] != view.measure(after)["phase"]):
            raise ValueError(f"{flag} needs the same model, task and load phase")
        if cross_quant:
            deltas = quant_deltas(before, after, diff)
    for i, data in enumerate(reports, 1):
        if data.get("format") == "ae.compare.qwen.v1":
            engines(i, data)
        elif "recommendations" in data:
            detail = ""
            if any(r["kind"] in PRIMARY and r["ok"] for r in data["recommendations"]):
                row = recommended(data["recommendations"])
                caps = "+".join(str(c["vram_mib"]) for c in row["config"]["gpus"])
                plan = row["plan"]
                detail = (f' | {plan.get("variant", "?")} {row["kind"]} {caps} MiB '
                          f'{plan["matmul"]}/{plan["codec_policy"]} MTP{plan["mtp_max"]}')
            print(f'#{i} plans only, no timings{detail}')
        elif "records" in data:
            preview_line(i, data)
        else:
            raise ValueError(f"#{i}: expected a field, preview, recommendation or compare_qwen speed report")
    if pair:
        show_delta("manual #2 vs #1 (diagnostic only, no budget ranking)", compare(after, before))
        return
    if cross_quant:
        return show_quant(reports, diff, deltas)
    for row in comparisons(reports):
        gap = row["gap_pct"]
        result = f'+{gap:.1f}% time vs best measured #{row["best"]}' if gap is not None else "no matched six-turn run"
        if row["fastest"] is not None:
            result += f' | fresh {row["fresh_pct"]:+.1f}% vs fastest #{row["fastest"]}'
        print(f'#{row["index"]} recommendation: {result}')
        for j, d in row["deltas"].items():
            label = "previous budget" if row["previous"] == j else "control"
            show_delta(f"vs #{j} {label}", d)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    show = commands.add_parser("report", help="offline, no GPU required")
    show.add_argument("paths", nargs="+", type=Path)
    comparison = show.add_mutually_exclusive_group()
    comparison.add_argument("--pair", action="store_true", help="decompose two six-turn runs, before then after")
    comparison.add_argument("--cross-quant", action="store_true", help="diagnose two Qwen4 weight variants on the same tasks and GPUs")
    start = commands.add_parser("run", help="measure Studio recommendations on local hardware")
    start.add_argument("--ae", type=Path, required=True)
    start.add_argument("--weights", type=Path, required=True)
    start.add_argument("--gpu", type=int, required=True)
    start.add_argument("--vram-mib", type=int, nargs="+", required=True)
    for field in HOST:
        start.add_argument("--" + field.replace("_", "-"), type=int)
    start.add_argument("--against", choices=("auto", "none", "baseline", "mtp0", "mtp2"), default="auto")
    start.add_argument("--out", type=Path, required=True, help="new local output directory")
    args = p.parse_args()
    try:
        if args.command == "run":
            report(run(args))
        else:
            paths = [f for x in args.paths for f in (sorted(x.glob("*.json")) if x.is_dir() else [x])]
            if not paths:
                p.error("no reports")
            report([json.loads(f.read_bytes()) for f in paths], pair=args.pair, cross_quant=args.cross_quant)
    except (ValueError, KeyError, OSError, RuntimeError, native.Error) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
