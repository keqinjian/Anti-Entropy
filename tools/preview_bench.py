"""Three code reviews with follow-ups and one scored resource-planning question."""
import argparse
import csv
import json
import os
from pathlib import Path
import secrets
from statistics import median
import subprocess
import sys
import time

if __package__:
    from . import doctor, kv_workflow, quality_gate, workflow_bench as wf
    from .local_service import (benchmark_environment, check_benchmark_host, launch, report_devices,
                                serve_command, stop_service)
else:
    import doctor
    import kv_workflow
    import quality_gate
    import workflow_bench as wf
    from local_service import (benchmark_environment, check_benchmark_host, launch, report_devices,
                               serve_command, stop_service)


# These are reproduction settings. They never change Studio's defaults.
def _mapped(vram, ram=32, pin=26, *, math="strict", mtp=2):
    return (16384, f"--cores 8 --sgemm --window 1024 --mtp {mtp} --lookup 0 --codec-policy mapped "
                   f"--cpu-experts 4 --goal balanced --matmul {math} --vram-mib {vram * 1024} "
                   f"--ram-mib {ram * 1024} --pinned-mib {pin * 1024}")


_WIDE = "--vram-mib 45056 --ram-mib 24576 --cores 4 --sgemm --window 4096 --mtp auto --lookup 7 --projection-cache-mib auto --goal balanced"
_DESKTOP = ("--cores 8 --sgemm --window 1024 --vram-mib 7168 --reserve-mib 2048 "
            "--ram-mib 26624 --lookup 0 --goal balanced --matmul strict ")
_FLASH = ("--cores 4 --ram-mib 16384 --pinned-mib 64 --goal balanced --sgemm --graph --flash-checkpoint-mib 2048 "
          "--codec-policy phase --matmul boost --temperature 0 --flash-ahead --flash-draft {rt}")
_STREAM = ("--cores 8 --goal prefill --window 8192 --sgemm --mtp 0 --temperature 0 "
           "--matmul strict --codec-policy phase --cpu-experts 4")
RECIPES = {
    "q4-boost-44": (16384, _WIDE + " --matmul boost"),
    "q4-strict-44": (16384, _WIDE + " --matmul strict"),
    "q4-boost-30": (16384, "--vram-mib 30720 --ram-mib 24576 --cores 4 --sgemm --matmul boost "
                           "--goal balanced --projection-cache-mib auto --lookup 7 --mtp auto"),
    "q4-v100": (16384, "--vram-mib 31744 --ram-mib 24576 --cores 4 --sgemm --matmul strict "
                      "--goal balanced --window 1024 --mtp auto --lookup 7"),
    "q4-v100-16": (16384, "--vram-mib 15360 --ram-mib 32768 --pinned-mib 128 --cores 8 --sgemm "
                         "--matmul boost --goal balanced --codec-policy elastic --window 1024 --mtp 2 --lookup 0"),
    "q4-v100-16-mapped": _mapped(15, math="boost", mtp="auto"),
    **{f"q4-boost-auto-{gib}": _mapped(gib, math="boost", mtp="auto") for gib in (11, 22)},
    "q4-v100-boost": (16384, "--vram-mib 31744 --ram-mib 24576 --cores 4 --sgemm --goal balanced "
                            "--mtp auto --lookup 7 --window 4096 --matmul boost --codec-policy phase "
                            "--projection-cache-mib auto"),
    **{f"q4-mapped-{gib}": _mapped(gib) for gib in (7, 8, 10, 12, 14, 22, 24)},
    **{f"q4-boost-mapped-{gib}": _mapped(gib, math="boost") for gib in (7, 12, 24)},
    **{f"q4-iq3-boost-{gib}": (16384, f"--vram-mib {gib * 1024} --cores 8 --goal balanced --codec-policy baseline "
                                      "--sgemm --matmul boost --mtp auto --lookup 7 --pinned-mib 128 --ram-mib 24576")
       for gib in (5, 7, 9, 11, 15, 16, 18, 22, 31, 44)},
    **{f"q4-iq3-mapped-{gib}": (16384, f"--vram-mib {gib * 1024} --cores 8 --goal balanced --codec-policy mapped "
                                       f"--sgemm --matmul boost --mtp auto --lookup 0 --pinned-mib {pin} --ram-mib 24576")
       for gib, pin in ((5, 13596), (7, 12288), (9, 10240), (11, 8192), (15, 3072))},
    "q4-elastic-7": (16384, _DESKTOP + "--pinned-mib 128 --codec-policy elastic --mtp 0"),
    **{name: (16384, _DESKTOP + f"--pinned-mib 25600 --codec-policy mapped --cpu-experts 4 --mtp {mtp}")
       for name, mtp in (("q4-direct-7", 0), ("q4-compact-7", 2))},
    "q4-compact-22": _mapped(22, 12, 10),
    "q4-compact-14": _mapped(14, 20, 18),
    "q4-compact-12": _mapped(12, 22, 20),
    "q4-base-12": (16384, "--cores 8 --ram-mib 32768 --pinned-mib 512 --goal balanced "
                         "--window 1024 --sgemm --vram-mib 12288 --matmul strict --mtp 0 --lookup 0"),
    "flash-boost-pair": (65536, _FLASH + " --kv-format f32 --mtp auto --vram-mib 45056 "
                                 "--gpu {helper} --vram-mib 29440 --window 8192 --flash-turn-cache"),
    "flash-boost-36-12": (65536, _FLASH + " --kv-format adaptive --mtp 2 --vram-mib 45056 "
                                   "--gpu {helper} --vram-mib 30208 --split 36 --window 4096"),
    "flash-boost-volta": (131072, _FLASH + " --kv-format adaptive --mtp 2 --vram-mib 29184 "
                                   "--gpu {helper} --vram-mib 30208 --split 26 --window 4096"),
    **{f"flash-host-{gib}": (16384, _STREAM + f" --vram-mib {gib * 1024} --ram-mib 16384 --pinned-mib 64")
       for gib in (14, 22)},
    **{f"flash-direct-{gib}": (16384, _STREAM + f" --vram-mib {gib * 1024} --ram-mib 49152 --pinned-mib 48128")
       for gib in (14, 22)},
    "flash-split-36": (16384, "--vram-mib 22528 --gpu {helper} --vram-mib 14336 --cores 6 --ram-mib 16384 "
                             "--pinned-mib 64 --goal prefill --window 2048 --sgemm --mtp 0 --temperature 0 --matmul strict"),
    "flash-single-36": (16384, "--vram-mib 36864 --cores 6 --ram-mib 16384 --pinned-mib 64 "
                              "--goal prefill --window 2048 --sgemm --mtp 0 --temperature 0 --matmul strict"),
    "flash-single": (16384, "--vram-mib 43008 --cores 5 --ram-mib 16384 --pinned-mib 64 "
                            "--goal prefill --window 2048 --sgemm --mtp 0 --temperature 0 --matmul strict"),
    "bonsai-2b": (16384, "--cores 4 --vram-mib 4096 --ram-mib 4096 --matmul strict --goal balanced --window 512"),
    "bonsai-27b-7": (8192, "--cores 4 --vram-mib 7168 --ram-mib 8192 --matmul strict --goal balanced --window 128"),
    "bonsai-27b": (16384, "--cores 4 --vram-mib 10240 --ram-mib 16384 --matmul strict "
                          "--codec-policy representation --mtp auto --lookup 31 --goal decode"),
}


def check_recipe(recipe, weights):
    """Check local GGUF layout before starting a fixed Qwen4 run."""
    if recipe and recipe.startswith("q4-"):
        info = doctor.qwen4_receipt(weights)
        if (info["variant"] == "iq3_xxs") != recipe.startswith("q4-iq3-"):
            raise ValueError(f"{recipe} 与 {info['quantization']} 不符。IQ3_XXS 请用 q4-iq3-boost-* 或 q4-iq3-mapped-*，其它 q4-* 配方用于 Q6_K_XL。")


def configure(parser, args):
    if args.gpu < 0:
        parser.error("choose a non-negative GPU index")
    if args.max_tokens is not None and not (args.quality or args.serve_port is not None):
        parser.error("timing uses 1024 tokens; set --max-tokens with --quality or --serve-port")
    if args.recipe:
        if args.context is not None or args.options:
            parser.error("use either a recipe or explicit engine flags")
        args.context, flags = RECIPES[args.recipe]
        if "{helper}" in flags:
            if args.helper is None or args.helper == args.gpu or args.helper < 0:
                parser.error("this recipe needs a distinct --helper GPU")
        elif args.helper is not None:
            parser.error("this recipe uses one GPU")
        if ("{rt}" in flags) != bool(args.draft):
            parser.error("pass --draft RT_DIRECTORY with flash-boost recipes only")
        values = {"{rt}": str(args.draft), "{helper}": str(args.helper)}
        args.options = [values.get(v, v) for v in flags.split()]
        if args.recipe.startswith("bonsai-") and args.effort not in (None, "off", "high"):
            parser.error("Bonsai supports off or high")
        if args.serve_port is not None and args.effort:
            args.options += ["--effort", args.effort]
        if args.max_tokens is None:
            args.max_tokens = 1536 if args.quality or args.effort not in (None, "off") else 1024
        if not 0 < args.max_tokens < args.context:
            parser.error(f"--max-tokens must be between 1 and {args.context - 1}")
        args.options += ["--max-tokens", str(args.max_tokens)]
    elif args.helper is not None or args.draft:
        parser.error("use --recipe with --helper and --draft")
    elif args.context is None:
        args.context = 16384


def resource_grants(gpu, options):
    """Record explicit ceilings only. Each --vram-mib belongs to the preceding GPU."""
    grants = dict(gpus=[dict(gpu=gpu)])
    for flag, value in zip(options, options[1:]):
        if not value.isdecimal():
            continue
        if flag == "--gpu":
            grants["gpus"].append(dict(gpu=int(value)))
        elif flag == "--vram-mib":
            grants["gpus"][-1]["vram_mib"] = int(value)
        elif flag in ("--cores", "--ram-mib", "--pinned-mib", "--reserve-mib", "--disk-mib"):
            grants[flag[2:].replace("-", "_")] = int(value)
    return grants


def workload():
    # Freeze the original 16K review excerpts independently of live Bunny sources.
    data = json.loads((Path(__file__).parent / "fixtures" / "preview-v1.json").read_bytes())
    return data["reviews"], data["question"], data["answer"]


def exercise(server, *, since=None, case=None):
    reviews, question, key = case or workload()
    records = {}
    start = time.perf_counter()

    def request(label, history, text):
        history.append(wf.user(text))
        body = dict(messages=history, temperature=0, reasoning_effort="off", max_tokens=1024,
                    stream=True, stream_options={"include_usage": True})
        if server.model.startswith("ternary-bonsai"):
            body["chat_template_kwargs"] = {"preserve_thinking": True}
        row, reply = wf.capture(server, start, label, body)
        if row.get("error") or row["first_ms"] is None:
            raise RuntimeError(f"{label}: {row.get('error', 'no visible output')}")
        records[label] = row
        history.append(reply)
        if label == "select":
            kv_workflow.grade(row, reply, body, key)
        else:
            row["ok"] = None  # The six open-ended reviews have no answer key.

    for i, (prompt, follow) in enumerate(reviews, 1):
        dialogue = []
        request(f"review{i}", dialogue, prompt)
        request(f"follow{i}", dialogue, follow)
    request("select", [], question)
    _, drained, balanced = wf.ledger_check(server, records, since=since)
    if not drained or not balanced or any("error" in r for r in records.values()):
        raise RuntimeError("SSE and server token counts do not match")
    return dict(model=server.model, startup_s=server.startup, scenario=wf.digest([reviews, question, key]),
                plan=server.plan, records=records, summary=summarize(records))


def summarize(records):
    def group(prefix):
        return [row for label, row in records.items() if label.startswith(prefix)]

    def speed(rows, column, count):
        elapsed = sum(r["engine"][column] for r in rows)
        return 1000*sum(count(r) for r in rows)/elapsed if elapsed else None

    fresh, follow = group("review"), group("follow")
    turns = fresh + follow
    ple = [r["engine"].get("ple_read_ms") for r in fresh]
    decode_ple = [r["engine"].get("decode_ple_ms") for r in turns]
    return dict(
        fresh_tps=speed(fresh, "prompt_ms", lambda r: r["new_tokens"]),
        follow_tps=speed(follow, "prompt_ms", lambda r: r["new_tokens"]),
        decode_tps=speed(turns, "decode_ms", lambda r: r["engine"]["output_tokens"]-1),
        first_ms=[r["first_ms"] for r in fresh],
        follow_ms=[r["first_ms"] for r in follow],
        total_s=sum(r["total_ms"] for r in turns)/1000,
        prompt_ms=sum(r["engine"]["prompt_ms"] for r in turns),
        decode_ms=sum(r["engine"]["decode_ms"] for r in turns),
        fresh_ple_read_ms=sum(ple) if None not in ple else None,
        decode_ple_ms=sum(decode_ple) if None not in decode_ple else None,
        generated=sum(r["engine"]["output_tokens"] for r in turns),
        cached=[r["engine"]["cached_tokens"] for r in follow],
        fresh_cached=[r["engine"]["cached_tokens"] for r in fresh],
        truncated=[name for name, row in records.items() if row["finish"] == "length"],
        grade=records["select"]["grade"], correct=records["select"]["fields_correct"])


def score_row(report, recipe, devices):
    """Share comparable fields only. Omit paths, request content and PCI addresses."""
    s, plan = report["summary"], report["plan"]
    cards = {d["gpu"]: d for d in devices or []}
    names = []
    for stage in plan["stages"]:
        card = cards.get(stage["gpu"])
        names.append(f'{card["name"]} ({card["vram_bytes"]/2**30:.1f} GiB)' if card else "?")
    quality = "requests" in report
    weights = wf.digest([(w["bytes"], w["sampled_sha256"]) for w in report["weights"]])
    test = "工程题" if quality else "代码审查 · " + ("热态" if report.get("round", 1) > 1 else "新进程首轮")
    if report.get("rounds", 1) > 1:
        test += f' {report["round"]}/{report["rounds"]}'
    if hit := sum(s.get("fresh_cached", ())):
        test += f"（首轮命中 {hit}）"
    if misses := s.get("cached", []).count(0):
        test += f"（追问未命中 {misses} 笔）"
    task = report["scenario_sha256"] if quality else report["scenario"]
    exe = report["ae"]["sha256"] if quality else report["exe_sha256"]
    model = report["model"]
    if "quantization" in report:
        model += " · " + report["quantization"]
    return {
        "模型": model, "显卡与物理容量": " + ".join(names), "配置": recipe,
        "计划显存 GiB": " + ".join(f'{d["bytes"]/2**30:.2f}' for d in plan["stages"]),
        "矩阵": plan["matmul"], "KV": plan["kv_format"], "上下文": plan["context_per_lane"],
        "测试": test, "思考": report.get("effort", "off"),
        "输出上限": report.get("max_tokens", 1024),
        "加载 s": round(report["startup_s"], 2),
        "首轮 tok/s": s.get("fresh_tps"), "增量 tok/s": s.get("follow_tps"), "解码 tok/s": s.get("decode_tps"),
        "首轮首字 ms": None if quality else median(s["first_ms"]),
        "追问首字 ms": None if quality else median(s["follow_ms"]),
        "输出 tokens": s.get("output_tokens" if quality else "generated"),
        "用时 s": s["elapsed_s" if quality else "total_s"],
        "截断笔数": sum(quality or name != "select" for name in s["truncated"]),
        "工程题通过数": s.get("passed"),
        "附加题正确字段": s.get("correct"), "权重采样": weights[:12], "题组": task[:12], "引擎": exe[:12],
    }


def append_score(args, report):
    if not args.csv:
        return
    devices = report["devices"] if "devices" in report else report_devices(args.ae, report["plan"])
    row = score_row(report, args.recipe, devices)
    try:
        with args.csv.open("a", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(row.keys())
            writer.writerow(round(v, 2) if isinstance(v, float) else v for v in row.values())
        print(f"CSV          {args.csv}")
    except OSError as err:
        print(f"Could not update table ({err}). Full result saved to {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="run the workload and save the report")
    action.add_argument("--serve-port", type=int, help="serve this recipe on localhost instead")
    for field in ("ae", "weights"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--rounds", type=int, choices=range(1, 11), default=1,
                        help="repeat in one process. Run separate commands for independent model loads.")
    parser.add_argument("--csv", type=Path, help="append one summary row to the local benchmark table")
    parser.add_argument("--quality", action="store_true", help="score 12 engineering problems instead of timing")
    parser.add_argument("--max-tokens", type=int, help="output budget for engineering questions or local serving")
    parser.add_argument("--effort", choices=("off", "low", "high", "xhigh"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--context", type=int)
    parser.add_argument("--recipe", choices=RECIPES)
    parser.add_argument("--helper", type=int)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    configure(parser, args)
    if args.rounds > 1 and (args.quality or args.serve_port is not None):
        parser.error("--rounds applies to speed tests only")
    if args.csv and (not args.out or args.csv.suffix.lower() != ".csv"):
        parser.error("use --csv FILE.csv with --out")
    if args.effort and not args.quality and args.serve_port is None:
        parser.error("timing uses off; choose --quality or --serve-port to set --effort")
    if args.quality and (not args.recipe or not args.out):
        parser.error("use --quality with --recipe and --out")
    try:
        check_recipe(args.recipe, args.weights)
    except ValueError as error:
        parser.error(str(error))
    if args.serve_port is not None:
        if not args.recipe or not 1 <= args.serve_port <= 65535:
            parser.error("use --recipe and a port from 1 to 65535")
        if not os.getenv("AE_API_KEY"):
            parser.error("set AE_API_KEY before starting a local service")
        check_benchmark_host()
        child = subprocess.Popen(serve_command(args, port=args.serve_port))
        try:
            code = child.wait()
        except KeyboardInterrupt:
            # ae shares our console and has already received Ctrl+C.
            code = stop_service(child, notified=True)
        raise SystemExit(code)
    paths = [args.out] + [args.out.with_name(f"{args.out.stem}-{i}{args.out.suffix}")
                          for i in range(2, args.rounds + 1)]
    if any(path.exists() for path in paths):
        parser.error("choose a new --out path")
    if args.quality:
        bonsai = args.recipe.startswith("bonsai-")
        effort = args.effort or ("high" if bonsai else "low")
        report = quality_gate.main([
            "--ae", str(args.ae), "--weights", str(args.weights), "--out", str(args.out),
            "--gpu", str(args.gpu), "--context", str(args.context), "--suite", "engineering",
            "--effort", effort, "--max-tokens", str(args.max_tokens), "--", *args.options
        ], compact=True, recipe=args.recipe)
        append_score(args, report)
        return
    reports = []
    case = workload()
    load_id = secrets.token_hex(8)
    settings = wf.digest([args.gpu, args.context, args.options])
    grants = resource_grants(args.gpu, args.options)
    with launch(args, env=benchmark_environment()) as server:
        identity = doctor.qwen4_receipt(args.weights, server.plan or {})
        if identity:
            print(f'Weights      {identity["quantization"]}')
        for i in range(args.rounds):
            before = server.call("stats") if i else None
            report = exercise(server, since=before, case=case)
            if i:
                report["startup_s"] = 0.0
            report.update(identity, round=i+1, rounds=args.rounds, load_id=load_id,
                          load_phase="resident" if i else "new", settings_sha256=settings, grants=grants)
            reports.append(report)
            print_summary(report)
            sys.stdout.flush()
    devices = report_devices(args.ae, reports[0]["plan"])
    weights = quality_gate.weight_identities(args.weights)
    exe = wf.identity(args.ae, True)["sha256"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for path, report in zip(paths, reports):
        report.update(recipe=args.recipe, weights=weights, devices=devices, exe_sha256=exe)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        append_score(args, report)


def print_summary(report):
    phase = "same process, repeated inputs" if report["round"] > 1 else f'new process, load {report["startup_s"]:.2f} s'
    print(f'Round        {report["round"]}/{report["rounds"]} ({phase})')
    summary = report["summary"]
    for key in ("fresh_tps", "follow_tps", "decode_tps"):
        speed = summary[key]
        print(f"{key:12s} {speed:.1f} tok/s" if speed is not None else f"{key:12s} n/a")
    print(f"TTFT median  {median(summary['first_ms']):.0f} ms / {median(summary['follow_ms']):.0f} ms")
    print(f"6 turns      {summary['total_s']:.2f} s, {summary['generated']} output tokens")
    print(f"Engine       prefill {summary['prompt_ms']:.0f} ms, decode {summary['decode_ms']:.0f} ms")
    if summary.get("decode_ple_ms"):
        print(f"Decode PLE   {summary['decode_ple_ms']:.1f} ms across six turns")
    if summary["fresh_ple_read_ms"]:
        print(f"Review PLE   {summary['fresh_ple_read_ms']:.1f} ms across three initial requests")
    print(f"JSON check   {summary['grade']}, {summary['correct']}/8 fields")
    if summary["truncated"]:
        print("Output limit reached:", ", ".join(summary["truncated"]))
    if hit := sum(summary["fresh_cached"]):
        print(f"Initial requests reused {hit} cached tokens")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as error:
        raise SystemExit(f"ae: {error}") from None
