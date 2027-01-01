"""Local, reversible Qwen4 kernel selection. Never starts a model server."""
import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

if __package__:
    from . import bench_ops, benchmark_suite, bunny_compile, local_service
else:
    import bench_ops, benchmark_suite, bunny_compile, local_service

CAPTURE = "weight-slice-v1"
RECEIPT = "receipt.json"


@dataclass(frozen=True)
class Options:
    gpu: int
    cores: int
    matmul: str
    vram_mib: int | None
    ram_mib: int | None

    @property
    def workspace(self):
        return min(x for x in (1024, self.vram_mib, self.ram_mib) if x is not None)


def compile_issue(engine, build=None):
    """A read-only availability check for Studio. Never invoke the compiler."""
    try:
        bunny_compile.toolchain(engine, build)
    except (OSError, ValueError) as error:
        return str(error)
    return ""


def verified_table(engine, receipt):
    """Validate the engine and math contract here. Native code checks GPU,
    driver, runtime, build and actual operator layout before every dispatch."""
    try:
        path = Path(receipt)
        record = json.loads(path.read_text(encoding="utf8"))
        if (record.get("schema") != "ae.opbench.bunny/1" or record.get("capture") != CAPTURE
                or record.get("contracts") != bench_ops.CONTRACTS or not record.get("overrides")
                or record.get("engine_sha256") != bench_ops.digest(Path(engine))):
            return ""
        key = record["table_sha256"]
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            return ""
        table = path.with_name(key + ".ops")
        if table.stat().st_size > 16384 or bench_ops.digest(table) != key:
            return ""
        return str(table.absolute())
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return ""


class Budget:

    def __init__(self, seconds, cancel, observer):
        self.start = time.monotonic()
        self.deadline = self.start + seconds
        self.cancel = cancel
        self.observer = observer

    def check(self, stage=None):
        if self.cancel and self.cancel():
            raise InterruptedError("已取消算子标定。")
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("已用完本轮标定时间。")
        if stage and self.observer:
            self.observer(stage)
        return remaining

    def execute(self, command, *, check=False, capture_output=False, **kw):
        self.check()
        if capture_output:
            kw.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if os.name == "nt":
            startup = subprocess.STARTUPINFO()
            startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startup.wShowWindow = subprocess.SW_HIDE
            kw.update(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP, startupinfo=startup)
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, **kw) as child:
            try:
                while True:
                    try:
                        stdout, stderr = child.communicate(timeout=min(0.5, self.check()))
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if child.poll() is None:
                    local_service.stop_service(child, timeout=2)
        result = subprocess.CompletedProcess(command, child.returncode, stdout, stderr)
        if check:
            result.check_returncode()
        return result


def _sweep(engine, weights, out, options, budget, env, *, artifact=None, trial=None):
    deep = artifact is not None
    bench = engine.with_name("ae_opbench" + engine.suffix)
    if not (engine.is_file() and bench.is_file()):
        raise ValueError("请在同一目录放置同版本的 ae 与 ae_opbench。")
    capacity = options.workspace
    rows = 4096 if capacity >= 1024 else 2048 if capacity >= 768 else 32
    shapes = [2, 3]
    if (options.matmul in ("boost", "guarded") and rows >= 2048 and env.get("AE_Q8_MATRIX") in (None, "auto")):
        shapes += [n for n in (1024, 2048, 3072, 4096) if n <= rows]
        if env.get("AE_Q8_MATRIX") == "auto":
            shapes += [n for n in (1091, 1813, 2189, 3779) if n <= rows]
    else:
        rows = 32
    layers = [0, 3, 6, 15] if deep else [0, 3]
    budget.check("deep" if deep else "quick")
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / RECEIPT
    with tempfile.TemporaryDirectory(dir=out) as temp:
        prompt, table, pending = (Path(temp) / name for name in ("input.txt", "table.ops", RECEIPT))
        # Fixed code + Chinese reading tasks. No prompt, output or hidden
        # state from the user's own conversations is inspected or stored.
        text = "\n".join(question for question, _ in benchmark_suite.tasks())
        prompt.write_bytes(((text + "\n") * 3).encode("utf8"))
        args = argparse.Namespace(bench=bench, weights=weights, prompt=prompt, rows=[rows],
                                  mode="guarded" if options.matmul == "boost" else options.matmul,
                                  layers=layers, gpu=options.gpu, rounds=11 if deep else 7, cores=options.cores,
                                  shapes=shapes, slice=True, both=rows >= 2048, bunny=table, out=pending,
                                  state=False, prefix=0, session=None, temporary=False, source_rev=None,
                                  baseline=None)
        stamps = [p.stat().st_mtime_ns for p in (engine, bench)]
        identity = bench_ops.digest(engine)
        try:
            info = bench_ops.run(args, env=env, execute=budget.execute, quiet=True)
        except SystemExit as error:
            raise ValueError(str(error).strip().splitlines()[-1]) from error
        budget.check()
        if stamps != [p.stat().st_mtime_ns for p in (engine, bench)]:
            raise ValueError("标定过程中引擎发生更新，请重新测量。")
        info.update(engine_sha256=identity, suite=benchmark_suite.SUITE, requested_matmul=options.matmul)
        sm = int(info["binding"].split("/")[1][2:])
        if options.matmul == "boost":
            device = info["runs"][0]["device"].splitlines()
            info["mode"] = next((s.split("=", 1)[1] for s in device if s.startswith("bunny_boost=")), "boost")
        info["skip_q8"] = next((s.split("=", 1)[1] for s in info["runs"][0]["device"].splitlines()
                                if s.startswith("bunny_skip_q8=")), None)
        if artifact:
            if (identity != artifact["artifacts"]["ae"]["sha256"]
                    or info["binary_sha256"] != artifact["artifacts"]["ae_opbench"]["sha256"]
                    or info["binding"].split("/")[-2] != str(artifact["unroll"])):
                raise ValueError("专编产物与算子标定程序不匹配。")
            info["specialization"] = artifact
            # Keep deployment options reproducible without writing executable
            # or model paths into the operator receipt.
            info["trial"] = dict(action=trial[0], options=trial[2:])
        pending.write_text(
            json.dumps(info, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")
        # Publish a content-addressed table before switching the receipt.
        # Interrupted measurements leave the last usable selection intact.
        table.replace(out / (info["table_sha256"] + ".ops"))
        pending.replace(receipt)
    choices = [c for c in info["choices"] if bench_ops.applies(c)]
    selected = verified_table(engine, receipt)
    if choices and not selected:
        raise ValueError("引擎或算子表已变化，请重新标定。")
    return dict(status="ready" if selected else "unchanged", engine=str(engine), receipt=str(receipt),
                table=selected, overrides=len(choices), choices=choices, sm=sm,
                verify_panel=info["verify_panel"], skip_q8=info["skip_q8"],
                measured=sorted({c["op"] for c in info["runs"][0]["records"]}))


def _sample_trial(weights, options):
    args = ["run", str(weights), "--gpu", str(options.gpu), "--cores", str(options.cores),
            "--sgemm", "--matmul", options.matmul, "--projection-cache-mib", "auto",
            "--mtp", "auto", "--max-tokens", "128", "--prompt", "简述异构多卡推理中的数据搬运成本。"]
    if options.vram_mib is not None:
        args += ["--vram-mib", str(options.vram_mib)]
    if options.ram_mib is not None:
        args += ["--ram-mib", str(options.ram_mib)]
    return args


def _specialize(engine, weights, out, options, budget, env, build, sm, trial):
    local_service.check_benchmark_host()
    budget.check("build")
    config = bunny_compile.toolchain(engine, build, env, sm=sm, execute=budget.execute)
    folder = out / "deep"
    folder.mkdir(parents=True, exist_ok=True)
    directory = folder / f"sm{sm}"
    log_path = folder / "build.log"
    try:
        with log_path.open("wb") as log:
            child = bunny_compile.configure(config, directory, sm, env, budget.execute, log)
            jobs = min(options.cores, 6, max(1, (options.ram_mib or 12288) // 2048))
            artifact = bunny_compile.build(directory, 8, jobs=jobs, execute=budget.execute, env=child, log=log)
    except subprocess.CalledProcessError as error:
        raise ValueError(f"本机专编失败，请检查 {log_path}") from error
    if artifact["status"] != "built":
        raise ValueError(artifact["reason"])
    binary = directory / artifact["artifacts"]["ae"]["file"]
    trial = trial or _sample_trial(weights, options)
    result = _sweep(binary, weights, folder, options, budget, child, artifact=artifact, trial=trial)
    # The candidate is intentionally separate from the selected engine.
    # Only full-task validation can justify switching server binaries.
    result["command"] = [str(binary), *trial]
    result["environment"] = {
        k: child[k]
        for k in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "AE_Q8_MATRIX") if k in child
    }
    result["environment"]["AE_BUNNY_OPS"] = result["table"]
    bins = config["nvcc"].parent
    result["runtime_dirs"] = [str(d) for d in (bins, bins / "x64") if d.is_dir()]
    result["build_seconds"] = artifact["build_seconds"]
    result["local_selected"] = any(c["path"] == "local" for c in result["choices"])
    if not result["local_selected"]:
        result.update(status="unchanged", reason="本机专编内核未稳定胜过预编译内核，建议保留原引擎。")
    return result


def _turing(engine, weights, out, options, budget, env):
    """CLI-only whole-model trial. Never publish an approximate path as a bitwise .ops override."""
    if options.matmul != "boost" or not options.vram_mib or not options.ram_mib:
        raise ValueError("图灵实测需要 Boost、显存和 RAM 预算。")
    local_service.check_benchmark_host()
    host = budget.execute([engine, "devices"], env=env, check=True, capture_output=True)
    card = next((d for d in json.loads(host.stdout)["devices"] if d["gpu"] == options.gpu), {})
    if card.get("sm") != 75 or "turing_tensor_device" not in card:
        raise ValueError("当前设备或程序不支持 SM75 实验标定。")
    inputs = Path(__file__).resolve().parents[1] / "docs" / "benchmark-inputs"
    command = [engine, "run", weights, "--gpu", str(options.gpu), "--cores", str(options.cores),
               "--vram-mib", str(options.vram_mib), "--ram-mib", str(options.ram_mib), "--pinned-mib", "128",
               "--context", "2048", "--window", "512", "--ple-source", "file", "--matmul", "boost",
               "--mtp", "0", "--lookup", "0", "--effort", "off", "--temperature", "0", "--seed", "42",
               "--trace-output", "--max-tokens", "128"]
    mma, dp = "AE_TURING_MMA", "AE_TURING_Q5_DP4A"
    runs = []

    def measure(rows, flags):
        budget.check("turing")
        tokens = (inputs / f"turing-prompt-{rows}.txt").read_text(encoding="ascii").strip()
        trial = budget.execute([*command, "--tokens", tokens], env={**env, **flags}, capture_output=True)
        if trial.returncode:
            raise RuntimeError(trial.stderr.decode(errors="replace")[-400:])
        log = {}
        for line in trial.stderr.splitlines():
            if line.startswith(b"{"):
                log.update(json.loads(line))
        if log.get("variant") != "iq3_xxs" or log["prompt_tokens"] != rows or log["prefill_window"] != 512:
            raise ValueError("图灵实测需要 Qwen4 IQ3 和固定 512 行窗口。")
        expert = log["prefill_expert_rows"]
        digits = expert["i8x2"] + expert["i8x3"]
        ids = log["output_ids"]
        if len(ids) != 128 or not log["decode_tps"]:
            raise ValueError("图灵对照需要完整生成 128 个词元。")
        # Compare inference alone. Assembly, model loading and disk cache warming are excluded.
        run = dict(input_tokens=rows, flags=flags, mma_rows=digits, prefill_tps=log["prefill_tps"],
                   decode_tps=log["decode_tps"], total_ms=log["ttft_ms"] + (len(ids)-1)*1000 / log["decode_tps"])
        runs.append(run)
        return run, ids, (log["resident_expert_layers"], log["expert_cache_slots"], log["projection_cache_bytes"])

    def wins(trial, base):
        row, ids, layout = trial
        row["matched"] = ids == base[1] and layout == base[2]
        return (row["matched"] and bool(row["mma_rows"]) == (mma in row["flags"])
                and row["total_ms"] < .97 * base[0]["total_ms"])

    base = measure(512, {})
    best = base
    candidates = [{dp: "1"}]
    if card["turing_tensor_device"]:
        candidates.extend([{mma: "1"}, {mma: "1", dp: "1"}])
    for flags in candidates:
        trial = measure(512, flags)
        if wins(trial, base) and trial[0]["total_ms"] < best[0]["total_ms"]:
            best = trial
    # Reverse order on a second prompt to reject cold-start and single-input wins.
    selected = best[0]["flags"]
    if selected and not wins(measure(1002, selected), measure(1002, {})):
        selected = {}
    recommendation = {name: selected.get(name, "0") for name in (mma, dp, "AE_QWEN_PROMPT_WINDOW")}
    report = dict(status="candidate" if selected else "unchanged", cli_environment=recommendation,
                  sm=75, gpu=options.gpu, engine_sha256=bench_ops.digest(engine), runs=runs,
                  arguments=command[3:], scope="Qwen4 IQ3 standalone Boost CLI")
    out.mkdir(parents=True, exist_ok=True)
    (out / "turing.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf8")
    return report


def calibrate(engine, weights, gpu, out, *, mode="quick", seconds=None, cores=4, vram_mib=None, ram_mib=None,
              matmul="boost", build=None, cancel=None, observer=None, env=None, trial=None):
    """GPU is the ordinal within env's CUDA_VISIBLE_DEVICES, if present."""
    minimum = 1 if mode == "turing" and os.name != "nt" else 2
    if mode not in ("quick", "deep", "turing") or gpu < 0 or cores < minimum:
        raise ValueError(f"请选择 quick、deep 或 turing、有效的 GPU 编号及至少 {minimum} 个 CPU 核心。")
    if matmul not in ("strict", "boost", "staged", "guarded"):
        raise ValueError("请选择 Qwen4 的 strict、boost、staged 或 guarded 计算方案。")
    if seconds is None:
        seconds = 45 if mode == "quick" else 900
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("标定时间必须为正数。")
    budget = Budget(seconds, cancel, observer)
    engine, weights, out = (Path(p).absolute() for p in (engine, weights, out))
    env = local_service.benchmark_environment(env)
    for key in ("AE_BUNNY_OPS", "AE_BUNNY_TRACE"):
        env.pop(key, None)
    options = Options(gpu, cores, matmul, vram_mib, ram_mib)
    result = dict(status="unavailable", engine=str(engine), table="", receipt="", overrides=0, choices=[])
    try:
        budget.check()
        if options.workspace < 512:
            raise ValueError("快速算子标定需要至少 512 MiB 可用显存和 RAM。")
        if mode == "turing":
            result.update(_turing(engine, weights, out, options, budget, env))
        else:
            result = _sweep(engine, weights, out, options, budget, env)
        if mode == "deep":
            result["deep"] = _specialize(engine, weights, out, options, budget, env, build, result["sm"], trial)
    except InterruptedError:
        raise
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        if result["status"] == "unavailable":
            result["reason"] = str(error)
        else:
            result["deep"] = dict(status="unavailable", reason=str(error))
    result["elapsed_ms"] = round((time.monotonic() - budget.start) * 1000)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "weights", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0, help="CUDA ordinal in the current device mask")
    parser.add_argument("--mode", choices=("quick", "deep", "turing"), default="quick",
                        help="turing runs opt-in whole-model Qwen4 IQ3 comparisons for the Boost CLI only")
    parser.add_argument("--matmul", choices=("strict", "boost", "staged", "guarded"), default="boost")
    parser.add_argument("--seconds", type=float, help="wall time budget, including optional compilation")
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--vram-mib", type=int, help="VRAM budget for the probe and generated trial command")
    parser.add_argument("--ram-mib", type=int, help="RAM budget for the probe and generated trial command")
    parser.add_argument("--build", type=Path, help="trusted CMake tree to use as a read-only toolchain hint")
    result = calibrate(**vars(parser.parse_args()))
    print(json.dumps(result, allow_nan=False))
    return int(result["status"] == "unavailable" or result.get("deep", {}).get("status") == "unavailable")


if __name__ == "__main__":
    raise SystemExit(main())
