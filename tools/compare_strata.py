"""Compare a native Qwen4 Strata pack and the corresponding GGUF in AE."""
import argparse
import json
import math
import os
import re
from pathlib import Path
import subprocess
import threading
import time

if __package__:
    from .compare_engines import (GPU_HELP, MATMUL_MODES, compare_samples, comparison_device, elapsed,
                                  identity, prepare_review, review_options, review_result, sha)
    from .gguf_files import model_files
    from .local_service import check_benchmark_host
else:
    from compare_engines import (GPU_HELP, MATMUL_MODES, compare_samples, comparison_device, elapsed,
                                 identity, prepare_review, review_options, review_result, sha)
    from gguf_files import model_files
    from local_service import check_benchmark_host

clock = time.perf_counter


def ids_hash(ids):
    return sha(",".join(map(str, ids)).encode("ascii"))


def run_ae(a, env, *, weights=None):
    args = ["run", str(weights or a.data / "weights"), "--gpu", "0", "--cores", str(a.cores),
            "--context", str(a.context), "--window", str(a.window), "--sgemm",
            "--temperature", "0", "--effort", "off", "--seed", "1",
            "--prompt-file", str(a.prompt_file), "--max-tokens", str(a.max_tokens),
            "--trace-input"]
    if b"--trace-output" in subprocess.check_output([a.ae, "--help"], env=env, timeout=10):
        args.append("--trace-output")
    if a.ram_mib is not None:
        args += ["--ram-mib", str(a.ram_mib)]
    if a.matmul:
        args += ["--matmul", a.matmul]
    if a.projection_cache_mib:
        args += ["--projection-cache-mib", a.projection_cache_mib]
    if a.mtp:
        args += ["--mtp", str(a.depth)]
    check_benchmark_host()
    start = clock()
    p = subprocess.run([a.ae, *args], capture_output=True, timeout=a.timeout, env=env)
    duration = elapsed(start, clock())
    if p.returncode:
        raise RuntimeError(p.stderr[-1000:].decode(errors="replace"))
    rows = [json.loads(line) for line in p.stderr.splitlines() if line.startswith(b"{")]
    ids = next(r["input_ids"] for r in rows if "input_ids" in r)
    stats = next(r for r in rows if "finish" in r)
    if len(ids) != stats["prompt_tokens"]:
        raise RuntimeError("AE input count changed")
    samples = next((r["output_ids"] for r in rows if "output_ids" in r), None)
    return ids, samples, dict(engine="Anti-Entropy", sgemm=True, metrics=stats,
                     plan=next(r for r in rows if "stages" in r),
                     **review_result(a, p.stdout, stats["finish"]),
                     process_exit_ms=duration, visible_sha256=sha(p.stdout.removesuffix(os.linesep.encode()).replace(b"\r\n", b"\n")))


def decode_text(tokenizer, output):
    vocab = json.loads((tokenizer / "vocab.json").read_text(encoding="utf8"))
    pieces = {i: s for s, i in vocab.items()}
    # Inverse GPT-2 byte alphabet in the converted Qwen4 vocabulary.
    direct = {*range(33, 127), *range(161, 173), *range(174, 256)}
    remapped = {i + 256: b for i, b in enumerate(sorted(set(range(256)) - direct))}
    data = "".join(pieces[i] for i in output if i not in (248044, 248046))
    return bytes(remapped.get(ord(c), ord(c)) for c in data).replace(b"\r\n", b"\n")


def single_request(p, ids, limit):
    command = f"GEN {limit} temperature=0 seed=1 " + ",".join(map(str, ids)) + "\n"
    begin = clock()
    p.stdin.write(command)
    p.stdin.flush()
    received, stamps = [], []
    for line in p.stdout:
        now = clock()
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "T":
            try:
                token = int(fields[1])
            except (IndexError, ValueError) as exc:
                raise RuntimeError("invalid Strata T event") from exc
            if token < 0 or not line.endswith("\n"):
                raise RuntimeError("invalid Strata T event")
            received.append(token)
            stamps.append(now)
            if len(received) > limit:
                raise RuntimeError("Strata exceeded the sampling limit")
        elif fields[0].startswith("ERR"):
            raise RuntimeError(line[:160])
        elif fields[0] == "DONE":
            break
    else:
        raise RuntimeError("Strata exited without DONE")
    if len(fields) < 9 or not line.endswith("\n"):
        raise RuntimeError("incomplete Strata DONE")
    try:
        sampled, n = map(int, fields[1:3])
        prompt_ms, decode_ms = map(float, fields[3:5])
        accepted, offered, reused = map(int, fields[6:9])
    except ValueError as exc:
        raise RuntimeError("invalid Strata DONE fields") from exc
    finish = fields[5]
    # The shared pipe comparison also uses this reader for Maya. Keep the
    # known stop/limit aliases and any trailing DONE fields, not unknown finishes.
    if finish not in ("stop", "eos", "eog", "length", "limit"):
        raise RuntimeError("invalid Strata finish")
    if reused != 0 or n != len(ids) or sampled != len(received) or not 0 < sampled <= limit:
        raise RuntimeError("unexpected Strata prompt, reuse or output count")
    if not 0 <= accepted <= offered:
        raise RuntimeError("invalid Strata draft counts")
    # DONE timings are internal milliseconds, distinct from wire timestamps.
    # compare_qwen divides the internal prompt time to get a second rate.
    if not (math.isfinite(prompt_ms) and prompt_ms > 0
            and math.isfinite(n * 1000 / prompt_ms) and math.isfinite(decode_ms) and decode_ms >= 0):
        raise RuntimeError("invalid Strata DONE timings")
    ttft = elapsed(begin, stamps[0])
    decode = elapsed(stamps[0], stamps[-1])
    return received, dict(prompt_tokens=n, sampled_tokens=sampled, finish=finish,
                ttft_ms=ttft, prefill_tps=n * 1000 / ttft if ttft > 0 else None,
                decode_tps=(sampled - 1) * 1000 / decode if sampled > 1 and decode > 0 else None,
                accepted=accepted, proposed=offered, request_ms=elapsed(begin, now),
                output_ids_sha256=ids_hash(received), done=line.strip())


def strata_args(a, shards):
    # The GEN protocol requires a two-position window even without a drafter.
    args = ["--serve", "--pack", str(a.data / "pack"), "--native", str(shards[0]),
            "--ple-gguf", str(shards[1]), "--expert-profile", str(a.data / "experts.bin"),
            "--expert-cache", "auto", "--prefill", str(a.window), "--ple-io", "ram",
            "--max-context", str(a.context), "--kv", "fp16", "--pool-workers", str(a.cores - 1),
            "--spec", str(a.depth + 1) if a.mtp else "2", "--lookup-max-t", "0", "--suffix-draft", "0", "--vram-reserve-mib", "1024",
            "--conversation-cache-mib", "0"]
    if a.mtp:
        args += ["--mtp", str(a.data / "mtp"), "--mtp-max-t", str(a.depth + 1)]
    return args


def run_strata(a, env, shards, ids):
    args = strata_args(a, shards)
    check_benchmark_host()
    start = clock()
    with a.out.with_suffix(".strata.log").open("wb") as log, subprocess.Popen(
            [a.strata, *args], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=log, text=True, encoding="utf8", errors="replace") as p:
        timer = threading.Timer(a.timeout, p.kill)
        timer.start()
        try:
            for line in p.stdout:
                if line.startswith("READY"):
                    break
            else:
                raise RuntimeError("Strata failed before READY, see the .strata.log file")
            ready_ms = elapsed(start, clock())
            tokens, result = single_request(p, ids, a.max_tokens)
            p.stdin.write("QUIT\n")
            p.stdin.flush()
            p.stdout.read()
            if p.wait() != 0:
                raise RuntimeError("Strata exit failed, see the .strata.log file")
        finally:
            timer.cancel()
            if p.poll() is None:
                p.kill()
    elapsed_ms = elapsed(start, clock())
    log = a.out.with_suffix(".strata.log").read_text(encoding="utf8", errors="replace")
    version = re.search(r"session is up \(engine ([^)]+)", log)
    output = decode_text(a.data / "pack/tokenizer", tokens)
    return tokens, dict(engine="Strata", version=version[1] if version else None, metrics=result,
                visible_sha256=sha(output), args=args, **review_result(a, output, result["finish"]),
                server_ready_ms=ready_ms, process_exit_ms=elapsed_ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ae", "strata", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True, help=GPU_HELP)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--matmul", choices=MATMUL_MODES)
    parser.add_argument("--projection-cache-mib", help="AE projection cache cap per GPU (MiB or auto)")
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--ram-mib", type=int, help="AE host budget in MiB")
    parser.add_argument("--depth", type=int, choices=(1, 2, 3, 4), default=1, help="Draft tokens per step with --mtp")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt-file", type=Path)
    review_options(parser, source)
    a = parser.parse_args()
    prepare_review(a)
    if not a.mtp and a.depth != 1:
        parser.error("--depth requires --mtp")
    if a.cores < 2:
        parser.error("Strata requires at least one pool worker and one host thread")
    env, host, pci_index = comparison_device(a, omit="STRATA_")
    shards = model_files(a.data / "weights")
    pack = a.data / "pack"
    conversions = json.loads((pack / "conversions.json").read_text(encoding="utf8"))
    if len(shards) != 2 or conversions["source_shards"] != [
            dict(name=p.name, size=p.stat().st_size) for p in shards]:
        raise RuntimeError("expected two source GGUF shards matching the pack manifest")
    changed = [row for row in conversions["tensors"] if not row["exact"]]
    report = dict(format="ae.compare.strata.v1", status="different-contract",
                  protocol="Fresh processes, first request, engines keep internal warmups. AE CLI timings, Strata GEN wire "
                           "first token and subsequent T events. Strata FP16 KV and pack conversions.",
                  host=host, gpu_pci_index=pci_index, ae_matmul=a.matmul or 'strict', cores=a.cores, context=a.context, window=a.window,
                  weights=[identity(p) for p in shards], programs=[identity(p, True) for p in (a.ae, a.strata)],
                  pack=[identity(pack / n) for n in ("index.txt", "dense.bin", "conversions.json", "native_experts.txt")],
                  pack_rounded_tensors=len(changed), pack_max_abs_err=max((r["max_abs_err"] for r in changed), default=0),
                  sampling=dict(temperature=0, seed=1, draft=a.mtp, max_tokens=a.max_tokens, effort="off",
                                ignore_eos=False), runs=[])
    if a.mtp:
        report["sampling"]["draft_depth"] = a.depth
    if a.ram_mib is not None:
        report["ae_ram_mib"] = a.ram_mib
    if a.projection_cache_mib:
        report["ae_projection_cache_mib"] = a.projection_cache_mib
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")

    try:
        ids, native, ae = run_ae(a, env)
        report["input_ids_sha256"] = ids_hash(ids)
        report["runs"].append(ae)
        print(ae["engine"], ae["metrics"], flush=True)
        save()
        other_ids, st = run_strata(a, env, shards, ids)
        report["runs"].append(st)
        report["sample_comparison"] = compare_samples(native, other_ids, report["runs"])
        report["same_visible_output"] = ae["visible_sha256"] == st["visible_sha256"]
        print(st["engine"], st["metrics"], flush=True)
        if not a.mtp and any(r["metrics"]["proposed"] for r in report["runs"]):
            raise RuntimeError("unexpected speculation in a no-draft trial")
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
