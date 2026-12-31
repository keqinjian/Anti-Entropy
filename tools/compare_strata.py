"""Compare a native Qwen4 Strata pack and the corresponding GGUF in AE."""
import argparse
import json
import os
import re
import shutil
from pathlib import Path
import subprocess
import threading
import time

from compare_engines import MATMUL_MODES, compare_samples, elapsed, identity, sha, prepare_review, review_options, review_result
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
        if line.startswith("T "):
            received.append(int(line.split()[1]))
            stamps.append(now)
        if line.startswith("ERR"):
            raise RuntimeError(line[:160])
        if line.startswith("DONE "):
            break
    else:
        raise RuntimeError("Strata exited without DONE")
    fields = line.split()
    sampled, n = map(int, fields[1:3])
    accepted, offered, reused = map(int, fields[6:9])
    if reused or n != len(ids) or sampled != len(received) or not received:
        raise RuntimeError(f"unexpected prompt or stream ({len(received)} T events): {line}")
    ttft = elapsed(begin, stamps[0])
    decode = elapsed(stamps[0], stamps[-1])
    return received, dict(prompt_tokens=n, sampled_tokens=sampled, finish=fields[5],
                ttft_ms=ttft, prefill_tps=n * 1000 / ttft,
                decode_tps=(sampled - 1) * 1000 / decode if decode else None,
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
    parser.add_argument("--gpu", type=int, required=True, help="CUDA PCI-order index")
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
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.gpu),
               OMP_NUM_THREADS=str(a.cores))
    check_benchmark_host()
    host = json.loads(subprocess.check_output([a.ae, "devices"], env=env, timeout=30))
    if len(host["devices"]) != 1:
        raise RuntimeError("expected one CUDA device")
    print(host["devices"][0], flush=True)
    if smi := shutil.which("nvidia-smi"):
        check_benchmark_host()
        version = subprocess.run([smi, "--id=" + host["devices"][0]["pci"],
                                  "--query-gpu=driver_version", "--format=csv,noheader"],
                                 env=env, capture_output=True, timeout=10)
        if not version.returncode:
            host["driver"] = version.stdout.decode().strip()
    shards = sorted((a.data / "weights").glob("*.gguf"))
    pack = a.data / "pack"
    conversions = json.loads((pack / "conversions.json").read_text(encoding="utf8"))
    if len(shards) != 2 or conversions["source_shards"] != [
            dict(name=p.name, size=p.stat().st_size) for p in shards]:
        raise RuntimeError("expected two source GGUF shards matching the pack manifest")
    changed = [row for row in conversions["tensors"] if not row["exact"]]
    report = dict(format="ae.compare.strata.v1", status="different-contract",
                  protocol="Fresh processes, first request, engines keep internal warmups. AE CLI timings, Strata GEN wire "
                           "first token and subsequent T events. Strata FP16 KV and pack conversions.",
                  host=host, gpu_pci_index=a.gpu, ae_matmul=a.matmul or 'strict', cores=a.cores, context=a.context, window=a.window,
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
