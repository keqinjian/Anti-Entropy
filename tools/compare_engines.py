"""Cold single-request comparison. Reuses input IDs, never cached answers."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

if __package__:
    from .gguf_files import model_files
    from .local_service import check_benchmark_host, cuda_order, visible_ids
else:
    from gguf_files import model_files
    from local_service import check_benchmark_host, cuda_order, visible_ids

clock = time.perf_counter
MATMUL_MODES = ('strict', 'boost', 'compensated', 'compensated4', 'mixed3-tail', 'staged', 'cascade', 'progressive', 'guarded', 'fast')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def identity(path, full=False):
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as f:
        if full:
            for block in iter(lambda: f.read(4 << 20), b""):
                h.update(block)
        else:
            for at in (0, size // 2, max(0, size - (1 << 20))):
                f.seek(at)
                h.update(f.read(1 << 20))
    return {"name": path.name, "bytes": size,
            "sha256" if full else "sampled_sha256": h.hexdigest()}


def compare_samples(a, b, runs):
    # Store no reversible sequences. A matching prefix is diagnostic only.
    if not a or not b or any(len(tokens) != row["metrics"]["sampled_tokens"]
                            for tokens, row in zip((a, b), runs)):
        return None
    prefix = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return {"shared_prefix_tokens": prefix, "identical": a == b, "counts": [len(a), len(b)]}


def review_options(parser, sources):
    sources.add_argument("--review-case", type=int, help="Run a graded repository + CI review")
    parser.add_argument("--source-rev", help="Git revision for review materials")
    parser.add_argument("--review-set", choices=("tools", "service", "extended"), default="tools",
                        help="Repository material for --review-case (roughly 9K, 32K or 104K tokens)")


def review_tools():
    # Load on demand because workflow_bench also uses the identities defined here.
    if __package__:
        from . import workflow_bench
    else:
        import workflow_bench
    return workflow_bench


def prepare_review(a):
    if a.review_case is None:
        return
    context = None
    if a.review_set != "tools":
        if __package__:
            from .session_bench import material
        else:
            from session_bench import material
        context = material(a.source_rev, a.review_set == "extended")
    a.case = review_tools().fixtures(a.review_case, a.source_rev, material=context, inline_ci=True)
    a.prompt_file = a.out.with_suffix(".review.txt")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.prompt_file.write_bytes(a.case[1].encode())


def review_result(a, text, finish):
    if a.review_case is None:
        return {}
    content = text.decode('utf-8', errors='replace')
    stop = finish in ("stop", "eos", "eog")
    ok = stop and review_tools().grade("review", dict(content=content), "stop", a.case)
    return dict(review=dict(seed=a.review_case, corpus=a.review_set, source_rev=a.source_rev, passed=ok,
                            characters=len(content.strip())))


def cli(a, prompt, env):
    exe = str(a.ae)
    help_text = subprocess.check_output([exe, "--help"], env=env, timeout=10)
    command = [exe, "run", str(a.weights), "--gpu", "0", "--cores", str(a.cores),
               "--context", str(a.context), "--window", str(a.window), "--temperature", "0",
               "--seed", "1", "--effort", a.effort]
    if a.ram_mib is not None:
        command += ["--ram-mib", str(a.ram_mib)]
    if a.sgemm:
        command.append("--sgemm")
    if a.matmul:
        command += ["--matmul", a.matmul]
    if a.projection_cache_mib:
        command += ["--projection-cache-mib", a.projection_cache_mib]
    if a.prompt_file and b"--prompt-file" in help_text:
        command += ["--prompt-file", str(a.prompt_file)]
    else:
        command += ["--prompt", prompt]

    def parse(data):
        return [json.loads(line) for line in data.splitlines() if line.startswith(b"{")]

    if b"--trace-output" in help_text:
        command.append("--trace-output")
    if b"--trace-input" in help_text:
        command += ["--trace-input"]
        trace = []
    else:
        # Older builds also trace full-vocabulary scores. Use a separate run.
        check_benchmark_host()
        run = subprocess.run(command + ["--trace", "--max-tokens", "1"], env=env,
                             capture_output=True, timeout=a.timeout)
        if run.returncode:
            raise RuntimeError(run.stderr[-500:].decode(errors="replace"))
        trace = parse(run.stderr)

    original = bytearray()
    first = None

    def consume(pipe):
        nonlocal first
        while piece := pipe.read1(4096):
            if first is None and piece.strip():
                first = clock()
            original.extend(piece)

    with tempfile.TemporaryFile() as stderr:
        check_benchmark_host()
        begin = clock()
        with subprocess.Popen(command + ["--max-tokens", str(a.max_tokens)], env=env,
                              stdout=subprocess.PIPE, stderr=stderr) as child:
            reader = threading.Thread(target=consume, args=(child.stdout,))
            reader.start()
            try:
                code = child.wait(timeout=a.timeout)
            finally:
                if child.poll() is None:
                    child.kill()
                reader.join()
            finished = clock()
        stderr.seek(0)
        data = stderr.read()
    if code:
        raise RuntimeError(data[-500:].decode(errors="replace"))
    info = parse(data)
    ids = next(r["input_ids"] for r in trace + info if "input_ids" in r)
    stats = next(r for r in info if "finish" in r)
    if len(ids) != stats["prompt_tokens"]:
        raise RuntimeError("Anti-Entropy input count changed")
    samples = next((r["output_ids"] for r in info if "output_ids" in r), None)
    return ids, samples, {
        "engine": "Anti-Entropy", "status": "measured",
        "plan": next(r for r in info if "stages" in r),
        "process_exit_ms": elapsed(begin, finished), "process_to_visible_ms": elapsed(begin, first),
        "visible_sha256": sha(bytes(original).removesuffix(os.linesep.encode()).replace(b"\r\n", b"\n")),
        **review_result(a, original, stats["finish"]),
        "timing_source": "CLI stats without sample trace", "metrics": stats,
    }


def repeat_ae(a, prompt, expected, env):
    """Warm the native HTTP path with the exact file bytes used by the CLI."""
    from local_service import launch
    from throughput_service import sample

    options = ['--no-prefix-cache', '--seed', '1', '--window', str(a.window), '--cores', str(a.cores)]
    if a.sgemm:
        options.append('--sgemm')
    if a.matmul:
        options += ['--matmul', a.matmul]
    if a.projection_cache_mib:
        options += ['--projection-cache-mib', a.projection_cache_mib]
    if a.ram_mib is not None:
        options += ['--ram-mib', str(a.ram_mib)]
    args = argparse.Namespace(ae=a.ae, weights=a.weights, gpu=0, context=a.context, options=options)
    readings = []
    with launch(args, env=env) as server:
        for _ in range(2):
            stream = sample(server, 0, threading.Barrier(1), a.max_tokens, False, prompt)
            row = server.call('requests')['recent'][0]
            if (row['id'] != stream['id'] or row['input_tokens'] != expected['metrics']['prompt_tokens']
                    or row['cached_tokens'] or row['proposed'] or row['output_tokens'] != stream['output_tokens']):
                raise RuntimeError('unexpected input, output accounting, cache hit or draft on HTTP repeat')
            fields = ('input_tokens', 'output_tokens', 'cached_tokens', 'prefill_tps', 'decode_tps',
                      'model_first_ms', 'prompt_ms', 'decode_ms', 'queue_ms', 'total_ms',
                      'prefill_dense_rows', 'prefill_expert_rows', 'expert_h2d_bytes', 'handoff_wire_bytes')
            readings.append(dict(request_ms=elapsed(stream['start'], stream['end']),
                                 request_to_visible_ms=stream['first_ms'], visible_sha256=stream['output_sha256'],
                                 metrics=dict(finish=stream['reason'], **{k: row[k] for k in fields if k in row})))
    if a.review_case is not None:
        for row in readings:
            if row['visible_sha256'] == expected['visible_sha256'] and row['metrics']['finish'] == 'stop':
                row['review'] = expected['review']
            else:
                row['review'] = dict(passed=False, reason="unverified_http_response")
    return dict(first=readings[0], warm=readings[1],
                matches_cli=all(r['visible_sha256'] == expected['visible_sha256'] for r in readings))


def elapsed(start, finish):
    return None if finish is None else (finish - start) * 1000


def stream_completion(port, ids, a, launched, ready):
    payload = dict(prompt=ids, n_predict=a.max_tokens, temperature=0, top_k=1, top_p=1,
                   repeat_penalty=1, seed=1, stream=True, return_tokens=True, cache_prompt=False)
    body = json.dumps(payload)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=a.timeout)
    first = None
    content = bytearray()
    samples = []
    final = None
    begin = clock()
    try:
        conn.request("POST", "/completion", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.read(512).decode(errors="replace"))
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            item = json.loads(line[5:])
            samples.extend(item.get("tokens") or [])
            piece = item.get("content", "")
            if first is None and piece.strip():
                first = clock()
            content.extend(piece.encode())
            if item.get("stop"):
                final = item
                break
        end = clock()
    finally:
        conn.close()
    if not final:
        raise RuntimeError("llama-server did not finish the stream")
    timing = final["timings"]
    prompt, n = timing["prompt_n"], timing["predicted_n"]
    if prompt != len(ids) or final.get("truncated") or timing.get("cache_n", 0):
        raise RuntimeError("llama-server reused or changed input")
    return samples, {
        "engine": "llama.cpp", "status": "measured", "timing_source": "/completion timings",
        "server_ready_ms": elapsed(launched, ready), "process_to_final_ms": elapsed(launched, end),
        "request_ms": elapsed(begin, end), "request_to_visible_ms": elapsed(begin, first),
        "process_to_visible_ms": elapsed(launched, first),
        **review_result(a, content, final.get("stop_type")),
        "visible_sha256": sha(bytes(content).replace(b"\r\n", b"\n")), "timings": timing,
        "metrics": {"finish": final.get("stop_type"), "prompt_tokens": prompt,
                    "sampled_tokens": n, "prefill_tps": 1000 * prompt / timing["prompt_ms"],
                    "decode_tps": 1000 * (n-1) / timing["predicted_ms"] if n>1 else None},
    }


def llama(a, first_shard, ids, env):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [str(a.llama), "--host", "127.0.0.1", "--port", str(port), "--offline",
           "--no-mmproj", "--no-webui", "--no-warmup", "--no-cache-prompt",
           "--no-context-shift", "-m", str(first_shard), "--threads-http", "1",
           "-t", str(a.cores), "-tb", str(a.cores), "-c", str(a.context),
           "-b", str(a.window), "-ub", str(a.window), "-np", "1",
           "-ngl", "all", "-ot", "per_layer_token_embd.weight=CPU"]
    if not a.llama_native:
        cmd += ["-ctk", "f32", "-ctv", "f32", "-fa", "off"]
    with tempfile.TemporaryFile() as log:
        check_benchmark_host()
        begin = clock()
        with subprocess.Popen(cmd, env=env, stdout=log, stderr=log) as child:
            try:
                while clock() - begin < a.timeout:
                    if child.poll() is not None:
                        log.seek(0)
                        raise RuntimeError(log.read()[-700:].decode(errors="replace"))
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
                    try:
                        conn.request("GET", "/health")
                        response = conn.getresponse()
                        ready = response.status == 200
                        response.read()
                    except OSError:
                        ready = False
                    finally:
                        conn.close()
                    if ready:
                        samples, result = stream_completion(port, ids, a, begin, clock())
                        if a.llama_repeat:
                            _, repeat = stream_completion(port, ids, a, begin, clock())
                            result["warm_diagnostic"] = {k: repeat[k] for k in
                                ("request_ms", "request_to_visible_ms", "metrics", "timings", "visible_sha256", "review")
                                if k in repeat}
                        return samples, result
                    time.sleep(.1)
                raise TimeoutError("llama-server startup exceeded limit")
            finally:
                if child.poll() is None:
                    child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()


GPU_HELP = "GPU index within CUDA_VISIBLE_DEVICES, otherwise PCI bus order"


def comparison_device(a, *, omit=()):
    """All engines see the same single device, within the caller's allocation."""
    if a.gpu < 0:
        raise ValueError("--gpu must be non-negative")
    selected, = visible_ids([a.gpu])
    order = cuda_order() if "CUDA_VISIBLE_DEVICES" in os.environ else "PCI_BUS_ID"
    env = {k: v for k, v in os.environ.items() if not k.startswith(omit)}
    env.update(CUDA_DEVICE_ORDER=order, CUDA_VISIBLE_DEVICES=selected, OMP_NUM_THREADS=str(a.cores))
    check_benchmark_host()
    host = json.loads(subprocess.check_output([a.ae, "devices"], env=env, timeout=30))
    if len(host["devices"]) != 1:
        raise RuntimeError("expected one CUDA device")
    card = host["devices"][0]
    card.pop("uuid", None)
    print(f"GPU {a.gpu} [{card['pci']}] {card['name']}", flush=True)
    if smi := shutil.which("nvidia-smi"):
        check_benchmark_host()
        info = subprocess.run([smi, "--id=" + card["pci"],
                               "--query-gpu=driver_version", "--format=csv,noheader"],
                              capture_output=True, env=env, timeout=10)
        if info.returncode == 0:
            host["driver"] = info.stdout.decode().strip()
    pci_index = int(selected) if order == "PCI_BUS_ID" and selected.isdecimal() else None
    return env, host, pci_index


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ae", "llama", "weights", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--gpu", type=int, required=True, help=GPU_HELP)
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--matmul", choices=MATMUL_MODES)
    p.add_argument("--sgemm", action="store_true", help="Use the cuBLAS prefill executor")
    p.add_argument("--projection-cache-mib", help="AE projection cache cap per GPU (MiB or auto)")
    p.add_argument("--window", type=int, default=128)
    p.add_argument("--effort", choices=("off", "low", "high", "xhigh"), default="off")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--full-hash", action="store_true", help="Read every weight byte before loading")
    p.add_argument("--ram-mib", type=int, help="AE host memory budget, including optional PLE mapping")
    p.add_argument("--llama-native", action="store_true", help="Let llama.cpp choose KV and attention defaults")
    p.add_argument("--llama-repeat", action="store_true", help="Repeat on the warm server without prompt caching")
    p.add_argument("--warm-pair", action="store_true", help="Also repeat both local HTTP services without caching")
    p.add_argument("--import-strata", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--prompt-file", type=Path)
    review_options(p, source)
    a = p.parse_args()
    if a.matmul not in (None, 'strict') and not a.sgemm:
        p.error("experimental --matmul requires --sgemm")
    if a.projection_cache_mib and not a.sgemm:
        p.error("projection caching requires --sgemm")
    if a.gpu < 0 or min(a.cores, a.context, a.window, a.max_tokens, a.timeout) < 1:
        p.error("invalid device or nonpositive limit")
    if a.warm_pair:
        if a.effort != 'off':
            p.error("--warm-pair uses visible responses with effort off")
        a.llama_repeat = True
    if a.out.suffix != ".json":
        p.error("--out must be a JSON report path")
    prepare_review(a)
    return a


def main():
    a = arguments()
    a.ae, a.llama = a.ae.resolve(strict=True), a.llama.resolve(strict=True)
    shards = model_files(a.weights)
    prompt = a.prompt if a.prompt is not None else a.prompt_file.read_bytes().decode("utf-8-sig")
    env, host, pci_index = comparison_device(a, omit="LLAMA_ARG_")
    check_benchmark_host()
    version = subprocess.check_output([a.llama, "--version"], env=env,
                                      stderr=subprocess.STDOUT, timeout=30).decode(errors="replace").strip()
    report = {
        "format": "ae.compare.v1", "status": "inconclusive", "host": host,
        "gpu_pci_index": pci_index, "ae_matmul": a.matmul or "strict", "cores": a.cores, "sgemm": a.sgemm, "context": a.context, "window": a.window,
        "weights": [identity(p, a.full_hash) for p in shards],
        "programs": [identity(p, True) for p in (a.ae, a.llama)],
        "sampling": {"temperature": 0, "seed": 1, "draft": False, "max_tokens": a.max_tokens,
                     "effort": a.effort, "ignore_eos": False},
        "protocol": "cold process; fresh prompt; no warmup; no MTP; FP32 KV; OS caches retained",
        "llama": {"version": version, "flash_attention": False, "gpu_layers": "all", "ple": "CPU"},
        "runs": [],
    }

    if a.ram_mib is not None:
        report["ae_ram_mib"] = a.ram_mib
    if a.projection_cache_mib:
        report["ae_projection_cache_mib"] = a.projection_cache_mib
    if a.matmul not in (None, 'strict'):
        report["status"] = "different-contract"
    if a.llama_native:
        report["status"] = "different-contract"
        report["protocol"] = "cold process; fresh prompt; no warmup; no MTP; native KV/attention; OS caches retained"
        report["llama"].update(flash_attention="default", kv="default")

    def save():
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")

    save()
    engine = "Anti-Entropy"
    try:
        ids, native, ae = cli(a, prompt, env)
        report["input_ids_sha256"] = sha(",".join(map(str, ids)).encode("ascii"))
        report["runs"].append(ae)
        print(engine, ae["metrics"], flush=True)
        save()
        if a.warm_pair:
            ae['http_diagnostic'] = repeat_ae(a, prompt, ae, env)
            save()
        engine = "llama.cpp"
        other_ids, baseline = llama(a, shards[0], ids, env)
        report["runs"].append(baseline)
        report["sample_comparison"] = compare_samples(native, other_ids, report["runs"])
        print(engine, baseline["metrics"], flush=True)
        report["same_visible_output"] = ae["visible_sha256"] == baseline["visible_sha256"]
        if a.import_strata:
            engine = "Strata"
            other = json.loads(a.import_strata.read_text(encoding="utf8"))
            matched = all(other[k] == report[k] for k in ("weights", "input_ids_sha256", "sampling"))
            report["runs"].append({"engine": engine, "status": "inconclusive" if matched else "different-contract",
                                   "external": True, "record": other})
        save()
    except Exception as error:
        report["status"] = "failed"
        message = "timeout" if isinstance(error, subprocess.TimeoutExpired) else str(error)
        report["runs"].append({"engine": engine, "status": "failed", "error": message})
        save()
        print(f"{engine}: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
