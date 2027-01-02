# Experimental Qwen4 layer observation

Build the trial-only diagnostic with `-DAE_QWEN_OBSERVE=ON`.
The default build compiles out the recording and worker timing hooks.
This does not enable another production execution mode or change precision.

Use the **same exact local GGUF shards**, actual comma-separated input token
IDs (including any template tokens), explicit resources and window of 1–16.
For example, on a host with enough resources for resident weights:

    cmake -S . -B build/observe -DAE_QWEN_OBSERVE=ON -DAE_CUDA=ON
    cmake --build build/observe --target ae_cpu_qwen_trial ae_qwen_observe_gpu
    build/observe/ae_cpu_qwen_trial WEIGHTS --tokens-file ids.txt --cores 8 --ram-mib 65536 --context 4096 --window 16 --max-tokens 1 --observe-pos 2909,2910 --observe-file cpu.jsonl
    build/observe/ae_qwen_observe_gpu WEIGHTS --tokens-file ids.txt --gpu 0 --cores 8 --ram-mib 65536 --vram-mib 65536 --pinned-mib 2048 --context 4096 --window 16 --observe-pos 2909,2910 --observe-file gpu.jsonl
    python tools/qwen_observe_diff.py cpu.jsonl gpu.jsonl

Specify a new output path each time; do not concurrently share that path
between processes (the existence check is not an atomic reservation).
Positional tracing requires --max-tokens 1 on the CPU, and every selected
position must be in the actual input. Positions are zero-based materialized
token rows, not generated-token indices. Select at most eight positions.
To compare a subsequent decode step, append the **same actual token IDs** to
both inputs and run again: this is fixed teacher-forced prefill, not a claim
that original streaming decode or graph execution is identical. The GPU tool
supports one resident CUDA stage, Strict/eager with FP32 KV, window <=16 only.
It checks the CUDA pause marker and preflights the plan before weight loading.
It does not force the existing operator-probe path or change the arithmetic selection.
It synchronizes the actual producer stream to read selected rows, so no
observed throughput should be compared with ordinary inference.

The trace stores a non-cryptographic hash of actual prompt IDs, selected
prefixes and each full FP32 vector's bits, plus full norm, finite count, and
64 evenly spread coordinates. The first sampled difference is **not** the
first differing full-vector coordinate. An unchanged hash is not a proof of
bit equality; model variant, byte count and shard count are checked, but
identity of the full model is not verified without reading weights. Experts
are reported in selected rank order; QSA groups are reported in logical ID
order or marked dense. Kept/rejected score cutoff is from actual selection,
not a recomputation using alternate arithmetic. Compare selection changes
alongside the earlier numerical boundary rather than treating a hash
difference alone as material rank divergence. The trace contains diagnostic
activation and token-derived information: keep real inference traces local.

To profile CPU timing separately, omit positional and token trace flags:

    build/observe/ae_cpu_qwen_trial WEIGHTS --tokens-file ids.txt --cores 8 --ram-mib 65536 --context 4096 --window 16 --max-tokens 1 --observe-timing --observe-file timing.jsonl

The ledger separates prefill and decode per layer, including embedding and
head. Read, PLE, matrix, recurrence, QSA, routed expert work, shared expert work
and worker dispatch/join are inclusive wall-clock measurements. The routed
category includes packing and scattering; the shared category includes its
three projections and activation; final mixture reduction is outside both.
File read excludes the separate PLE row-read timer; both expert categories
contain their own matrix and file reads. The residual layer time is not
a separately timed trunk kernel. Worker join can include useful computation and
overlap. Do not add categories into a purported exclusive critical path.
This opt-in trace has timing overhead and is not a throughput benchmark.
CPU-only build/fixtures do not validate CUDA execution or real model output.
