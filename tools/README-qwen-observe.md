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

CPU traces record the resolved GQA mode and GDN implementation
(`cpu_gqa_mode`, `cpu_gdn_step`), rather than assuming the requested flag
was applied. Comparing different explicit CPU implementations is allowed
and labeled as such; a legacy unlabeled CPU trace is unknown, not assumed
scalar. A CUDA trace has no CPU implementation modes.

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


### Isolate a QSA score/selection difference

Existing complete traces can be analyzed without another model run. This
reports exact scores only for recorded cutoff IDs and interval bounds for
other IDs; it does **not** infer the missing score bank:

    python tools/qsa_observe_replay.py cpu.jsonl gpu.jsonl --cutoff-only --position 2909 --layer 35 --watch 668 182

For a targeted replay, repeat the two commands above on the same exact IDs
and local shards with **one** position (for example `--observe-pos 2909`),
and add `--observe-qsa-layer 35` to both commands. Only sparse positions
2051–4095, layers 3,7,…,39 and window 1–16 are allowed. A separate 1 MiB
diagnostic scratch reserve is deducted once from the smaller of the
original explicit RAM grant and final probed free RAM, before optional
weight residency and planned native scratch. The CPU plan reports the
original requested RAM, reduced native available RAM and an explicit
`diagnostic_reserve_bytes` field; planned peak RAM is the native footprint
exclusive of this reservation. This instrumentation is not for timing comparisons.
Choose the same resource and residency setup with sufficient headroom on
both runs. The trace stores one normalized four-head query, completed
logical pool keys and the actual score bank as exact FP32 bit words. It
does not include future groups or the 0–3 unpooled tail tokens, which do
not participate in selection. **Keep these traces local**; they contain
activations and token-derived data. Do not commit them.

    python tools/qsa_observe_replay.py cpu-replay.jsonl gpu-replay.jsonl --watch 668 182

The offline comparer first verifies the actual top-512 ID set and cutoff
against the observed score vector using descending score, ascending ID
tie order. It then crosses the CPU and GPU normalized query and pool
operands, using serial FP32 FMA, the 32-lane short-tile warp reduction with
separate/fused head scaling, and an FP64 reference. The native GPU short
selector uses the same descending shuffle tree; compiler fusion of the
head scale is tested, not presumed. `same_input_actual_score_difference`
must be zero in the matching FP32 model before attributing a real observed
change to the counterfactual. A non-matching score model leaves the score
arithmetic unresolved. Fixed operands let you separate a ranking issue,
reduction sensitivity and preparation differences; prepared operands
alone cannot identify a specific earlier projection, RMS, RoPE, pooled
history error or their interactions. The ordinary trace comparator still
checks all layer boundaries and accepts a bounded replay record only when
explicitly requested.
