# Explicit shared-KV-head CPU GQA experiment

This optional operator consumes the same normalized Q/gate and committed FP32
K/V as the scalar host reference. It does not change any runtime dispatch or
default strategy. It does not read model files, own cache state, allocate
scratch, or create its own crew. Standard Workers dispatch may allocate a
small callable wrapper; the kernel owns no dynamic data buffers. Shape support is limited to the already
specified Qwen4 (16 Q / 2 KV / 256 channels) and Flash Next (24 / 2 / 256)
geometries; other valid shapes still have the scalar host path.

Each SIMD dot lane is a separate query head sharing the same KV head. Each
head keeps the scalar reference's increasing channel FMA order; V accumulation
similarly keeps the increasing logical token FMA order. This is not a claim of
bitwise agreement with CUDA warp reductions or the Flash strict path.
Modes are explicit: `shared4`, `shared8` (Flash split 8+4), or `shared12`
(Flash whole group). They require existing AVX2/FMA and OS-state detection;
unsupported explicit requests fail. No silent fallback changes a resource
budget. Nonfinite scores/results and cancellation invalidate the output;
the caller must discard it, and every participating worker is joined before
return or throw.

The caller prices its scratch with `gqa_host_scratch_floats`: one shared array
of visible token slots, and a private float range for each active worker
(one score per token in scalar mode, or tile*(visible+dim) in shared mode).
This bound includes padded space for a short final tile (8+4). Neither a
full-history score bank nor one bank per sequence row is needed. The caller
may provide a smaller crew than the pool and can reuse the scratch between
sequential calls.

## Build and offline validation

With C++20 and an x86 compiler, build the portable dispatcher separately
from the ISA-specific translation unit; do not use AVX2 flags for the
portable production dispatcher. On a non-x86 host compile the AVX2 file
without x86 flags (its guarded stub refuses that mode).

```sh
g++ -O3 -std=c++20 -ffp-contract=off -pthread -Isrc -c src/backends/cpu_attention_host.cpp -o /tmp/gqa-host.o
g++ -O3 -std=c++20 -ffp-contract=off -pthread -mavx2 -mfma -Isrc -c src/backends/cpu_attention_avx2.cpp -o /tmp/gqa-avx2.o
g++ -O3 -std=c++20 -ffp-contract=off -pthread -Isrc tests/cpu_attention_host.cpp /tmp/gqa-host.o /tmp/gqa-avx2.o -o /tmp/gqa-test
/tmp/gqa-test
g++ -O3 -std=c++20 -ffp-contract=off -pthread -Isrc tests/cpu_attention.cpp -o /tmp/gqa-reference-test
/tmp/gqa-reference-test
```

The CMake CPU test configuration builds `ae_cpu_attention_host_test` and
registers `cpu_attention_host`; the independent `ae_gqa_host_bench` target
is excluded from the default build. Only `cpu_attention_avx2.cpp` gets
`-mavx2;-mfma` (or MSVC `/arch:AVX2`) on x86. Keep fast-math disabled.

## Paired measurement

`tools/gqa_host_bench.cpp` exercises the actual host entry point on synthetic
data. It uses the native physical-core budget and one caller-owned worker
pool for all modes, refuses unavailable cores, and checks arrays and a
runtime reserve against the requested/free RAM before allocating. This is
not an OS RSS limit. Run from an idle host separately for each core count:

```sh
cmake -S . -B out/cpu -DAE_CUDA=OFF -DAE_SERVER=OFF -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build out/cpu --target ae_cpu_attention_host_test ae_gqa_host_bench
ctest --test-dir out/cpu --output-on-failure -R cpu_attention_host
out/cpu/ae_gqa_host_bench --cores 1 --ram-mib 256 > gqa-1.csv
out/cpu/ae_gqa_host_bench --cores 2 --ram-mib 256 > gqa-2.csv
out/cpu/ae_gqa_host_bench --cores 4 --ram-mib 256 > gqa-4.csv
```

The scalar dispatcher in a generic portable build may lower `std::fma`
to a library call; that speedup is not solely shared-KV reuse. To isolate
the lane/traffic advantage, on a confirmed AVX2/FMA host only, repeat with
the dispatcher compiled using the same `-mavx2 -mfma` flags, and label this
as a same-ISA experiment (not a portable binary). Use the same CPU mask,
input shapes, samples, seeds, and thread pool. The benchmark rotates mode
order, measures wall time including slot preparation, checks every output
against its scalar path, and reports median, nearest-rank P95, paired
speed ratios, physical/logical context, active workers, and scratch bytes.
A whole-KV tile may leave some allowed workers idle; the scalar comparison
uses that same CPU budget but can engage more independent heads. A failed
comparison or refusal exits nonzero; do not interpret earlier partial rows
as complete evidence. No generated report belongs in the repository.

For sparse long histories, only the selected logical groups and incomplete
tail are read. 262143 logical positions use compact reversed physical page
mapping to demonstrate sparse addressing; this is not a full KV-cache
benchmark, and a plateau in visible tokens is expected. No result predicts
model tokens/sec or GPU speed. Short context and short batches can be
dispatch-bound; evaluate paired evidence before choosing a tile or enabling
any default.

## Initial evidence (not a default selection rule)

Offline virtual EPYC 9V74, same-ISA FMA baseline, two seeds, fixed per-run
CPU budget, 1/2/4 workers. At 2048 visible tokens, paired medians across
seeds: Qwen shared8 ~5.17/5.61/2.90x and Flash shared12
~7.75/5.41/3.53x. All output bits match the scalar host reference.
At 2 workers, including shared slots, Qwen shared8 prices 163,840 B
and Flash shared12 237,568 B versus 32,768 B scalar.
CPU scheduling noise is visible in P95; whole-KV tiles can underuse a
4-core crew. Context 1 can regress, and no automatic mode selection is
introduced. The same-ISA comparison is the useful SIMD evidence;
portable-vs-SIMD speedups include library FMA overhead.
