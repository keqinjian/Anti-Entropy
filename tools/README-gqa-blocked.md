# Blocked CPU host GQA experiment

This is an opt-in operator, not a new runtime policy. It pairs neighboring
query rows and walks their sorted logical-token union. The union is compressed
into contiguous physical KV runs with a row-membership mask. A shared key
channel and value vector serve both rows, within the current head tile. Each
row retains its own score array, peak, denominator and output accumulation;
each FP32 dot, softmax denominator and value FMA follows that row's original
token/channel order. Page aliases still represent distinct logical tokens.
Different causal positions, mixed dense/sparse selections and the incomplete
0–3-token tail are preserved.

`gqa_attention_blocked` admits the existing shared4/shared8 geometries
(Qwen-style 16/2/256 and Flash-size 24/2/256). This is the host reference
arithmetic, **not** the old Flash strict reduction or CUDA bit-equivalence.
The shared12 pair was investigated and rejected (see results below). The
ordinary `gqa_attention_host` and `gqa_attention` calls are not modified.

The caller owns the workspace and existing CPU crew. `gqa_blocked_scratch`
prices the maximum run count and two independent score/query panels per
active worker. A physical run never crosses an unvalidated page; physical
adjacency can merge runs only with the same row membership. The run bound
uses the endpoints of each row's selected-group/dense-page intervals and
is capped by the total visible logical tokens of the pair. The operator
allocates no internal tensor buffers; the existing worker dispatch may
allocate small task bookkeeping, covered by the conservative host reserve.
Structural validation precedes output writes;
arithmetic failures or cancellation require the caller to discard output,
just as for the original host operator. No mutable KV or cursor is owned.

The CPU trial runtime reviewed at #57 head `db52544` materializes a single
normalized query and its selected IDs before each call to attention. To
actually use this experiment it would need a two-row prepared-query/selection
contract and explicit prepriced scratch while preserving existing causal
append, live tail and cursor publication rules. This research does not add
that integration. A single-row decode cannot benefit from sharing another
query's history.

## Reproduce

CPU-only build; no model or GPU required. Use an explicitly granted logical
CPU mask. The tests use the portable scalar host reference for exact output
comparisons; the benchmark compares to the existing shared-head mode, not
to a scalar baseline.

```sh
cmake -S . -B out/cpu -DAE_CUDA=OFF -DAE_SERVER=OFF -DBUILD_TESTING=ON
cmake --build out/cpu --target ae_cpu_attention_blocked_test ae_gqa_blocked_bench --parallel 2
ctest --test-dir out/cpu -R cpu_attention_blocked --output-on-failure
taskset -c 0-1 out/cpu/ae_gqa_blocked_bench --cores 2 --ram-mib 768 --samples 5 --qheads 16 > out/cpu/qwen-pair.csv
taskset -c 0-3 out/cpu/ae_gqa_blocked_bench --cores 4 --ram-mib 768 --samples 5 --tile 4 --qheads 24 > out/cpu/flash-shape-pair.csv
```

Or on x86 Linux compile only the independent sources, keeping the generic
entry points free of AVX2/FMA instructions:

```sh
mkdir -p out/gqa-block
for f in cpu_attention_host cpu_attention_blocked; do
    c++ -std=c++20 -O3 -ffp-contract=off -Isrc -c src/backends/$f.cpp -o out/gqa-block/$f.o
done
for f in cpu_attention_avx2 cpu_attention_blocked_avx2; do
    c++ -std=c++20 -O3 -ffp-contract=off -mavx2 -mfma -Isrc -c src/backends/$f.cpp -o out/gqa-block/$f.o
done
for f in tests/cpu_attention_blocked.cpp tools/gqa_blocked_bench.cpp; do
    c++ -std=c++20 -O3 -ffp-contract=off -Isrc "$f" out/gqa-block/*.o -pthread -o out/gqa-block/$(basename "$f" .cpp)
done
out/gqa-block/cpu_attention_blocked
taskset -c 0-1 out/gqa-block/gqa_blocked_bench --cores 2 --ram-mib 768 --samples 5 --qheads 16
```

The benchmark uses explicitly bounded synthetic banks, compact reversed
physical pages for sparse fixtures, and controlled overlap of 512 selected
complete groups; it is not a measured real-model QSA distribution. The
dense and sparse cases include a one-row control, 3/4-row tiles, long
histories and partial tails. `--tile 4` measures a finer head tile, and
`--qheads` selects a geometry. `--repeats` optionally repeats each paired
sample; group by the full fixture and sample, then take the per-mode
median across repeats before forming the ratio.

The `control` label invokes the exact same original function as
`original`, to make timing noise visible. Warm observations warm the same
mode immediately beforehand. Displaced observations read a separate
128 MiB array before timing; this is a **cache-pressure proxy**, not
guaranteed cold LLC/DRAM, SSD cold start or measured hardware counters.
The RAM argument checks the estimated banks, scratch, output, displacement
array and a conservative per-worker/metadata reserve; it does not change
or guarantee the OS memory limit. The synthetic page identity and both
inputs are fixed between each compared mode.

The independent logical-token union in the benchmark accounts for the
number of visible tokens, union tokens and contiguous runs.
`logical_kv_bytes` is the planned K/V payload scanned by all head tiles
(one read per visible token for each tile in its algorithm); not hardware
traffic. `scratch_bytes` is the allocated caller workspace, excluding
fixed stack/register temporaries. `us_per_union_run` normalizes elapsed
time by the number of union runs; it is not an individual block latency,
as runs vary in length and the original mode has a different traversal.
Report complete paired observations only.

## Research boundary

Initial measurements used a virtual AMD EPYC 9V74 x86 host, GCC 14.2,
AVX2/FMA and nine visible logical CPUs. Physical core and DRAM performance
were not independently confirmed. No real weights, CUDA, real route
distribution, full-model latency or tok/s result was measured.

The early token-union prototype and its compressed-run revision both
matched the original output bits. The compressed run prototype also tried
a transposed value-accumulator layout. That variant was not consistently
better than the simpler row-major pair; a single-row transposed ablation
usually did not match a pair's speed. Remove that layout variant.

The first formal envelope still admitted shared12 and used 1/2 workers
at the all-head tile, and 4 workers at shared4. Long dense/high-overlap
Qwen workloads repeatedly benefited, but Flash-size shared12 on two
workers regressed markedly: e.g. 16K dense ratios 0.65/0.61 (warm/displaced)
and full-overlap sparse 0.75/0.69. The same-call controls were close to one
in those cases. Do not keep shared12. The retained experiment uses the
smaller shared4/shared8 modes instead; Flash-size shared8 is a
correctness-supported geometry but not a performance recommendation.

After removing shared12, the **retained source** was rebuilt and measured
again: five paired samples per cache condition, two-worker Qwen shared8 and
four-worker Flash-size shared4. Each comparison is against the identical
existing tile/crew, not a claim to beat every alternative tile.

| Fixture (logical history, rows) | Qwen ratio, warm / displaced | Flash-size ratio, warm / displaced |
|---|---:|---:|
| dense 128, 1 | 0.59 / 0.60 | 1.45 / 1.91 |
| dense 2051, 4 | 0.99 / 1.18 | 1.93 / 1.99 |
| dense 16385, 2 | 1.17 / 1.19 | 1.45 / 1.72 |
| sparse 65539, 2, 512 shared groups | 1.30 / 1.33 | 1.13 / 2.20 |
| sparse 65539, 2, 256 shared groups | 1.12 / 1.41 | 1.11 / 1.34 |
| sparse 65539, 2, 0 shared groups | 0.82 / 0.94 | 0.80 / 0.77 |
| sparse 262143, 2, 512 shared groups | 1.21 / 1.13 | 1.69 / 1.31 |

Ratios are medians of paired original/blocked time, not a ratio of two
separately selected medians. Same-call negative control ratios ranged
0.62–1.24 (Qwen) and 0.49–2.47 (Flash-size). For instance the apparent
Flash-size single-row speedup was accompanied by a 2.47x warm control
ratio; it is **not** evidence of a single-row benefit. The half-overlap
case is not a reliable independent speed guarantee either. Repeated
benefits in long high-overlap pairs across the initial and narrowed
envelopes justify keeping this bounded explicit candidate; unfriendly
overlap and shared12 regressions demonstrate why it cannot become an
automatic default.

Qwen shared8 / two-worker displaced observations (medians per mode, same
workload). Payload byte counts are exact logical bytes from the independent
token union; the time columns are normalized elapsed projection time:

| Fixture | Visible / union tokens | Runs | Original / blocked us per input row | Original / blocked us per union run | Original / blocked logical KV bytes |
|---|---:|---:|---:|---:|---:|
| dense 16385, 2 | 32769 / 16385 | 2 | 14459.78 / 12193.90 | 14459.78 / 12193.90 | 134221824 / 67112960 |
| sparse 65539, 512 shared | 4101 / 2051 | 514 | 2825.05 / 2125.41 | 10.99 / 8.27 | 16797696 / 8400896 |
| sparse 65539, 256 shared | 4101 / 3075 | 770 | 2982.75 / 2129.90 | 7.75 / 5.53 | 16797696 / 12595200 |
| sparse 65539, 0 shared | 4101 / 4099 | 1026 | 2776.38 / 3314.13 | 5.41 / 6.46 | 16797696 / 16789504 |
| sparse 262143, 512 shared | 4101 / 2051 | 514 | 1932.55 / 1688.36 | 7.52 / 6.57 | 16797696 / 8400896 |

The dense 16K fixture allocated 1,196,104 bytes of original versus
2,130,144 bytes of blocked workspace (+934,040 B). Each sparse
fixture above allocated 164,056 versus 344,544 bytes (+180,488 B).
These are caller-owned workspace payloads. In dense attention an extra
row increases the score panel materially despite the tiny union-run
directory; in indexed attention the run directory is also bounded by
selected groups rather than logical history capacity.

The retained standalone native test and ASan/UBSan run passed. Cases
include short/single/odd rows, reversed and nonconsecutive positions,
overlapping complete and incomplete groups, mixed dense/sparse selections,
cross-page and aliased physical pages, 262K sparse history, tied scores,
extreme gates, randomized small cases, a nonzero crew offset, scratch
bounds/sentinels, pre-cancel, invalid later rows, nonfinite arithmetic
failure and retry on the same crew. Linux standalone GCC 14.2 verification
only; LeakSanitizer was disabled in the executor, and the full CMake
configuration was not run (CMake unavailable). No Windows, ARM, real
model or GPU validation claim.
