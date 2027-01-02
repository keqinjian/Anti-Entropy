# Original-code IQ3 host projection experiment

This is an offline measurement and an explicitly selected host candidate, not
a request to change the CPU/GPU scheduler or to enable a new inference path.
It uses the packed GGUF IQ3_S / IQ3_XXS decoder and the existing 32-lane
FP32 FMA/reduction contract. That contract is the Qwen-style host projection,
not Flash's separate arithmetic order. No weights, private text or GPU needed.

The ordinary path keeps decoding each direct input tile. The candidate
`projection_detail::avx2_iq3_reuse` lets the first two inputs decode one
small weight row and the remaining inputs reuse the original FP32 values.
The existing Q6 implementation already uses this method. Keep the scratch
private to each participating worker. For IQ3 its ceiling is 512 floats
(2 KiB/worker), enough for the Qwen4 routed Down shape (512 -> 2048).
Groups of at most four and wider rows return to the original projection.
No default dispatcher calls the experiment. This is not a decision to use
the experiment on every group over four; an integrated runtime would still
need a measured per-shape policy and end-to-end validation.

## Reproduce on x86 Linux

Compile the generic and ISA translation units separately. The research
benchmark checks AVX2/FMA support and the Linux affinity mask before
starting workers. The component probe itself is an AVX2/FMA diagnostic
binary; run it only on a host supporting those instructions.

```sh
mkdir -p out/iq3-host
c++ -std=c++20 -O3 -ffp-contract=off -Isrc -c src/backends/cpu_projection.cpp -o out/iq3-host/base.o
c++ -std=c++20 -O3 -ffp-contract=off -mavx2 -mfma -Isrc -c src/backends/cpu_projection_avx2.cpp -o out/iq3-host/isa.o
c++ -std=c++20 -O3 -ffp-contract=off -Isrc tools/iq3_host_bench.cpp out/iq3-host/base.o out/iq3-host/isa.o -pthread -o out/iq3-host/bench
c++ -std=c++20 -O3 -ffp-contract=off -mavx2 -mfma -Isrc tools/iq3_decode_stages.cpp out/iq3-host/base.o out/iq3-host/isa.o -pthread -o out/iq3-host/stages
taskset -c 0-3 out/iq3-host/bench --cores 4 --samples 5 --repeats 3 > out/iq3-host/core4.csv
taskset -c 0 out/iq3-host/stages > out/iq3-host/stages.csv
```

Choose a CPU mask inside your own allocation. Use `--cols 512` to measure
Down only (as in the final narrow confirmation), or omit it to include the
2048 -> 512 Gate/Up shape. The benchmark creates only small synthetic matrices
and one 128 MiB sequential-read buffer. Default masks, topology and bandwidth
vary across machines; do not assume that visible logical CPUs are independent
physical cores. The same synthetic input is used for the paired modes; the
two IQ3 encodings and Q6_K are independent packed-weight fixtures, not
equivalent outputs of the same quantized model. Uniform and concentrated
synthetic codebook distributions are separate, not estimates of actual
weight distributions.

Each raw observation compares output bits with the original packed
projection. Warm measurements reuse the same mode and arrays; displaced
measurements read the separate 128 MiB buffer before timing. This is a
cache-displacement proxy, not guaranteed cold DRAM, an SSD read, or a
cold start. The sequential read throughput is an empirical ceiling proxy;
`packed_read_floor_us` divides the size of one packed matrix by that
throughput. It is neither a physical memory-traffic counter nor a measured
time to access the matrix. `extra_scratch_bytes` measures only the candidate's
explicit weight-row workspace beyond the ordinary implementation.

Group by encoding, dimensions, input rows, distribution, cache condition,
CPU count and seed. For each mode and sample take the median of repeats,
then divide the original time by the corresponding experimental time.
Report the median of these paired ratios, retaining failures. Output
`us_per_row` is elapsed projection time divided by input row count, not
token latency.

## Initial measurements and decision

One virtual AMD EPYC 9V74 x86 host, GCC 14.2, AVX2/FMA, nine visible logical
CPUs. 1/2/4/8-worker envelopes, two shapes, two distributions, 1/2/5/8/32
input rows, 5 samples × 3 paired repeats per condition. Exploratory
comparisons also included 2560 -> 640 (Qwen arithmetic only).
No actual Qwen4 weights or end-to-end runs. Do not extrapolate the 3.88 /
5.63 tok/s observation to these synthetic kernels.

The first research implementation reused up to 8 KiB/worker and included
an experimental F16C single-row paired-channel option. Neither a direct
gather, wider signed-codebook table, nor the single-row F16C experiment
showed stable enough gains across all conditions to retain. The wider
row-reuse option could regress Gate/Up at 8 or 32 rows with 2/4 workers,
so the retained candidate is narrower. The Down 32-row reuse experiment
(before narrowing the scratch allocation to 2 KiB) had these paired
median ratios across eight combinations of encoding, distribution and
cache state:

| Workers | Median ratio | Range |
|---:|---:|---:|
| 1 | 1.228 | 0.928–1.282 |
| 2 | 1.274 | 1.213–1.340 |
| 4 | 1.291 | 1.225–1.426 |
| 8 | 1.203 | 1.124–1.451 |

Final narrow 2 KiB recheck on the same host (Down only), paired medians
over eight conditions; ratios above one favor the experimental path.

| Input rows | 4 workers median (min–max) | 8 workers median (min–max) |
|---:|---:|---:|
| 1 (unchanged control) | 1.016 (0.870–1.145) | 0.916 (0.589–1.556) |
| 2 (unchanged control) | 1.002 (0.674–1.415) | 1.043 (0.276–1.214) |
| 5 | 1.178 (0.915–1.392) | 1.196 (0.998–1.823) |
| 8 | 1.044 (0.928–1.230) | 1.107 (0.634–1.316) |
| 32 | 1.146 (0.957–1.347) | 1.161 (0.749–1.446) |

All output comparisons were exact. The unchanged controls reveal significant
wall-time noise on this virtual host even with a restricted CPU mask. Repeated
benefits for large Down groups justify a small opt-in candidate that reuses
the existing implementation, not a production claim or a universal threshold.
In particular, eight-worker performance cannot be treated as a physical
eight-core result.

## Component probes

The separate diagnostic decomposes indices and scale extraction, table
lookup, sign recovery and FP32 scaling into materialized arrays. These
stages have extra reads/writes absent in the fused decoder. The probe also
measures a packed decode-only loop (with a full output row store) and the
FP32 dot over the fully expanded matrix, checking expansion against the
portable GGUF decoder and dot results against the original AVX2 projection.
Their times include their own working sets and **must not be added or
subtracted to estimate costs in the fused path**. For the two 1,048,576-value
matrices the staged groups, codewords and signed codewords occupy 2, 1 and
1 MiB, and each full FP32 decoded matrix occupies 4 MiB. The retained
candidate only stores 2 KiB per worker.

Single-worker, one-input-row diagnostic medians in microseconds (complete
matrix, 17 observations):

| Encoding | Columns | Indices & gain | Lookup | Sign | Scale | Decode-only | Expanded dot | Original fused |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IQ3_S | 512 | 141.92 | 79.45 | 66.70 | 90.39 | 189.82 | 52.85 | 174.74 |
| IQ3_S | 2048 | 140.08 | 79.45 | 66.49 | 85.20 | 179.65 | 48.86 | 168.35 |
| IQ3_XXS | 512 | 115.18 | 79.09 | 66.84 | 86.09 | 139.64 | 49.21 | 120.15 |
| IQ3_XXS | 2048 | 115.08 | 78.87 | 66.54 | 84.58 | 136.96 | 49.34 | 117.43 |

The packed decode-only probe costs substantially more than the expanded
single-row dot on this host. With 1 row the weight bandwidth advantage does
not necessarily dominate IQ3's original-code lookup, signs and scaling.
For comparison, in the second warm uniform envelope on one worker,
Q6_K / IQ3_S / IQ3_XXS original Down projections took
103.38 / 184.57 / 120.93 us per input row; Gate/Up took
97.94 / 235.31 / 117.91 us. This is operator evidence, not a breakdown of
a real model request; route distribution, cache residency, other formats,
reader cost, state updates and non-expert projections still matter.

The existing `cpu_projection` native test exercises the explicit candidate
with finite extreme scales, signed values, odd/partial channels, strided
output, multiple crew ranges, and 1–32 input rows. It checks against the
independent lane-order reference and verifies sentinels. Non-AVX2 hosts
never enter the experimental ISA entry point. No new CMake dependency
or installed binary is needed.
