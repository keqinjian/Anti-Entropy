# Raw IQ3_XXS, Q6_K, IQ3_S and IQ4_XS numerical probe

Deterministic synthetic test, not a benchmark, quantizer or execution path.
The existing real-weight opbench oracle uses the production Flash decoder;
tests/flash.cpp pins one known decoded block, and tests/matvec.cu compares
real Q6 weights. This probe complements them with logical-code fixtures.

Run on Linux with a C++20 compiler:
```bash
bash tests/reference/quant_probe/run.sh
```
It writes native synthetic 768 × 12 × 3 GGUF tensors in a disposable directory,
checks container geometry/payload and compares the production scalar decoder
against independently retained logical values. No model download. IQ3_XXS
dictionary fingerprint FNV-1a `49a45035` is from the 256 little-endian
iq3xxs_grid words of [pinned ggml-common.h](https://github.com/ggml-org/llama.cpp/blob/3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-common.h)
(blob 1dbbe326d0fc6a5ce8a86d237cb94901340443af). All 256 keys, 128 sign masks,
16 gains and all 64 Q6 codes are used. Q6 has 16 distinct signed subgroup
scales per block including both extrema and zero, and all eight plane codes
differ at a fixed lane. Negative, subnormal/minimum-normal and maximum finite
half scales plus three blocks per row exercise edge values and alignment.
Additional pinned codebook FNV-1a fingerprints: iq3s_grid 512 words `71cc6c89`,
kvalues_iq4nl 16 signed bytes `b3805235`. IQ3_S all 512 keys, 16 sign and gain
nibbles; IQ4_XS all 64 subgroup scale codes and 16 nonlinear codes. Distinct
position signatures across the fixture prevent masked address swaps.
A known one-bit mutation must be rejected at column zero.

On a CUDA build use the existing test target:
```bash
cmake --build build --target ae_iq3xxs_test
ctest --test-dir build -R '^iq3xxs$' --output-on-failure
```
Added cases require finite exact decoded values, dense projections with
1/2/4/8 tokens and grouped projections with eight routes per token, nonconsecutive
logical IDs mapped to permuted physical slots, repeated generic routes and
nonresident/guard outputs untouched. Projection reference is the raw 32-lane
FP32 FMA tree (24 FMAs per lane, five additions), plus an independent FP64 sum
roundoff bound. Max absolute and relative L2 errors are against FP64 for projection;
first bit divergence is against FP32 (zero-based output coordinates, including
skipped routes). Signed zeros are reported but not rejected. CPU FMA is reference
arithmetic, not native CPU expert execution.

For three IQ formats the same short-window routes test strict mixed grouped_iq,
including its warp broadcast unpack. No wide/mixed fused gate/up or slot padding.
No packed Q6x4, fused/fast/approximate paths, invalid or partial blocks, NaN/Inf,
real model logits or performance claims. Compilation is not GPU execution.
