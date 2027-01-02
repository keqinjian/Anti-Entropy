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

## CPU block-dot diagnosis (IQ3_XXS, IQ3_S)

The same probe compares each 256-value native block independently. Pass an
optional decimal uint32 seed (default 4721, including zero as a valid seed):

```bash
bash tests/reference/quant_probe/run.sh 4721
```

Each format has 864 block dots (8 input rows × 3 expert banks × 12 rows × 3
blocks). Input rows include all zero, all one, alternating signs, and five
seeded rows from a 32-bit integer recurrence with exactly representable
binary fractions. The packed fixture already includes positive and negative
scales, half subnormal/minimum normal, maximum finite half, and diverse signs.
A separate hand-computable zero-scale block uses nonzero inputs and signs.

Two summaries explicitly isolate failure sources:

- `decoder`: compare the FP64 sum of each native scalar-decoded block with
  the FP64 sum of the logical values retained independently before packing.
  The allowed difference is zero. For these constructed dyadic inputs and
  common half scale per block, the products and sums fit FP64 exactly.
- `accumulation`: compare the CPU simulation of the raw 32-lane FP32 FMA
  tree (eight FMAs per lane, five additions) with the FP64 sum of those
  *same decoded values*. The per-block absolute bound is
  γ₁₃ × Σ|wᵢxᵢ|, with γ₁₃ = 13u/(1−13u), u = 2⁻²⁴.

Both report maximum absolute error and relative L2 = sqrt(Σe²/Σr²), where
r is the reference dot for that stage. The relative norm is a summary, not
the acceptance bound; zero reference norm returns zero for zero error and
infinity otherwise. Nonfinite results fail with infinite error. The first
over-limit coordinate is zero-based `(input,expert_id,row,block)`, traversed
in physical bank order (173, 5, 251). It includes actual, expected and
allowed absolute error. The existing exact per-weight comparison remains
necessary: cancellation or zero activation can hide unpacking errors in dots.

For a manual check, key zero with unit scale, zero gain bits and positive signs
decodes to 256 ones in both formats. With x₀=2, x₁=−1, x₂=4 and every other x=0,
the dot is exactly 5. Flipping the first sign bit in a second identical
block changes it to 1 (the IQ3_XXS parity sign on x₇ has zero contribution).
The intentional decoder mutation reports first over-limit (0,173,0,1),
max absolute error 4, relative L2 4/sqrt(50), and no accumulation error.
This negative control is checked separately and must fail comparison to
the original logical block for the overall probe to succeed.

These are synthetic CPU diagnostics. No GPU kernel ran; the per-block FP32
tree is a reference calculation and is not an independent runtime execution path.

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
