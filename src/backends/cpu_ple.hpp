#pragma once

#include <cstddef>
#include <span>

namespace ae::cpu {

// Projected PLE reference (dilation 3, four taps), independent of table
// gathering, weight decoding and projection. Qwen4 uses width=2048, streams=4.
// Each row is stream-major; value has one width shared by all streams.
// Norm weights have width*streams elements; conv has four coefficients per
// channel, oldest (-9) first and current last. FP16 conv is expanded by caller.
struct PleShape {
    std::size_t width, streams;
};

struct PleWeights {
    std::span<const float> norm_key, norm_query, norm_conv, conv;
};

// Exact span lengths: residual/key = rows*width*streams, value = rows*width,
// history = 9*width*streams. History slot position%9 contains the normalized
// gated value from position-9, initially all zeros. Caller owns the history,
// position and session isolation, and advances position by rows on success.
// No allocation or scratch required. Writable spans may not overlap any
// other argument. Invalid shapes/overlap throw before any writes. Inputs must
// be finite and in the FP32 arithmetic range (non-finite numerical results are
// not checked). Reduction order is scalar FP32, not CUDA bit-exact. The
// signed sqrt(eps) floor makes the gate discontinuous at an exactly zero
// score; cancellation across different reduction orders can cross that
// boundary. Ordinary small-error bounds do not apply to every such input.
void apply_ple(PleShape shape, std::size_t start, std::size_t rows,
               std::span<float> residual, std::span<const float> key,
               std::span<const float> value, PleWeights weights,
               std::span<float> history);

} // namespace ae::cpu
