#pragma once

#include "core/workers.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace ae::cpu {

// Model-independent, original GGUF weight rows. One row per output channel;
// no CUDA-specific rearranged encodings, padding, or persistent decode cache.
struct ProjectionWeights {
    std::string_view encoding;
    std::size_t cols, channels;
    std::span<const std::uint8_t> bytes;
};

bool supports_projection(std::string_view encoding) noexcept;
std::size_t projection_row_bytes(std::string_view encoding,std::size_t cols);
// Decode exactly one original weight row. Supports arbitrary positive dense
// vector lengths, complete blocks for compressed data. No alignment required.
void decode_projection_row(std::string_view encoding,std::span<const std::uint8_t> packed,
                           std::span<float> output);

// FP32 activations with 32 independent FMA sums in logical-column order,
// reduced in 16/8/4/2/1 order, matching the native Qwen matvec reference
// arithmetic order for finite inputs under round-to-nearest. This is not
// Flash's separate 16-lane, unfused numerical contract. CPU/GPU execution
// equivalence has not been established for all native kernels or FP modes.
// Non-finite values/results are not checked in the hot path.
//
// input = rows*cols, output = rows*channels. A partial channel range writes
// only [first,last) in each output row. Strided output starts at the first
// channel of this packed weight stripe, has stride >= channels, and covers
// at least (rows-1)*stride+channels elements (zero rows writes nothing).
// Validate geometry and writable span overlap before writes; read-only spans
// may alias. Caller owns all buffers and must keep them alive until return.
// Non-null workers joins its specified crew before returning; caller must
// own that crew, avoiding concurrent dispatches over the same helper threads.
void project(ProjectionWeights,std::size_t rows,std::span<const float> input,
             std::span<float> output,Workers* workers=nullptr,Crew crew={});
void project_channels(ProjectionWeights,std::size_t rows,std::span<const float> input,
                      std::span<float> output,std::size_t first,std::size_t last,
                      Workers* workers=nullptr,Crew crew={});
void project_strided(ProjectionWeights,std::size_t rows,std::span<const float> input,
                     std::span<float> output,std::size_t output_stride,
                     Workers* workers=nullptr,Crew crew={});

} // namespace ae::cpu
