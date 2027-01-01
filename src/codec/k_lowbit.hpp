#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>

namespace ae::kquant {

// Native GGUF K-superblocks. These describe stored bytes, not the set of
// encodings admitted by any model's execution backend.
enum class LowBit { Q2_K, Q3_K };
inline constexpr std::size_t block_width=256;

constexpr std::size_t block_bytes(LowBit format) {
    switch (format) {
        case LowBit::Q2_K: return 84;
        case LowBit::Q3_K: return 110;
    }
    throw std::invalid_argument("unknown low-bit K format");
}

constexpr std::optional<LowBit> lowbit_format(std::string_view name) {
    if (name=="Q2_K") return LowBit::Q2_K;
    if (name=="Q3_K") return LowBit::Q3_K;
    return std::nullopt;
}

// CPU reference only. Exactly one complete encoded block per 256 floats;
// no input alignment requirement, no allocation and no implicit padding.
// Source and destination must not overlap. Empty matching spans are valid.
void decode(LowBit,std::span<const std::uint8_t> encoded,std::span<float> values);

// Same decoded weights, logical column order, explicit FP32 fused
// multiply-add. Reference for future kernels, not a production matvec path.
float dot(LowBit,std::span<const std::uint8_t> encoded,std::span<const float> x);

} // namespace ae::kquant
