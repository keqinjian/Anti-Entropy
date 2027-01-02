#pragma once
#include <bit>
#include <cstdint>

namespace ae::fp16 {
inline std::uint16_t read16(const std::uint8_t* p) {
    return std::uint16_t(p[0] | (unsigned(p[1]) << 8));
}

inline float scale(std::uint16_t bits) {
    const unsigned exponent = (bits >> 10) & 31;
    const unsigned mantissa = bits & 1023;
    if (!exponent) return float(mantissa) * (bits >> 15 ? -0x1p-24f : 0x1p-24f);
    const unsigned e = exponent == 31 ? 255 : 112 + exponent;
    return std::bit_cast<float>((unsigned(bits & 0x8000) << 16) | (e << 23) | (mantissa << 13));
}
} // namespace ae::fp16
