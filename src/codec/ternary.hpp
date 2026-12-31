#pragma once

#include "ternary_format.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace ae::ternary {

// A common 128-weight view of Prism PTQ1_0 and two standard Q2_0 groups.
// Retain the stored half bits so that repacking can check scales exactly.
struct Block {
    std::array<std::int8_t, width> symbols;
    std::array<std::uint16_t, 2> scales;
};

namespace detail {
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

// The trits are fractional base-3 digits. Discard the integer part after
// each shift, then read the next digit from the high bits of three times it.
template<int count, int planes>
inline void trits(const std::uint8_t* p, std::int8_t* out) {
    for (int i = 0; i < count; ++i) {
        unsigned fraction = p[i];
        for (int j = 0; j < planes; ++j) {
            fraction *= 3;
            out[j * count + i] = std::int8_t(int(fraction >> 8) - 1);
            fraction &= 255;
        }
    }
}
} // namespace detail

inline Block unpack(Packing p, const std::uint8_t* src) {
    Block b;
    if (p == Packing::PTQ1_0) {
        // The last two bytes carry four digits each. The two 5-plane
        // strips are 16 and 8 bytes wide and must not be concatenated.
        detail::trits<16,5>(src, b.symbols.data());
        detail::trits<8,5>(src + 16, b.symbols.data() + 80);
        detail::trits<2,4>(src + 24, b.symbols.data() + 120);
        b.scales.fill(detail::read16(src + 26));
    } else {
        // GGML type 42, 64 values per scale. Code 3 represents +2 in
        // general Q2_0, even though Bonsai uses only codes 0, 1 and 2.
        for (int h = 0; h < 2; ++h, src += 18) {
            b.scales[h] = detail::read16(src);
            for (int i = 0; i < 64; ++i)
                b.symbols[64 * h + i] = std::int8_t(((src[2 + i / 4] >> (2 * (i % 4))) & 3) - 1);
        }
    }
    return b;
}

// Projection uses H(sign*x). A looked-up embedding uses sign*(H*x).
// Apply only to the corresponding names in prism.hadamard.* metadata.
inline void rotate(std::span<float> x, std::span<const std::int32_t> signs,
                   unsigned block, bool inverse = false) {
    if (!std::has_single_bit(block) || x.size() % block || x.size() != signs.size())
        throw std::invalid_argument("invalid Hadamard geometry");
    const float norm = 1.f / std::sqrt(float(block));
    if (!inverse)
        for (std::size_t i = 0; i < x.size(); ++i) x[i] *= signs[i];
    for (unsigned stride = 1; stride < block; stride *= 2) {
        for (std::size_t base = 0; base < x.size(); base += 2 * stride) {
            for (unsigned j = 0; j < stride; ++j) {
                const float a = x[base + j], b = x[base + j + stride];
                x[base + j] = a + b;
                x[base + j + stride] = a - b;
            }
        }
    }
    for (std::size_t i = 0; i < x.size(); ++i) x[i] *= inverse ? norm * signs[i] : norm;
}

// CPU projection reference. x is already in the stored basis. Decode only
// the current 128 symbols and accumulate FP32 in logical column order.
inline float dot(Packing p, const std::uint8_t* row, std::span<const float> x) {
    if (x.size() % width) throw std::invalid_argument("partial ternary block");
    float sum = 0;
    for (std::size_t i = 0; i < x.size(); i += width, row += bytes(p)) {
        const auto b = unpack(p, row);
        for (int h = 0; h < 2; ++h) {
            const float d = detail::scale(b.scales[h]);
            for (int j = 64 * h; j < 64 * (h + 1); ++j)
                sum += (d * b.symbols[j]) * x[i + j];
        }
    }
    return sum;
}

} // namespace ae::ternary
