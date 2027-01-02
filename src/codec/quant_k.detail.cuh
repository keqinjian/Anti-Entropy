#pragma once

#include "flash/grids.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ae::cuda::detail {

struct IQ3XXS {
    __half d;
    std::uint8_t qs[64];
    std::uint16_t tags[16];
};
struct IQ3S {
    __half d;
    std::uint8_t qs[64], qh[8], signs[32], scales[4];
};
// IQ3_S has only 16 signed values. A nibble recovers each one as
// 2*u-15, avoiding codebook and sign gathers without requantization.
struct IQ3P {
    __half d;
    std::uint8_t scales[4],qs[128];
};
static_assert(sizeof(IQ3P)==134);
struct IQ4XS {
    __half d;
    std::uint16_t high;
    std::uint8_t low[4], qs[128];
};
struct IQ4NL { __half d; std::uint8_t qs[16]; };
template<int Bits>
struct KAffine {
    __half d, m;
    std::uint8_t scales[12], qs[Bits * 32]; // Q5_K stores the high plane first.
};
using Q4 = KAffine<4>;
using Q5 = KAffine<5>;
static_assert(sizeof(IQ3XXS) == 98 && sizeof(IQ3S) == 110);
static_assert(sizeof(IQ4XS) == 136 && sizeof(IQ4NL) == 18);
static_assert(sizeof(Q4) == 144 && sizeof(Q5) == 176);

// Reuse the licensed GGUF alphabets in flash/grids.hpp. Pack each quartet
// into one read-only word. Lanes usually look up different keys.
struct IQGrid {
    unsigned iq3xxs[256], iq3s[512];
    int iq4[16];
};
constexpr IQGrid make_iq_grid() {
    IQGrid g{};
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 256; ++i) g.iq3xxs[i] |= unsigned(flash::grid::iq3xxs[i][j]) << (8 * j);
        for (int i = 0; i < 512; ++i) g.iq3s[i]   |= unsigned(flash::grid::iq3s[i][j]) << (8 * j);
    }
    for (int i = 0; i < 16; ++i) g.iq4[i] = flash::grid::iq4[i];
    return g;
}
static __device__ const IQGrid iq_grid = make_iq_grid();

// g is a 32-value group, q its quartet index. Tags are only 2-byte
// aligned on alternate XXS blocks. The eighth sign restores even parity.
__device__ __forceinline__ unsigned iq3_word(const IQ3XXS& b, int g, int q,
                                             float& gain, unsigned& signs) {
    const unsigned tag = b.tags[2 * g] | (unsigned(b.tags[2 * g + 1]) << 16);
    const unsigned bits = (tag >> (7 * (q / 2))) & 127;
    signs = (bits | ((__popc(bits) & 1u) << 7)) >> (4 * (q & 1));
    gain = __half2float(b.d) * .25f * (1 + 2 * int(tag >> 28));
    return __ldg(iq_grid.iq3xxs + b.qs[8 * g + q]);
}

__device__ __forceinline__ unsigned iq3_word(const IQ3S& b, int g, int q,
                                             float& gain, unsigned& signs) {
    const int key = b.qs[8 * g + q] | (((b.qh[g] >> q) & 1) << 8);
    signs = b.signs[4 * g + q / 2] >> (4 * (q & 1));
    const int scale = (b.scales[g / 2] >> (4 * (g & 1))) & 15;
    gain = __half2float(b.d) * (1 + 2 * scale);
    return __ldg(iq_grid.iq3s + key);
}

__device__ __forceinline__ float iq3_gain(const IQ3P& b,int g) {
    return __half2float(b.d)*(1+2*((b.scales[g/2]>>(4*(g&1)))&15));
}

__device__ __forceinline__ unsigned iq3_bytes(const IQ3P& b,int g,int q) {
    const unsigned raw=reinterpret_cast<const std::uint16_t*>(b.qs)[g*8+q];
    const unsigned nibbles=__byte_perm(raw,raw>>4,0x5140)&0x0f0f0f0fu;
    return 2*nibbles+0x71717171u;
}

__device__ __forceinline__ unsigned iq3_word(const IQ3P& b,int g,int q,float& gain,unsigned& signs) {
    const unsigned codes=iq3_bytes(b,g,q);
    gain=iq3_gain(b,g);
    signs=((~codes&0x80808080u)*0x00204081u)>>28;
    return __vabsdiffu4(codes,0x80808080u);
}

__device__ __forceinline__ float iq3_value(unsigned word, float gain, unsigned signs, int j) {
    const float w = gain * int((word >> (8 * j)) & 255);
    return __uint_as_float(__float_as_uint(w) ^ (((signs >> j) & 1u) << 31));
}

template<class T>
__device__ __forceinline__ float iq3(const T& b, int g, int lane) {
    float gain;
    unsigned signs;
    const auto word = iq3_word(b, g, lane / 4, gain, signs);
    return iq3_value(word, gain, signs, lane & 3);
}
__device__ __forceinline__ float value(const IQ3XXS* p, int i) {
    return iq3(p[i / 256], i / 32 % 8, i % 32);
}
__device__ __forceinline__ float value(const IQ3P* p,int i) {
    const auto& b=p[i/256];
    const int code=(b.qs[(i/2)%128]>>(4*(i&1)))&15;
    return iq3_gain(b,i/32%8)*(2*code-15);
}
__device__ __forceinline__ float value(const IQ3S* p, int i) {
    return iq3(p[i / 256], i / 32 % 8, i % 32);
}

// Short FP32 verification and Tensor Core prefill consume the same
// four signed codebook values in adjacent input-column order.
template<int base>
inline constexpr unsigned iq4_table=(flash::grid::iq4[base]&255u) |
    ((flash::grid::iq4[base+1]&255u)<<8) | ((flash::grid::iq4[base+2]&255u)<<16) |
    ((flash::grid::iq4[base+3]&255u)<<24);

__device__ __forceinline__ unsigned iq4_quartet(const IQ4XS& b,int g,int q) {
    const auto packed=reinterpret_cast<const unsigned*>(b.qs+16*g)[q&3];
    const unsigned keys=(packed>>(q&4))&0x0f0f0f0fu;
    const unsigned idx=__byte_perm(keys|(keys>>4),0,0x4420);
    const unsigned lo=__byte_perm(iq4_table<0>,iq4_table<4>,idx&0x7777);
    const unsigned hi=__byte_perm(iq4_table<8>,iq4_table<12>,idx&0x7777);
    const unsigned mask=__byte_perm(0,~0u,(idx>>1)&0x4444);
    return (lo&~mask)|(hi&mask);
}

__device__ __forceinline__ int iq4_code(const std::uint8_t* qs, int lane) {
    const int key = (qs[lane & 15] >> (4 * (lane / 16))) & 15;
    return __ldg(iq_grid.iq4 + key);
}
__device__ __forceinline__ float value(const IQ4NL* p, int i) {
    const auto& b = p[i / 32];
    return __half2float(b.d) * iq4_code(b.qs, i % 32);
}
__device__ __forceinline__ float iq4_xs(const IQ4XS& b, int g, int lane) {
    const int lo = (b.low[g / 2] >> (4 * (g & 1))) & 15;
    const int scale = lo + 16 * ((b.high >> (2 * g)) & 3) - 32;
    return __half2float(b.d) * scale * iq4_code(b.qs + 16 * g, lane);
}
__device__ __forceinline__ float value(const IQ4XS* p, int i) {
    return iq4_xs(p[i / 256], i / 32 % 8, i % 32);
}

template<int Bits>
__device__ __forceinline__ float k_affine(const KAffine<Bits>& b, int g, int lane) {
    const auto* s = b.scales;
    const int gain = g < 4 ? s[g] & 63 : (s[g + 4] & 15) + 16 * (s[g - 4] >> 6);
    const int offset = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) + 16 * (s[g] >> 6);
    const auto* lo = b.qs + (Bits - 4) * 32;
    int code = (lo[32 * (g / 2) + lane] >> (4 * (g & 1))) & 15;
    if constexpr (Bits == 5) code += 16 * ((b.qs[lane] >> g) & 1);
    return __fmul_rn(__half2float(b.d) * gain, float(code)) - __half2float(b.m) * offset;
}
template<int Bits>
__device__ __forceinline__ float value(const KAffine<Bits>* p, int i) {
    return k_affine(p[i / 256], i / 32 % 8, i % 32);
}
} // namespace ae::cuda::detail
