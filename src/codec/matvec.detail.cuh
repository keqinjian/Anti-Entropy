#pragma once
#include "matvec.cuh"
#include "quant_k.detail.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ae::cuda::detail {

using u8 = std::uint8_t;
using i8 = std::int8_t;

// GGUF blocks. Retain the stored scales and decode in registers. Dot
// products always consume the supplied FP32 activations without requantizing.
struct Q6 {
    u8 lo[128], hi[64];
    i8 scales[16];
    __half d;
};
struct Q8 { __half d; i8 q[32]; };
// Sixteen groups of four Q8_0 blocks. One lane reads all its codes as
// a single word. Scales and signed bytes retain their original bit patterns.
struct alignas(8) Q8x4 { char4 code[16][32]; __half scale[64]; };
static_assert(sizeof(Q8x4) == 64 * sizeof(Q8));
struct BF { std::uint16_t bits; };
static_assert(sizeof(Q6) == 210 && sizeof(Q8) == 34);

template<class F>
auto dispatch(Encoding type, F f) {
    switch (type) {
        case Encoding::IQ3_XXS: return f(static_cast<const IQ3XXS*>(nullptr));
        case Encoding::IQ3_P: return f(static_cast<const IQ3P*>(nullptr));
        case Encoding::IQ3_S: return f(static_cast<const IQ3S*>(nullptr));
        case Encoding::IQ4_XS: return f(static_cast<const IQ4XS*>(nullptr));
        case Encoding::IQ4_NL: return f(static_cast<const IQ4NL*>(nullptr));
        case Encoding::Q4_K: return f(static_cast<const Q4*>(nullptr));
        case Encoding::Q5_K: return f(static_cast<const Q5*>(nullptr));
        case Encoding::Q6_K: return f(static_cast<const Q6*>(nullptr));
        case Encoding::Q8_0: return f(static_cast<const Q8*>(nullptr));
        case Encoding::Q8x4: return f(static_cast<const Q8x4*>(nullptr));
        case Encoding::Q6x4: throw std::invalid_argument("Q6x4 needs the routed expert kernels");
        case Encoding::F32:  return f(static_cast<const float*>(nullptr));
        case Encoding::F16:  return f(static_cast<const __half*>(nullptr));
        case Encoding::BF16: return f(static_cast<const BF*>(nullptr));
    }
    throw std::invalid_argument("invalid GGUF encoding");
}

template<class T> constexpr int width = 1;
template<> constexpr int width<IQ3XXS> = 256;
template<> constexpr int width<IQ3P> = 256;
template<> constexpr int width<IQ3S> = 256;
template<> constexpr int width<IQ4XS> = 256;
template<> constexpr int width<IQ4NL> = 32;
template<> constexpr int width<Q4> = 256;
template<> constexpr int width<Q5> = 256;
template<> constexpr int width<Q6> = 256;
template<> constexpr int width<Q8> = 32;
template<> constexpr int width<Q8x4> = 2048;

template<class T>
int blocks(const T*, int cols) {
    if (cols <= 0 || cols % width<T>)
        throw std::invalid_argument("partial GGUF weight block");
    return cols / width<T>;
}

__device__ __forceinline__ float value(const float* p, int i) { return p[i]; }
__device__ __forceinline__ float value(const __half* p, int i) { return __half2float(p[i]); }
__device__ __forceinline__ float value(const BF* p, int i) { return __uint_as_float(unsigned(p[i].bits) << 16); }

__device__ __forceinline__ float value(const Q8* p, int i) {
    const Q8& block = p[i / 32];
    return __half2float(block.d) * block.q[i % 32];
}

__device__ __forceinline__ float value(const Q8x4* p, int i) {
    const Q8x4& tile = p[i / 2048];
    const int b = (i / 32) % 64;
    const auto* bytes = reinterpret_cast<const i8*>(&tile.code[b / 4][i & 31]);
    return __half2float(tile.scale[b]) * bytes[b & 3];
}

// Two halves per block, each formed by four 32-value bit planes.
// Compile-time plane numbers let the dot kernel reuse low and high bytes.
__device__ __forceinline__ float q6(const Q6& b, int plane, int lane) {
    const unsigned low = b.lo[(plane / 4) * 64 + (plane % 2) * 32 + lane];
    const unsigned high = b.hi[(plane / 4) * 32 + lane];
    const int code = int(((low >> (4 * ((plane / 2) % 2))) & 15) |
                         (((high >> (2 * (plane % 4))) & 3) << 4));
    const float scale = __half2float(b.d) * b.scales[plane * 2 + lane / 16];
    return scale * (code - 32);
}

__device__ __forceinline__ float value(const Q6* p, int i) {
    return q6(p[i / 256], (i / 32) % 8, i % 32);
}

// A full warp owns one 32-value plane. Keep the plane compile-time constant
// so consecutive pairs share packed bytes, scales and high bits.
template<class T>
__device__ __forceinline__ float plane_value(const T& b, int plane, int lane) {
    if constexpr (std::is_same_v<T, Q6>) return q6(b, plane, lane);
    else if constexpr (std::is_same_v<T, Q4> || std::is_same_v<T, Q5>) return k_affine(b, plane, lane);
    else if constexpr (std::is_same_v<T, IQ4XS>) return iq4_xs(b, plane, lane);
    else if constexpr (std::is_same_v<T, IQ3P>) return value(&b,32*plane+lane);
    else return iq3(b, plane, lane);
}

} // namespace ae::cuda::detail
