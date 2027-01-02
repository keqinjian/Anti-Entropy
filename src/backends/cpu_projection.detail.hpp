#pragma once

#include "cpu_projection.hpp"
#include "flash/quant.hpp"

namespace ae::cpu::projection_detail {
using Byte=std::uint8_t;
enum class Kind { F32,F16,BF16,Q6,Q8,IQ3_S,IQ3_XXS,Other };
struct Format {
    Kind kind;
    std::size_t width, bytes;
    const flash::quant::Codec* codec;
};
struct View {
    Format format;
    std::size_t cols,channels,pitch,rows,output_stride;
    const Byte* weights;
    const float* input;
    float* output;
};

Format format(std::string_view encoding);
// Both kernels consume already validated geometry and channel bounds.
void scalar(const View&,std::size_t first,std::size_t last);
void avx2(const View&,std::size_t first,std::size_t last);
// Explicit IQ3 experiment: reuse one small decoded weight row for a
// group that exceeds the four-input direct tile. The 2 KiB bound covers
// Qwen4's Down only; wider rows and smaller groups keep the original
// path. No engine dispatcher chooses this experiment. Caller validates
// the View (original IQ3 weights) and resolves AVX2/FMA before entry.
inline constexpr std::size_t iq3_reuse_columns=512;
void avx2_iq3_reuse(const View&,std::size_t first,std::size_t last);
} // namespace ae::cpu::projection_detail
