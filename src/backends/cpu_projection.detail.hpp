#pragma once

#include "cpu_projection.hpp"
#include "flash/quant.hpp"

namespace ae::cpu::projection_detail {
using Byte=std::uint8_t;
enum class Kind { F32,F16,BF16,Q6,Q8,IQ3_S,IQ3_XXS,Q4,Q5,IQ4_XS,IQ4_NL };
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
} // namespace ae::cpu::projection_detail
