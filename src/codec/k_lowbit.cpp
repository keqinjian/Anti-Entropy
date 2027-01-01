#include "codec/k_lowbit.hpp"
#include "codec/ternary.hpp"
#include <cmath>

namespace ae::kquant {
namespace {
using Byte=std::uint8_t;
using ternary::detail::read16;
using ternary::detail::scale;

// The GGUF low two-bit plane is stored in two 128-value halves. A
// 32-byte strip contains four 32-value planes; each pair of 16-value
// groups shares a shift. Q3_K uses the same plane plus a sign mask.
template<LowBit Format,class Emit>
void visit_block(const Byte* p,Emit&& emit) {
    constexpr bool affine=Format==LowBit::Q2_K;
    constexpr int q_offset=affine ? 16 : 32;
    const float d=scale(read16(p+(affine ? 80 : 108)));
    float dmin=0;
    if constexpr (affine) dmin=scale(read16(p+82));
    for (int g=0;g<16;++g) {
        const int half=g/8, lane=g%2*16, shift=2*(g/2%4);
        const auto* q=p+q_offset+half*32+lane;
        float gain, offset=0;
        if constexpr (affine) {
            gain=d*(p[g]&15);
            offset=dmin*(p[g]>>4);
        } else {
            // Six-bit biased scale: low nibbles in the first eight
            // scale bytes, high two bits in four interleaved bytes.
            const int low=(p[96+g%8]>>(4*(g/8)))&15;
            const int high=(p[104+g%4]>>(2*(g/4)))&3;
            gain=d*(low+16*high-32);
        }
        for (int i=0;i<16;++i) {
            int code=(q[i]>>shift)&3;
            if constexpr (!affine) {
                // A clear high bit maps the low code to [-4,-1].
                if (!(p[lane+i]&(1u<<(g/2)))) code-=4;
                emit(gain*code);
            } else {
                emit(gain*code-offset);
            }
        }
    }
}

template<LowBit Format,class Emit>
void visit_row(std::span<const Byte> encoded,Emit&& emit) {
    constexpr auto stride=block_bytes(Format);
    for (std::size_t i=0;i<encoded.size();i+=stride)
        visit_block<Format>(encoded.data()+i,emit);
}

template<class Emit>
void visit(LowBit format,std::span<const Byte> encoded,std::size_t columns,Emit&& emit) {
    const auto stride=block_bytes(format);
    // Compare quotients rather than multiplying an untrusted length.
    if (columns%block_width || encoded.size()%stride ||
        columns/block_width!=encoded.size()/stride)
        throw std::invalid_argument("low-bit K row must contain complete matching blocks");
    if (format==LowBit::Q2_K) visit_row<LowBit::Q2_K>(encoded,emit);
    else visit_row<LowBit::Q3_K>(encoded,emit);
}
} // namespace

void decode(LowBit format,std::span<const Byte> encoded,std::span<float> values) {
    std::size_t at=0;
    visit(format,encoded,values.size(),[&](float weight) { values[at++]=weight; });
}

float dot(LowBit format,std::span<const Byte> encoded,std::span<const float> x) {
    float sum=0;
    std::size_t at=0;
    visit(format,encoded,x.size(),[&](float weight) { sum=std::fma(weight,x[at++],sum); });
    return sum;
}

} // namespace ae::kquant
