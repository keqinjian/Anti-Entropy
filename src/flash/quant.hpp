#pragma once

#include "codec/ternary.hpp"
#include "grids.hpp"

#include <bit>
#include <cstdint>
#include <string_view>

namespace ae::flash::quant {
using Byte=std::uint8_t;
using ternary::detail::read16;

inline float scale(const Byte* p) { return ternary::detail::scale(read16(p)); }
inline int nibble(const Byte* p, int i) { return (p[i/2] >> (4*(i%2))) & 15; }

template<std::size_t N>
inline void signed_group(float* y, const std::array<Byte,N>& values, float d, unsigned signs) {
    // Flip the sign after scaling. A per-weight branch is unpredictable on IQ data.
    for (unsigned i=0; i<N; ++i) {
        const auto magnitude=std::bit_cast<std::uint32_t>(values[i]*d);
        y[i]=std::bit_cast<float>(magnitude ^ (((signs>>i)&1u)<<31));
    }
}

inline void iq2_s(const Byte* p, float* y) {
    const float d=scale(p)/8;
    for (int i=0; i<32; ++i) {
        const int high=(p[66+i/4]>>(2*(i%4))) & 3;
        const int index=p[2+i]+256*high;
        signed_group(y+i*8,grid::iq2s[index],d*(1+2*nibble(p+74,i/2)),p[34+i]);
    }
}

inline void iq3_s(const Byte* p, float* y) {
    const float d=scale(p);
    for (int i=0; i<64; ++i) {
        const int high=(p[66+i/8]>>(i%8)) & 1;
        const int index=p[2+i]+256*high;
        const int signs=p[74+i/2]>>(4*(i%2));
        signed_group(y+i*4,grid::iq3s[index],d*(1+2*nibble(p+106,i/8)),signs);
    }
}

inline void iq3_xxs(const Byte* p, float* y) {
    const float d=scale(p)/4;
    for (int i=0; i<8; ++i) {
        const Byte* a=p+66+i*4;
        const unsigned packed=read16(a)+(unsigned(read16(a+2))<<16);
        const float gain=d*float(1+2*(packed>>28));
        for (int k=0; k<4; ++k) {
            const unsigned bits=(packed>>(7*k)) & 127;
            // The eighth sign restores even parity of this group of eight.
            const int signs=int(bits)+128*(std::popcount(bits)&1);
            const int n=8*i+2*k;
            signed_group(y+4*n,grid::iq3xxs[p[2+n]],gain,signs);
            signed_group(y+4*n+4,grid::iq3xxs[p[3+n]],gain,signs>>4);
        }
    }
}

inline void nonlinear(const Byte* p, float* y, float d) {
    for (int i=0; i<16; ++i) {
        y[i]=grid::iq4[p[i]&15]*d;
        y[i+16]=grid::iq4[p[i]>>4]*d;
    }
}
inline void iq4_nl(const Byte* p, float* y) { nonlinear(p+2,y,scale(p)); }
inline void iq4_xs(const Byte* p, float* y) {
    const float d=scale(p);
    const int high=read16(p+2);
    for (int i=0; i<8; ++i) {
        const int s=nibble(p+4,i)+16*((high>>(2*i))&3)-32;
        nonlinear(p+8+16*i,y+32*i,d*s);
    }
}

inline void q2_0(const Byte* p, float* y) {
    const auto pair=ternary::unpack(ternary::Packing::Q2_0,p);
    for (int i=0; i<2; ++i) {
        const float d=ternary::detail::scale(pair.scales[i]);
        for (int j=0; j<64; ++j) y[64*i+j]=d*pair.symbols[64*i+j];
    }
}

template<int Bits>
inline void k_affine(const Byte* p, float* y) {
    const float d=scale(p), m=scale(p+2);
    const auto* s=p+4;
    const auto* q=p+16+(Bits==5 ? 32 : 0);
    for (int g=0; g<8; ++g) {
        const float gain=d*(g<4 ? s[g]&63 : (s[g+4]&15)+16*(s[g-4]>>6));
        const float offset=m*(g<4 ? s[g+4]&63 : (s[g+4]>>4)+16*(s[g]>>6));
        for (int i=0; i<32; ++i) {
            int code=(q[(g/2)*32+i]>>(4*(g%2)))&15;
            if constexpr (Bits==5) code+=16*((p[16+i]>>g)&1);
            y[g*32+i]=gain*code-offset;
        }
    }
}

inline void q6_k(const Byte* p, float* y) {
    const float d=scale(p+208);
    for (int g=0; g<8; ++g) {
        const auto* lo=p+(g/4)*64+(g%2)*32;
        const auto* hi=p+128+(g/4)*32;
        for (int i=0; i<32; ++i) {
            const int s=std::bit_cast<std::int8_t>(p[192+g*2+i/16]);
            const int a=(lo[i]>>(g/2%2*4))&15, b=(hi[i]>>(g%4*2))&3;
            y[g*32+i]=d*s*(a+b*16-32);
        }
    }
}

inline void q8_0(const Byte* p, float* y) {
    const float d=scale(p);
    for (int i=0; i<32; ++i) y[i]=d*std::bit_cast<std::int8_t>(p[i+2]);
}

struct Codec {
    std::string_view name;
    unsigned width, bytes;
    void (*decode)(const Byte*, float*);
};

inline constexpr Codec codecs[]{
    {"IQ2_S",256,82,iq2_s}, {"IQ3_S",256,110,iq3_s}, {"IQ3_XXS",256,98,iq3_xxs},
    {"IQ4_XS",256,136,iq4_xs}, {"IQ4_NL",32,18,iq4_nl}, {"Q2_0",128,36,q2_0},
    {"Q4_K",256,144,k_affine<4>}, {"Q5_K",256,176,k_affine<5>},
    {"Q6_K",256,210,q6_k}, {"Q8_0",32,34,q8_0}
};
} // namespace ae::flash::quant
