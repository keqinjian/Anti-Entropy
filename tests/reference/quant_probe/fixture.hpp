#pragma once
// Generate logical codes first; retain those values as the oracle before
// packing GGUF bit planes. Shared IQ codebook is format data, not the decoder.
#include "flash/grids.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <iterator>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace quant_probe {
using Byte=std::uint8_t;
inline constexpr int cols=768, rows=12, slots=3;
inline constexpr std::array<int,slots> expert_ids{173,5,251};

// FNV-1a over 256 little-endian iq3xxs_grid words from ggml-common.h at
// the revision cited by flash/grids.hpp (3cf03257).
constexpr std::uint32_t iq3_grid_fingerprint(const auto& grid) {
    std::uint32_t h=2166136261u;
    for (auto quartet : grid)
        for (auto byte : quartet) h=(h^byte)*16777619u;
    return h;
}
constexpr std::uint32_t iq4_grid_fingerprint() {
    std::uint32_t h=2166136261u;
    for (int code : ae::flash::grid::iq4) h=(h^Byte(code))*16777619u;
    return h;
}
static_assert(iq3_grid_fingerprint(ae::flash::grid::iq3xxs)==0x49a45035u);
static_assert(iq3_grid_fingerprint(ae::flash::grid::iq3s)==0x71cc6c89u);
static_assert(iq4_grid_fingerprint()==0xb3805235u);
enum class Format { IQ3_XXS,Q6_K,IQ3_S,IQ4_XS };
struct Layout { const char* name; int bytes,gguf_id,mutation; };
inline constexpr std::array formats{Format::IQ3_XXS,Format::Q6_K,Format::IQ3_S,Format::IQ4_XS};
inline const Layout& layout(Format f) {
    static constexpr std::array layouts{
        Layout{"IQ3_XXS",98,18,66}, Layout{"Q6_K",210,14,0},
        Layout{"IQ3_S",110,21,74}, Layout{"IQ4_XS",136,23,8}
    };
    return layouts.at(static_cast<unsigned>(f));
}
inline const char* name(Format f) { return layout(f).name; }
inline int bytes(Format f) { return layout(f).bytes; }
inline void require(bool ok,const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
inline void put16(Byte* p,unsigned bits) {
    p[0]=Byte(bits);
    p[1]=Byte(bits>>8);
}

inline void block(Format f,int serial,Byte* p,float* y) {
    std::fill_n(p,bytes(f),Byte{});
    constexpr unsigned half[]{0x0001,0x0400,0x2800,0x3c00,0x3555,0x7bff,0xb555};
    constexpr double scales[]{0x1p-24,0x1p-14,0x1p-5,1,1365.0/4096,65504,-1365.0/4096};
    const int choice=serial%std::size(half);
    const double d=scales[choice];
    if (f==Format::Q6_K) {
        constexpr int signed_scales[]{-128,127,-1,1,-64,63,-7,19,0,-97,65,-31,31,-2,2,101};
        for (int s=0;s<16;++s) p[192+s]=Byte(signed_scales[(serial+s)%16]);
        put16(p+208,half[choice]);
        // Distinct codes for each lane across all eight bit planes.
        for (int i=0;i<256;++i) {
            const int h=i/128,plane=i%128/32,lane=i%32;
            const unsigned code=(i*13+serial*7+11*(i/32)+3*(i/128))%64;
            const int lo=h*64+plane%2*32+lane,hi=128+h*32+lane;
            p[lo]|=Byte((code%16)<<(plane>=2 ? 4 : 0));
            p[hi]|=Byte((code/16)<<(2*plane));
            y[i]=float(d*signed_scales[(serial+i/16)%16]*(int(code)-32));
        }
    } else if (f==Format::IQ3_XXS) {
        put16(p,half[choice]);
        for (int g=0;g<8;++g) {
            const unsigned scale=(serial+g*3)%16;
            unsigned tag=scale<<28;
            for (int pair=0;pair<4;++pair) {
                const unsigned signs=(serial*37+g*19+pair*53)%128;
                tag|=signs<<(pair*7);
                bool odd=false;
                for (int i=0;i<7;++i) odd^=bool(signs&(1u<<i));
                for (int q=0;q<2;++q) {
                    const int key=(serial*17+g*29+pair*61+q*109)%256;
                    p[2+g*8+2*pair+q]=Byte(key);
                    const auto& mags=ae::flash::grid::iq3xxs[key];
                    for (int j=0;j<4;++j) {
                        const int bit=q*4+j;
                        const bool negative=bit==7 ? odd : bool(signs&(1u<<bit));
                        y[g*32+pair*8+bit]=float((negative ? -1:1)*d*(2*scale+1)*mags[j]/4);
                    }
                }
            }
            for (int i=0;i<4;++i) p[66+g*4+i]=Byte(tag>>(8*i));
        }
    } else if (f==Format::IQ3_S) {
        put16(p,half[choice]);
        for (int g=0;g<8;++g) {
            const int scale=(serial+3*g)%16;
            p[106+g/2]|=Byte(scale<<(4*(g%2)));
            for (int q=0;q<8;++q) {
                const int key=(serial*37+g*71+q*103)%512;
                const int index=8*g+q;
                // Distinct signatures for all 64 sign-nibble positions.
                const int signs=(serial*(7+2*(index/16))+index)%16;
                p[2+index]=Byte(key);
                p[66+g]|=Byte((key/256)<<q);
                p[74+index/2]|=Byte(signs<<(4*(index%2)));
                for (int j=0;j<4;++j)
                    y[32*g+4*q+j]=float(d*(2*scale+1)*ae::flash::grid::iq3s[key][j]*(signs&(1<<j) ? -1:1));
            }
        }
    } else {
        put16(p,half[choice]);
        unsigned high=0;
        for (int g=0;g<8;++g) {
            const unsigned code=(serial*13+g*17)%64;
            p[4+g/2]|=Byte((code%16)<<(4*(g%2)));
            high|=(code/16)<<(2*g);
            for (int j=0;j<32;++j) {
                // Unique code signatures across 256 positions.
                const int index=(serial*(g+8*(j/16))+g*5+j*7+3*(j/16))%16;
                p[8+16*g+j%16]|=Byte(index<<(j>=16 ? 4 : 0));
                y[32*g+j]=float(d*(int(code)-32)*ae::flash::grid::iq4[index]);
            }
        }
        put16(p+2,high);
    }
}

struct Fixture {
    Format format;
    std::vector<Byte> encoded;
    std::vector<float> decoded,inputs;
    explicit Fixture(Format f):format(f),encoded(slots*rows*(cols/256)*bytes(f)),
        decoded(slots*rows*cols),inputs(8*cols) {
        for (int i=0;i<int(decoded.size()/256);++i)
            block(f,i,encoded.data()+i*bytes(f),decoded.data()+256*i);
        for (int i=0;i<int(inputs.size());++i) inputs[i]=float(i*37%251-125)/127;
    }
};

struct Dot { double sum,magnitude; float warp; };
inline Dot dot(const float* w,const float* x,int count=cols) {
    double sum=0,magnitude=0;
    float lane[32]{};
    for (int i=0;i<count;++i) {
        const double p=double(w[i])*x[i];
        sum+=p;
        magnitude+=std::abs(p);
        lane[i%32]=std::fma(w[i],x[i],lane[i%32]);
    }
    for (int step=16;step;step/=2)
        for (int i=0;i<step;++i) lane[i]+=lane[i+step];
    return {sum,magnitude,lane[0]};
}

struct Metrics {
    static constexpr std::size_t absent=std::numeric_limits<std::size_t>::max();
    double max_abs=0,squared_error=0,squared_ref=0;
    std::size_t count=0,first=absent;
    float first_actual=0,first_expected=0;
    bool valid=true;
    void add(float actual,double reference,float expected,bool acceptable,std::size_t coordinate) {
        const double error=std::abs(double(actual)-reference);
        if (!std::isfinite(actual)) valid=false;
        max_abs=std::max(max_abs,error);
        squared_error+=error*error;
        squared_ref+=reference*reference;
        if (first==absent && std::bit_cast<unsigned>(actual)!=std::bit_cast<unsigned>(expected)) {
            first=coordinate; first_actual=actual; first_expected=expected;
        }
        valid &= acceptable;
        ++count;
    }
    void exact(float got,float want) { add(got,want,want,got==want,count); }
    void projection(float got,Dot want,std::size_t coordinate) {
        // 24 FMAs per lane then five additions; separate FP64 rounding bound.
        constexpr double u=std::numeric_limits<float>::epsilon()/2.0;
        constexpr double depth=cols/32+5;
        constexpr double gamma=depth*u/(1-depth*u);
        add(got,want.sum,want.warp,got==want.warp &&
            std::abs(double(got)-want.sum)<=gamma*want.magnitude,coordinate);
    }
    void report(const char* format,std::string_view operation,int stride) const {
        std::cout<<format<<' '<<operation<<" count="<<count<<" max_abs="<<max_abs
                 <<" relative_L2="<<(squared_ref ? std::sqrt(squared_error/squared_ref) :
                                      squared_error ? std::numeric_limits<double>::infinity():0)
                 <<" first_bit_divergence=";
        if (first==absent) std::cout<<"none";
        else std::cout<<"("<<first/stride<<","<<first%stride<<") expected="<<first_expected<<" actual="<<first_actual;
        std::cout<<'\n';
        require(valid,"quantization numerical probe outside contract");
    }
};
}
