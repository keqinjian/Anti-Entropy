#pragma once
#include <bit>
#include <cmath>
#include <cstdint>

namespace ae::cpu::detail {
using Byte = unsigned char;
constexpr int width=2048, hidden=512, qbytes=210;

constexpr int max_batch=16;
struct Batch {
    const Byte *gate, *up, *down;
    const float* x[max_batch];
    float* mid[max_batch];
    float* y[max_batch];
    int size;
};

inline float scale(const Byte* b) {
    const unsigned h=b[208] | unsigned(b[209])<<8;
    const unsigned mag=h&32767, sign=h&32768;
    if (mag<1024) return float(mag)*(sign ? -0x1p-24f : 0x1p-24f);
    const unsigned bias=mag>=31744 ? 224 : 112;
    return std::bit_cast<float>((sign<<16) | ((mag+(bias<<10))<<13));
}

// The same work tile spans 16 gate+up channels or 64 output channels.
constexpr int tiles=32;
struct Result { float a,b; };
using Kernel = void (*)(const Batch&,int);

template<class Dot,int N,bool Down>
void evaluate(const Batch& p,int tile) {
    if constexpr (Down) if (!p.down) return;
    constexpr int rows=Down ? width : hidden;
    constexpr int cols=Down ? hidden : width;
    constexpr int pitch=qbytes*(cols/256);
    constexpr int count=rows/tiles;
    for (int i=tile*count;i<(tile+1)*count;++i) {
        if constexpr (Down) {
            auto y=Dot::template apply<N,cols>(p.down+i*pitch,p.mid[0],p.mid[1]);
            p.y[0][i]=y.a;
            if constexpr (N==2) p.y[1][i]=y.b;
        } else {
            auto g=Dot::template apply<N,cols>(p.gate+i*pitch,p.x[0],p.x[1]);
            auto u=Dot::template apply<N,cols>(p.up+i*pitch,p.x[0],p.x[1]);
            if (!p.down) {
                p.y[0][i]=g.a;
                p.mid[0][i]=u.a;
                if constexpr (N==2) {
                    p.y[1][i]=g.b;
                    p.mid[1][i]=u.b;
                }
                continue;
            }
            auto swiglu=[](float x,float up){return x*(1.f/(1.f+std::exp(-x)))*up;};
            p.mid[0][i]=swiglu(g.a,u.a);
            if constexpr (N==2) p.mid[1][i]=swiglu(g.b,u.b);
        }
    }
}

struct Kernels {
    Kernel first[3], second[3];
};

template<class Dot> constexpr Kernels make_kernels() {
    return {{evaluate<Dot,1,false>,evaluate<Dot,2,false>},
            {evaluate<Dot,1,true>,evaluate<Dot,2,true>}};
}
Kernels avx2_kernels();
}
