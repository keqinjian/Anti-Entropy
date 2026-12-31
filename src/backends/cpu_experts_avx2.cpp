#include "cpu_experts.detail.hpp"

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

namespace ae::cpu::detail {
namespace {

float reduce(const __m256* s) {
    const auto v=_mm256_add_ps(_mm256_add_ps(s[0],s[2]),_mm256_add_ps(s[1],s[3]));
    __m128 t=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    t=_mm_add_ps(t,_mm_movehl_ps(t,t));
    return _mm_cvtss_f32(_mm_add_ss(t,_mm_shuffle_ps(t,t,1)));
}

// Each 32-byte plane has two signed scales. Unpack in registers and reuse
// the same 8 weights in a second FMA when two tokens visit this expert.
template<int N,bool Cache>
struct Dots {
    __m256 a[4]{}, b[4]{};
    const float *x,*z;
    __m256* decoded=nullptr;

    template<int I>
    void eight(__m128i q,__m256 d,int pos) {
        const __m256 f=_mm256_mul_ps(d,_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)));
        if constexpr (Cache) decoded[pos/8]=f;
        a[I]=_mm256_fmadd_ps(f,_mm256_loadu_ps(x+pos),a[I]);
        if constexpr (N==2) b[I]=_mm256_fmadd_ps(f,_mm256_loadu_ps(z+pos),b[I]);
    }

    void plane(__m256i lo,__m256i hi,const Byte* scales,float d,int pos) {
        hi=_mm256_slli_epi16(hi,4);
        lo=_mm256_and_si256(lo,_mm256_set1_epi8(15));
        hi=_mm256_and_si256(hi,_mm256_set1_epi8(48));
        const auto q=_mm256_sub_epi8(_mm256_or_si256(lo,hi),_mm256_set1_epi8(32));
        const auto low=_mm256_castsi256_si128(q);
        const auto high=_mm256_extracti128_si256(q,1);
        const auto d0=_mm256_set1_ps(d*std::bit_cast<std::int8_t>(scales[0]));
        const auto d1=_mm256_set1_ps(d*std::bit_cast<std::int8_t>(scales[1]));
        eight<0>(low,d0,pos);
        eight<1>(_mm_srli_si128(low,8),d0,pos+8);
        eight<2>(high,d1,pos+16);
        eight<3>(_mm_srli_si128(high,8),d1,pos+24);
    }
};

struct Avx2 {
    template<int N,int Cols,bool Cache=false>
    static Result apply(const Byte* w,const float* x,const float* z,__m256* decoded=nullptr) {
        Dots<N,Cache> dot{{},{},x,z,decoded};
        auto load=[](const Byte* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
        for (int i=0;i<Cols;i+=256,w+=qbytes) {
            const float d=scale(w);
            for (int h=0;h<2;++h) {
                auto hi=load(w+128+h*32);
                for (int p=0;p<4;++p) {
                    auto lo=load(w+h*64+(p&1)*32);
                    if (p>=2) lo=_mm256_srli_epi16(lo,4);
                    dot.plane(lo,hi,w+192+h*8+p*2,d,i+h*128+p*32);
                    hi=_mm256_srli_epi16(hi,2);
                }
            }
        }
        return {reduce(dot.a), N==2 ? reduce(dot.b) : 0.f};
    }
};

template<int N,int Cols>
void accumulate(const __m256* w,const float* const* x,float* const* y,int row) {
    __m256 s[4]{},t[4]{};
    for (int i=0;i<Cols;i+=32,w+=4) {
        for (int k=0;k<4;++k) {
            s[k]=_mm256_fmadd_ps(w[k],_mm256_loadu_ps(x[0]+i+k*8),s[k]);
            if constexpr (N==2) t[k]=_mm256_fmadd_ps(w[k],_mm256_loadu_ps(x[1]+i+k*8),t[k]);
        }
    }
    y[0][row]=reduce(s);
    if constexpr (N==2) y[1][row]=reduce(t);
}

// Share a single unpacked weight row between all picks of this expert.
template<int Cols>
void project(const Byte* w,const float* const* x,float* const* y,int n,int row) {
    __m256 weights[Cols/8];
    auto first=Avx2::apply<2,Cols,true>(w,x[0],x[1],weights);
    y[0][row]=first.a;
    y[1][row]=first.b;
    int i=2;
    for (;i+1<n;i+=2) accumulate<2,Cols>(weights,x+i,y+i,row);
    if (i<n) accumulate<1,Cols>(weights,x+i,y+i,row);
}

template<bool Down>
void prefill(const Batch& p,int tile) {
    constexpr int cols=Down ? hidden : width;
    constexpr int pitch=qbytes*(cols/256);
    constexpr int count=(Down?width:hidden)/tiles;
    for (int i=tile*count;i<(tile+1)*count;++i) {
        if constexpr (Down) project<cols>(p.down+i*pitch,p.mid,p.y,p.size,i);
        else {
            project<cols>(p.gate+i*pitch,p.x,p.y,p.size,i);
            project<cols>(p.up+i*pitch,p.x,p.mid,p.size,i);
        }
    }
}
}

Kernels avx2_kernels() {
    auto k=make_kernels<Avx2>();
    k.first[2]=prefill<false>;
    k.second[2]=prefill<true>;
    return k;
}
}
#else
namespace ae::cpu::detail {
Kernels avx2_kernels() { return {}; }
}
#endif
