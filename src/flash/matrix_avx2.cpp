#include "matrix.hpp"

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <bit>
#include <cstring>
#include <immintrin.h>

namespace ae::flash::detail {
namespace {
using quant::read16;
using quant::scale;
using quant::nibble;

__m128i bytes(const Byte* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
__m256 floats(__m128i v) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)); }
__m256 splat(float x) { return _mm256_set1_ps(x); }

// Sparse inputs accumulate directly during weight decoding. Larger
// groups share one expanded weight row across the whole batch.
struct Unpack {
    float* dst;
    void add(__m256 w) { _mm256_store_ps(dst,w); dst+=8; }
};

float finish(__m256 a,__m256 b) {
    a=_mm256_add_ps(a,b);
    auto t=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
    t=_mm_add_ps(t,_mm_movehl_ps(t,t));
    return _mm_cvtss_f32(_mm_add_ss(t,_mm_shuffle_ps(t,t,0x55)));
}

struct Single {
    const float* x;
    __m256 a=_mm256_setzero_ps(), b=_mm256_setzero_ps();
    void add(__m256 w) {
        const auto v=_mm256_add_ps(a,_mm256_mul_ps(w,_mm256_loadu_ps(x)));
        a=b; b=v; x+=8;
    }
};

template<unsigned Rows>
struct Dots {
    // Keep one input cursor and two independent 8-lane sums per row.
    const float* x;
    unsigned stride;
    __m256 a{},b{},c{},d{},e{},f{},g{},h{};
    void add(__m256 w) {
        const auto v=_mm256_add_ps(a,_mm256_mul_ps(w,_mm256_loadu_ps(x)));
        const auto t=_mm256_add_ps(c,_mm256_mul_ps(w,_mm256_loadu_ps(x+stride)));
        if constexpr (Rows>=3) {
            const auto third=_mm256_add_ps(e,_mm256_mul_ps(w,_mm256_loadu_ps(x+2*stride)));
            e=f; f=third;
        }
        if constexpr (Rows==4) {
            const auto fourth=_mm256_add_ps(g,_mm256_mul_ps(w,_mm256_loadu_ps(x+3*stride)));
            g=h; h=fourth;
        }
        a=b; b=v;
        c=d; d=t;
        x+=8;
    }
};

void store(auto& y,__m128i v,float gain,float offset=0) {
    const auto a=splat(gain), b=splat(offset);
    y.add(_mm256_sub_ps(_mm256_mul_ps(a,floats(v)),b));
    y.add(_mm256_sub_ps(_mm256_mul_ps(a,floats(_mm_srli_si128(v,8))),b));
}

// Expand the sign byte once for eight packed magnitudes. Magnitudes
// in the IQ grids are positive bytes, so VPSIGNB is exact before CVT.
inline constexpr auto signs8=[] {
    std::array<std::uint64_t,256> table{};
    for (unsigned i=0;i<table.size();++i)
        for (unsigned j=0;j<8;++j)
            table[i]|=std::uint64_t((i>>j)&1 ? 255 : 1)<<(8*j);
    return table;
}();

inline constexpr auto parity=[] {
    std::array<std::uint64_t,128> table{};
    for (unsigned i=0;i<table.size();++i) table[i]=signs8[i+128*(std::popcount(i)&1)];
    return table;
}();

template<class Grid>
void group(auto& y,const Grid& table,unsigned a,unsigned b,std::uint64_t signs,float gain) {
    // Two 4-element codewords share the same scale and sign byte. IQ2_S
    // instead stores all eight magnitudes under a single index.
    std::uint64_t codes;
    if constexpr (sizeof(table[0])==8) codes=std::bit_cast<std::uint64_t>(table[a]);
    else codes=std::bit_cast<unsigned>(table[a]) | (std::uint64_t(std::bit_cast<unsigned>(table[b]))<<32);
    const auto signed_codes=_mm_sign_epi8(_mm_cvtsi64_si128(codes),_mm_cvtsi64_si128(signs));
    y.add(_mm256_mul_ps(splat(gain),floats(signed_codes)));
}

void iq2(const Byte* p,auto& y) {
    const float d=scale(p)/8;
    for (unsigned i=0;i<8;++i) {
        // Four adjacent groups share one byte of high bits and two scales.
        const auto high=p[66+i], gains=p[74+i];
        const auto* q=p+2+4*i;
        const auto* signs=p+34+4*i;
        const float a=d*(1+2*(gains&15)), b=d*(1+2*(gains>>4));
        group(y,grid::iq2s,q[0]+((high&3)<<8),0,signs8[signs[0]],a);
        group(y,grid::iq2s,q[1]+((high&12)<<6),0,signs8[signs[1]],a);
        group(y,grid::iq2s,q[2]+((high&48)<<4),0,signs8[signs[2]],b);
        group(y,grid::iq2s,q[3]+((high&192)<<2),0,signs8[signs[3]],b);
    }
}

template<bool xxs>
void iq3(const Byte* p,auto& y) {
    const float d=scale(p);
    for (int i=0;i<8;++i) {
        const auto* q=p+2+i*8;
        const auto* s=p+66+i*4;
        const unsigned packed=xxs ? read16(s)+(unsigned(read16(s+2))<<16) : p[66+i];
        const float gain=xxs ? d*.25f*(1+2*(packed>>28)) : d*(1+2*nibble(p+106,i));
        for (int k=0;k<4;++k,q+=2) {
            if constexpr (xxs) {
                const unsigned bits=(packed>>(7*k))&127;
                group(y,grid::iq3xxs,q[0],q[1],parity[bits],gain);
            } else {
                const auto a=q[0]+256*((packed>>(2*k))&1);
                const auto b=q[1]+256*((packed>>(2*k+1))&1);
                group(y,grid::iq3s,a,b,signs8[p[74+i*4+k]],gain);
            }
        }
    }
}

void nonlinear(const Byte* p,auto& y,float d) {
    constexpr auto table=[]{
        std::array<std::int8_t,16> t{};
        for (int i=0;i<16;++i) t[i]=std::int8_t(grid::iq4[i]);
        return t;
    }();
    const auto codebook=std::bit_cast<__m128i>(table);
    const auto q=bytes(p), mask=_mm_set1_epi8(15);
    store(y,_mm_shuffle_epi8(codebook,_mm_and_si128(q,mask)),d);
    store(y,_mm_shuffle_epi8(codebook,_mm_and_si128(_mm_srli_epi16(q,4),mask)),d);
}
void iq4_xs(const Byte* p,auto& y) {
    const float d=scale(p);
    const int high=read16(p+2);
    for (int g=0;g<8;++g) {
        const int s=nibble(p+4,g)+16*((high>>(2*g))&3)-32;
        nonlinear(p+8+16*g,y,d*s);
    }
}
void iq4_nl(const Byte* p,auto& y) { nonlinear(p+2,y,scale(p)); }

// IQ4_NL reads a half scale for every 32 weights. Check F16C once
// per projection, independently of AVX2 support.
#if defined(_MSC_VER) || defined(__F16C__)
bool native_half() {
#ifdef __F16C__
    return true;
#else
    static const bool available=[] {
        int registers[4];
        __cpuid(registers,1);
        return (registers[2]&(1<<29))!=0;
    }();
    return available;
#endif
}
void iq4_native(const Byte* p,auto& y) {
    const auto d=_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(read16(p))));
    nonlinear(p+2,y,d);
}
#endif

void q2(const Byte* p,auto& y) {
    for (int i=0;i<2;++i,p+=18) {
        const auto d=splat(scale(p));
        for (int g=0;g<2;++g) {
            std::uint64_t packed;
            std::memcpy(&packed,p+2+8*g,sizeof(packed));
            const auto q=_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(packed));
            auto codes=_mm256_or_si256(q,_mm256_slli_epi32(q,6));
            codes=_mm256_or_si256(codes,_mm256_slli_epi32(codes,12));
            const auto w=_mm256_sub_epi8(_mm256_and_si256(codes,_mm256_set1_epi32(0x03030303)),_mm256_set1_epi8(1));
            const auto lo=_mm256_castsi256_si128(w), hi=_mm256_extracti128_si256(w,1);
            y.add(_mm256_mul_ps(d,floats(lo)));
            y.add(_mm256_mul_ps(d,floats(_mm_srli_si128(lo,8))));
            y.add(_mm256_mul_ps(d,floats(hi)));
            y.add(_mm256_mul_ps(d,floats(_mm_srli_si128(hi,8))));
        }
    }
}

template<int bits>
void affine(const Byte* p,auto& y) {
    const float d=scale(p), m=scale(p+2);
    const auto* s=p+4;
    const auto* q=p+16+(bits==5 ? 32 : 0);
    for (int g=0;g<8;++g) {
        const float gain=d*(g<4 ? s[g]&63 : (s[g+4]&15)+16*(s[g-4]>>6));
        const float offset=m*(g<4 ? s[g+4]&63 : (s[g+4]>>4)+16*(s[g]>>6));
        for (int i=0;i<32;i+=16) {
            auto v=bytes(q+g/2*32+i);
            v=_mm_and_si128(g&1 ? _mm_srli_epi16(v,4) : v,_mm_set1_epi8(15));
            if constexpr (bits==5) {
                auto high=_mm_srl_epi16(bytes(p+16+i),_mm_cvtsi32_si128(g));
                v=_mm_or_si128(v,_mm_and_si128(_mm_slli_epi16(high,4),_mm_set1_epi8(16)));
            }
            store(y,v,gain,offset);
        }
    }
}

void q6(const Byte* p,auto& y) {
    const float d=scale(p+208);
    auto read=[](const Byte* v){return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v));};
    // Each pair of 32-byte planes supplies 128 signed six-bit weights.
    for (int h=0;h<2;++h) {
        const auto a=read(p+64*h), b=read(p+64*h+32), high=read(p+128+32*h);
        const auto* s=p+192+8*h;
        auto emit=[&](__m256i lo,__m256i hi,int i) {
            const auto q=_mm256_sub_epi8(_mm256_or_si256(
                _mm256_and_si256(lo,_mm256_set1_epi8(15)),
                _mm256_and_si256(hi,_mm256_set1_epi8(48))),_mm256_set1_epi8(32));
            store(y,_mm256_castsi256_si128(q),d*std::bit_cast<std::int8_t>(s[i]));
            store(y,_mm256_extracti128_si256(q,1),d*std::bit_cast<std::int8_t>(s[i+1]));
        };
        emit(a,_mm256_slli_epi16(high,4),0);
        emit(b,_mm256_slli_epi16(high,2),2);
        emit(_mm256_srli_epi16(a,4),high,4);
        emit(_mm256_srli_epi16(b,4),_mm256_srli_epi16(high,2),6);
    }
}

void q8(const Byte* p,auto& y) {
    const float d=scale(p);
    store(y,bytes(p+2),d);
    store(y,bytes(p+18),d);
}

void bfloat(const Byte* p,auto& y) {
    for (int i=0;i<32;i+=8) {
        const auto q=_mm256_cvtepu16_epi32(bytes(p+2*i));
        y.add(_mm256_castsi256_ps(_mm256_slli_epi32(q,16)));
    }
}

template<int tile>
void product(const float* w,const float* x,unsigned cols,float* y,unsigned out) {
    __m256 a[tile]{}, b[tile]{};
    for (unsigned k=0;k<cols;k+=16) {
        const auto lo=_mm256_load_ps(w+k), hi=_mm256_load_ps(w+k+8);
        for (int i=0;i<tile;++i) {
            a[i]=_mm256_add_ps(a[i],_mm256_mul_ps(lo,_mm256_loadu_ps(x+i*cols+k)));
            b[i]=_mm256_add_ps(b[i],_mm256_mul_ps(hi,_mm256_loadu_ps(x+i*cols+k+8)));
        }
    }
    for (int i=0;i<tile;++i) y[i*out]=finish(a[i],b[i]);
}

template<unsigned Rows,class D>
void sparse(const Projection& p,unsigned lo,unsigned hi,const float* x,float* y,D decode) {
    const auto* src=p.data+lo*(p.cols/p.code.width*p.code.bytes);
    for (unsigned j=lo;j<hi;++j) {
        Dots<Rows> dot{x,p.cols};
        for (unsigned k=0;k<p.cols;k+=p.code.width,src+=p.code.bytes) decode(src,dot);
        y[j]=finish(dot.a,dot.b);
        y[p.out+j]=finish(dot.c,dot.d);
        if constexpr (Rows>=3) y[2*p.out+j]=finish(dot.e,dot.f);
        if constexpr (Rows==4) y[3*p.out+j]=finish(dot.g,dot.h);
    }
}

template<class D>
void project(const Projection& p,unsigned lo,unsigned hi,unsigned n,const float* x,float* y,D decode) {
    const auto stride=p.cols/p.code.width*p.code.bytes;
    const auto* src=p.data+lo*stride;
    if (n==1) {
        for (unsigned j=lo;j<hi;++j) {
            Single dot{x};
            for (unsigned k=0;k<p.cols;k+=p.code.width,src+=p.code.bytes) decode(src,dot);
            y[j]=finish(dot.a,dot.b);
        }
        return;
    }
    // Down has short rows. Expanding one row and reusing it in product<2>
    // costs less there than carrying four live sums through its decoder.
    if (n==2 && p.cols>hidden) return sparse<2>(p,lo,hi,x,y,decode);
    alignas(64) float w[4*width];
    for (unsigned j=lo;j<hi;++j) {
        Unpack row{w};
        for (unsigned k=0;k<p.cols;k+=p.code.width,src+=p.code.bytes) decode(src,row);
        unsigned i=0;
        for (;i+4<=n;i+=4) product<4>(w,x+i*p.cols,p.cols,y+i*p.out+j,p.out);
        switch (n-i) {
        case 3: product<3>(w,x+i*p.cols,p.cols,y+i*p.out+j,p.out); break;
        case 2: product<2>(w,x+i*p.cols,p.cols,y+i*p.out+j,p.out); break;
        case 1: product<1>(w,x+i*p.cols,p.cols,y+i*p.out+j,p.out); break;
        }
    }
}
} // namespace

// Divide before ranking: rounded probabilities can tie even for different
// logits. Pick the first winning block and lane, then refresh just that block.
void rank_experts_avx2(float* logits,float total,Pick* picks) {
    static_assert(experts==16*32);
    auto max8=[](__m256 x) {
        auto v=_mm_max_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
        v=_mm_max_ps(v,_mm_movehl_ps(v,v));
        return _mm_cvtss_f32(_mm_max_ss(v,_mm_shuffle_ps(v,v,0x55)));
    };
    auto max32=[&](const float* p) {
        const auto a=_mm256_max_ps(_mm256_loadu_ps(p),_mm256_loadu_ps(p+8));
        const auto b=_mm256_max_ps(_mm256_loadu_ps(p+16),_mm256_loadu_ps(p+24));
        return max8(_mm256_max_ps(a,b));
    };
    auto first=[](const float* p,unsigned n,__m256 goal) {
        unsigned mask=0;
        for (unsigned j=0;j<n;j+=8)
            mask|=unsigned(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p+j),goal,_CMP_EQ_OQ)))<<j;
        return unsigned(std::countr_zero(mask));
    };
    alignas(32) float peaks[16];
    for (unsigned i=0;i<experts;i+=32) {
        auto* p=logits+i;
        for (unsigned j=0;j<32;j+=8)
            _mm256_storeu_ps(p+j,_mm256_div_ps(_mm256_loadu_ps(p+j),splat(total)));
        peaks[i/32]=max32(p);
    }
    for (unsigned i=0;i<active;++i) {
        const auto best=max8(_mm256_max_ps(_mm256_load_ps(peaks),_mm256_load_ps(peaks+8)));
        const auto block=first(peaks,16,splat(best));
        auto* p=logits+32*block;
        const auto lane=first(p,32,splat(best));
        picks[i]={32*block+lane,best};
        p[lane]=-1.f;
        peaks[block]=max32(p);
    }
    for (unsigned i=0;i<active;++i) logits[picks[i].expert]=picks[i].weight;
}

// Keep dot()'s sixteen running sums. Normalize the query as it is read,
// then combine the residual update with the value's sum of squares.
void ple_gate_avx2(float* key,float* dst,const float* value,const float* kn,const float* qn,
                   const float* cn,float eps) {
    auto sum=[](auto term) {
        __m256 lo{},hi{};
        for (unsigned j=0;j<width;j+=16) {
            lo=_mm256_add_ps(lo,term(j));
            hi=_mm256_add_ps(hi,term(j+8));
        }
        return finish(lo,hi);
    };
    auto inverse=[&](float norm) { return splat(1.f/std::sqrt(norm/width+eps)); };
    auto rms=[&](const float* row) {
        return inverse(sum([&](unsigned j) {
            const auto v=_mm256_loadu_ps(row+j);
            return _mm256_mul_ps(v,v);
        }));
    };
    auto scale=[](const float* p,__m256 inv,const float* weight) {
        return _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(p),inv),_mm256_loadu_ps(weight));
    };
    const auto ki=rms(key),qi=rms(dst);
    const auto score=sum([&](unsigned j) {
        return _mm256_mul_ps(scale(key+j,ki,kn+j),scale(dst+j,qi,qn+j));
    })/std::sqrt(float(width));
    const auto gain=splat(ple_gain(score,eps));
    const auto vi=inverse(sum([&](unsigned j) {
        const auto v=_mm256_mul_ps(gain,_mm256_loadu_ps(value+j));
        _mm256_storeu_ps(key+j,v);
        _mm256_storeu_ps(dst+j,_mm256_add_ps(_mm256_loadu_ps(dst+j),v));
        return _mm256_mul_ps(v,v);
    }));
    for (unsigned j=0;j<width;j+=8) _mm256_storeu_ps(key+j,scale(key+j,vi,cn+j));
}

// Transpose one stream's depthwise taps once per worker. Keep the scalar
// exp, ordered tap sum and reciprocal before the final product.
void ple_filter_avx2(float* residual,const float* key,const float* history,const float* kernel,
                     unsigned begin,unsigned lo,unsigned hi) {
    constexpr unsigned stack=4*width;
    alignas(32) float taps[4][width];
    for (unsigned off=0;off<stack;off+=width) {
        for (unsigned j=0;j<width;++j)
            for (unsigned t=0;t<4;++t) taps[t][j]=kernel[(off+j)*4+t];
        for (auto i=lo;i<hi;++i) {
            auto lag=[&](unsigned d) {
                return (i>=d ? key+(i-d)*stack : history+(begin+i+9-d)%9*stack)+off;
            };
            const auto *a=lag(9),*b=lag(6),*c=lag(3),*x=lag(0);
            auto* dst=residual+i*stack+off;
            for (unsigned j=0;j<width;j+=16) {
                alignas(32) float y[16],e[16];
                for (unsigned h=0;h<16;h+=8) {
                    auto term=[&](unsigned t,const float* p) {
                        return _mm256_mul_ps(_mm256_load_ps(taps[t]+j+h),_mm256_loadu_ps(p+j+h));
                    };
                    auto v=_mm256_add_ps(term(0,a),term(1,b));
                    v=_mm256_add_ps(v,term(2,c));
                    _mm256_store_ps(y+h,_mm256_add_ps(v,term(3,x)));
                }
                for (unsigned h=0;h<16;++h) e[h]=std::exp(-y[h]);
                for (unsigned h=0;h<16;h+=8) {
                    const auto g=_mm256_div_ps(splat(1.f),_mm256_add_ps(splat(1.f),_mm256_load_ps(e+h)));
                    const auto v=_mm256_mul_ps(_mm256_load_ps(y+h),g);
                    _mm256_storeu_ps(dst+j+h,_mm256_add_ps(_mm256_loadu_ps(dst+j+h),v));
                }
            }
        }
    }
}

void recurrent_step_avx2(float* memory,const float* q,const float* k,const float* v,
                         float decay,float beta,float* y) {
    const auto d=_mm256_set1_ps(decay);
    for (unsigned j=0;j<recurrent_width;++j) {
        auto* m=memory+j*recurrent_width;
        __m256 a{},b{};
        for (unsigned t=0;t<recurrent_width;t+=16) {
            a=_mm256_add_ps(a,_mm256_mul_ps(_mm256_loadu_ps(k+t),_mm256_loadu_ps(m+t)));
            b=_mm256_add_ps(b,_mm256_mul_ps(_mm256_loadu_ps(k+t+8),_mm256_loadu_ps(m+t+8)));
        }
        const auto delta=_mm256_set1_ps((v[j]-decay*finish(a,b))*beta);
        a=b=_mm256_setzero_ps();
        // The updated state is already in registers: accumulate its output
        // before releasing it, preserving the two 8-lane non-fused sums.
        for (unsigned t=0;t<recurrent_width;t+=16) {
            const auto lo=_mm256_add_ps(_mm256_mul_ps(d,_mm256_loadu_ps(m+t)),
                                       _mm256_mul_ps(delta,_mm256_loadu_ps(k+t)));
            const auto hi=_mm256_add_ps(_mm256_mul_ps(d,_mm256_loadu_ps(m+t+8)),
                                       _mm256_mul_ps(delta,_mm256_loadu_ps(k+t+8)));
            _mm256_storeu_ps(m+t,lo);
            _mm256_storeu_ps(m+t+8,hi);
            a=_mm256_add_ps(a,_mm256_mul_ps(_mm256_loadu_ps(q+t),lo));
            b=_mm256_add_ps(b,_mm256_mul_ps(_mm256_loadu_ps(q+t+8),hi));
        }
        y[j]=finish(a,b);
    }
}

void rows_avx2(const Projection& p,unsigned lo,unsigned hi,unsigned n,const float* x,float* y) {
    const auto& c=p.code;
#define AE_FLASH_AVX2(type,fn) if (c.name==#type) \
    return project(p,lo,hi,n,x,y,[](const Byte* src,auto& dst){fn(src,dst);})
    auto gate=[&](auto decode) {
        if (p.cols>hidden && n==3) return sparse<3>(p,lo,hi,x,y,decode);
        if (p.cols>hidden && n==4) return sparse<4>(p,lo,hi,x,y,decode);
        project(p,lo,hi,n,x,y,decode);
    };
    if (c.name=="IQ3_S") return gate([](const Byte* src,auto& dst) { iq3<false>(src,dst); });
    if (c.name=="IQ3_XXS") return gate([](const Byte* src,auto& dst) { iq3<true>(src,dst); });
    if (c.name=="IQ2_S") return gate([](const Byte* src,auto& dst) { iq2(src,dst); });
#if defined(_MSC_VER) || defined(__F16C__)
    if (c.name=="IQ4_NL" && native_half())
        return project(p,lo,hi,n,x,y,[](const Byte* src,auto& dst) { iq4_native(src,dst); });
#endif
    AE_FLASH_AVX2(IQ4_NL,iq4_nl);
    AE_FLASH_AVX2(IQ4_XS,iq4_xs);
    AE_FLASH_AVX2(Q2_0,q2);
    AE_FLASH_AVX2(Q4_K,affine<4>);
    AE_FLASH_AVX2(Q5_K,affine<5>);
    AE_FLASH_AVX2(Q6_K,q6);
    AE_FLASH_AVX2(Q8_0,q8);
    AE_FLASH_AVX2(BF16,bfloat);
#undef AE_FLASH_AVX2
    throw std::invalid_argument("unknown Flash AVX2 codec");
}
} // namespace ae::flash::detail
#endif
