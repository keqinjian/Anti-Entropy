#include "cpu_projection.detail.hpp"

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#include <cstring>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ae::cpu::projection_detail {
namespace {
using flash::quant::nibble;
using flash::quant::scale;
using fp16::read16;

__m128i bytes16(const Byte* p) {return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));}
__m256i bytes32(const Byte* p) {return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));}
__m256 floats(__m128i v) {return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));}

constexpr bool geometry(std::string_view name,unsigned width,unsigned bytes) {
    for (const auto& c:flash::quant::codecs)
        if (c.name==name) return c.width==width && c.bytes==bytes;
    return false;
}
static_assert(geometry("Q6_K",256,210) && geometry("Q8_0",32,34) &&
              geometry("IQ3_S",256,110) && geometry("IQ3_XXS",256,98) &&
              geometry("Q4_K",256,144) && geometry("Q5_K",256,176) &&
              geometry("IQ4_XS",256,136) && geometry("IQ4_NL",32,18));
constexpr bool signed_magnitudes(const auto& grid) {
    for (const auto& row:grid)
        for (auto v:row) if (!v || v>127) return false;
    return true;
}
static_assert(signed_magnitudes(flash::grid::iq3s) && signed_magnitudes(flash::grid::iq3xxs));

float reduce(const __m256* a) {
    const auto v=_mm256_add_ps(_mm256_add_ps(a[0],a[2]),_mm256_add_ps(a[1],a[3]));
    auto t=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    t=_mm_add_ps(t,_mm_movehl_ps(t,t));
    return _mm_cvtss_f32(_mm_add_ss(t,_mm_shuffle_ps(t,t,1)));
}

// Four 8-lane accumulators correspond exactly to 32 CUDA logical lanes.
// Reuse each decoded vector in the next independent token's FMA.
template<unsigned Rows,bool Cache=false>
struct Dots {
    const float* x;
    std::size_t cols;
    float* cache=nullptr;
    __m256 sums[Rows][4]{};

    template<unsigned Lane>
    void add(__m256 w,std::size_t pos) {
        if constexpr (Cache) _mm256_store_ps(cache+pos,w);
        for (unsigned r=0;r<Rows;++r)
            sums[r][Lane]=_mm256_fmadd_ps(w,_mm256_loadu_ps(x+r*cols+pos),sums[r][Lane]);
    }
    void decoded(const float* w,std::size_t pos) {
        add<0>(_mm256_loadu_ps(w),pos);
        add<1>(_mm256_loadu_ps(w+8),pos+8);
        add<2>(_mm256_loadu_ps(w+16),pos+16);
        add<3>(_mm256_loadu_ps(w+24),pos+24);
    }
    void affine32(__m256i q,float gain,float offset,std::size_t pos) {
        const auto lo=_mm256_castsi256_si128(q), hi=_mm256_extracti128_si256(q,1);
        const auto d=_mm256_set1_ps(gain), m=_mm256_set1_ps(offset);
        // Preserve the scalar reconstruction: rounded gain*code, then
        // subtraction of the offset, before the strict lane FMA.
        add<0>(_mm256_sub_ps(_mm256_mul_ps(d,floats(lo)),m),pos);
        add<1>(_mm256_sub_ps(_mm256_mul_ps(d,floats(_mm_srli_si128(lo,8))),m),pos+8);
        add<2>(_mm256_sub_ps(_mm256_mul_ps(d,floats(hi)),m),pos+16);
        add<3>(_mm256_sub_ps(_mm256_mul_ps(d,floats(_mm_srli_si128(hi,8))),m),pos+24);
    }
    void signed32(__m256i q,float d0,float d1,std::size_t pos) {
        const auto lo=_mm256_castsi256_si128(q), hi=_mm256_extracti128_si256(q,1);
        const auto a=_mm256_set1_ps(d0), b=_mm256_set1_ps(d1);
        add<0>(_mm256_mul_ps(a,floats(lo)),pos);
        add<1>(_mm256_mul_ps(a,floats(_mm_srli_si128(lo,8))),pos+8);
        add<2>(_mm256_mul_ps(b,floats(hi)),pos+16);
        add<3>(_mm256_mul_ps(b,floats(_mm_srli_si128(hi,8))),pos+24);
    }
};

// Native Q6_K groups (same two halves and four bit planes per half as
// cpu_experts_avx2). Signed scales are independent for each 16-value group.
void q6(const Byte* p,std::size_t pos,auto& dots) {
    const float d=scale(p+208);
    for (unsigned h=0;h<2;++h) {
        auto high=bytes32(p+128+32*h);
        for (unsigned i=0;i<4;++i) {
            auto low=bytes32(p+64*h+(i&1)*32);
            if (i>=2) low=_mm256_srli_epi16(low,4);
            const auto q=_mm256_sub_epi8(_mm256_or_si256(
                _mm256_and_si256(low,_mm256_set1_epi8(15)),
                _mm256_and_si256(_mm256_slli_epi16(high,4),_mm256_set1_epi8(48))),
                _mm256_set1_epi8(32));
            const auto* s=p+192+h*8+i*2;
            dots.signed32(q,d*std::bit_cast<std::int8_t>(s[0]),d*std::bit_cast<std::int8_t>(s[1]),
                          pos+h*128+i*32);
            high=_mm256_srli_epi16(high,2);
        }
    }
}
void q8(const Byte* p,std::size_t pos,auto& dots) {
    const auto d=scale(p);
    dots.signed32(bytes32(p+2),d,d,pos);
}

inline constexpr auto sign_words=[] {
    std::array<std::uint64_t,256> table{};
    for (unsigned i=0;i<table.size();++i)
        for (unsigned j=0;j<8;++j)
            table[i]|=std::uint64_t((i>>j)&1 ? 255 : 1)<<(8*j);
    return table;
}();
inline constexpr auto parity_words=[] {
    std::array<std::uint64_t,128> table{};
    for (unsigned i=0;i<table.size();++i) table[i]=sign_words[i+128*(std::popcount(i)&1)];
    return table;
}();

// Same original codebooks as the portable decoder. Two 4-value words use
// one sign byte and one group scale; no packed weight conversion/cache.
template<bool Xxs>
__m256 iq3_group(const Byte* p,unsigned i,unsigned g,unsigned packed,float gain) {
    const auto* q=p+2+8*i+2*g;
    std::uint64_t codes,signs;
    if constexpr (Xxs) {
        codes=std::bit_cast<std::uint32_t>(flash::grid::iq3xxs[q[0]]) |
             (std::uint64_t(std::bit_cast<std::uint32_t>(flash::grid::iq3xxs[q[1]]))<<32);
        signs=parity_words[(packed>>(7*g))&127];
    } else {
        const auto a=q[0]+256*((packed>>(2*g))&1), b=q[1]+256*((packed>>(2*g+1))&1);
        codes=std::bit_cast<std::uint32_t>(flash::grid::iq3s[a]) |
             (std::uint64_t(std::bit_cast<std::uint32_t>(flash::grid::iq3s[b]))<<32);
        signs=sign_words[p[74+4*i+g]];
    }
    // IQ magnitudes are positive signed-byte values; sign then convert.
    // The scale/magnitude product is exact in FP32 for finite FP16 scales.
    const auto s=_mm_sign_epi8(_mm_cvtsi64_si128(std::bit_cast<std::int64_t>(codes)),
                               _mm_cvtsi64_si128(std::bit_cast<std::int64_t>(signs)));
    return _mm256_mul_ps(_mm256_set1_ps(gain),floats(s));
}
template<bool Xxs>
void iq3(const Byte* p,std::size_t pos,auto& dots) {
    const float d=scale(p);
    for (unsigned i=0;i<8;++i) {
        const auto* s=p+66+i*4;
        const unsigned packed=Xxs ? read16(s)+(unsigned(read16(s+2))<<16) : p[66+i];
        const float gain=Xxs ? d*.25f*(1+2*(packed>>28)) : d*(1+2*nibble(p+106,i));
        dots.template add<0>(iq3_group<Xxs>(p,i,0,packed,gain),pos+i*32);
        dots.template add<1>(iq3_group<Xxs>(p,i,1,packed,gain),pos+i*32+8);
        dots.template add<2>(iq3_group<Xxs>(p,i,2,packed,gain),pos+i*32+16);
        dots.template add<3>(iq3_group<Xxs>(p,i,3,packed,gain),pos+i*32+24);
    }
}

// K affine blocks share one low-nibble plane between adjacent groups;
// Q5 also supplies the fifth bit from 32 packed per-channel bitfields.
// Keep the original scale/min reconstruction and lane order.
template<bool Five>
void affine(const Byte* p,std::size_t pos,auto& dots) {
    const float d=scale(p),m=scale(p+2);
    const auto* scales=p+4;
    const auto* low=p+16+(Five?32:0);
    __m256i high{};
    if constexpr (Five) high=bytes32(p+16);
    for (unsigned g=0;g<8;++g) {
        auto q=bytes32(low+(g/2)*32);
        if (g&1) q=_mm256_srli_epi16(q,4);
        q=_mm256_and_si256(q,_mm256_set1_epi8(15));
        if constexpr (Five) {
            const auto bit=_mm256_and_si256(high,_mm256_set1_epi8(1));
            q=_mm256_or_si256(q,_mm256_slli_epi16(bit,4));
            // Neighbor-byte bits enter bit seven only; we consume bit
            // zero before each of the eight shifts, so they never reach it.
            high=_mm256_srli_epi16(high,1);
        }
        const float gain=d*(g<4 ? scales[g]&63 : (scales[g+4]&15)+16*(scales[g-4]>>6));
        const float offset=m*(g<4 ? scales[g+4]&63 : (scales[g+4]>>4)+16*(scales[g]>>6));
        dots.affine32(q,gain,offset,pos+32*g);
    }
}

static_assert(std::size(flash::grid::iq4)==16);
static_assert([] {
    for (auto x:flash::grid::iq4) if (x<-128 || x>127) return false;
    return true;
}());
constexpr auto iq4_codebook=[] {
    std::array<std::int8_t,16> table{};
    for (unsigned i=0;i<table.size();++i) table[i]=std::int8_t(flash::grid::iq4[i]);
    return table;
}();
void nonlinear(const Byte* p,float gain,std::size_t pos,auto& dots) {
    const auto table=std::bit_cast<__m128i>(iq4_codebook);
    const auto q=bytes16(p),mask=_mm_set1_epi8(15);
    const auto lo=_mm_shuffle_epi8(table,_mm_and_si128(q,mask));
    const auto hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(q,4),mask));
    dots.signed32(_mm256_inserti128_si256(_mm256_castsi128_si256(lo),hi,1),gain,gain,pos);
}
template<bool Xs>
void iq4(const Byte* p,std::size_t pos,auto& dots) {
    const float d=scale(p);
    if constexpr (Xs) {
        const unsigned high=read16(p+2);
        for (unsigned i=0;i<8;++i) {
            const int s=nibble(p+4,i)+16*int((high>>(2*i))&3)-32;
            nonlinear(p+8+16*i,d*s,pos+32*i,dots);
        }
    } else nonlinear(p+2,d,pos,dots);
}
__m256 bf16(const Byte* p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bytes16(p)),16));
}
__m256 f32(const Byte* p) {
    // The input is an arbitrary byte view, not necessarily a float object.
    __m256 v;
    std::memcpy(&v,p,sizeof(v));
    return v;
}
bool native_half() {
#if defined(_MSC_VER)
    static const bool supported=[] {
        int regs[4];
        __cpuid(regs,1);
        return (regs[2]&(1<<29))!=0;
    }();
    return supported;
#else
    return __builtin_cpu_supports("f16c");
#endif
}
#if !defined(_MSC_VER)
__attribute__((target("f16c")))
#endif
void half32(const Byte* p,float* decoded) {
    for(unsigned i=0;i<32;i+=8) _mm256_store_ps(decoded+i,_mm256_cvtph_ps(bytes16(p+2*i)));
}
template<Kind K>
void dense(const Byte* p,std::size_t pos,auto& dots) {
    if constexpr (K==Kind::F32) {
        dots.template add<0>(f32(p),pos);
        dots.template add<1>(f32(p+32),pos+8);
        dots.template add<2>(f32(p+64),pos+16);
        dots.template add<3>(f32(p+96),pos+24);
    } else if constexpr (K==Kind::BF16) {
        dots.template add<0>(bf16(p),pos);
        dots.template add<1>(bf16(p+16),pos+8);
        dots.template add<2>(bf16(p+32),pos+16);
        dots.template add<3>(bf16(p+48),pos+24);
    } else {
        // AVX2/FMA does not imply F16C. Keep a checked portable conversion.
        alignas(32) float decoded[32];
        if (native_half()) half32(p,decoded);
        else for (unsigned i=0;i<32;++i) decoded[i]=fp16::scale(read16(p+2*i));
        dots.decoded(decoded,pos);
    }
}

template<unsigned Rows,Kind K,bool Cache=false>
void tile(const View& v,std::size_t first,std::size_t last,std::size_t row,float* cache=nullptr) {
    for (std::size_t j=first;j<last;++j) {
        Dots<Rows,Cache> dots{v.input+row*v.cols,v.cols,cache};
        const Byte* p=v.weights+j*v.pitch;
        if constexpr (K==Kind::F32||K==Kind::F16||K==Kind::BF16) {
            constexpr unsigned stride=K==Kind::F32 ? 128 : 64;
            for (std::size_t k=0;k<v.cols;k+=32,p+=stride) dense<K>(p,k,dots);
        } else {
            constexpr unsigned width=K==Kind::Q8||K==Kind::IQ4_NL ? 32 : 256;
            constexpr unsigned bytes=K==Kind::Q8 ? 34 : K==Kind::Q6 ? 210 :
                K==Kind::IQ3_S ? 110 : K==Kind::IQ3_XXS ? 98 :
                K==Kind::Q4 ? 144 : K==Kind::Q5 ? 176 : K==Kind::IQ4_XS ? 136 : 18;
            for (std::size_t k=0;k<v.cols;k+=width,p+=bytes) {
                if constexpr (K==Kind::Q6) q6(p,k,dots);
                else if constexpr (K==Kind::Q8) q8(p,k,dots);
                else if constexpr (K==Kind::Q4||K==Kind::Q5) affine<K==Kind::Q5>(p,k,dots);
                else if constexpr (K==Kind::IQ4_XS||K==Kind::IQ4_NL) iq4<K==Kind::IQ4_XS>(p,k,dots);
                else {
                    static_assert(K==Kind::IQ3_S||K==Kind::IQ3_XXS);
                    iq3<K==Kind::IQ3_XXS>(p,k,dots);
                }
            }
        }
        for (unsigned r=0;r<Rows;++r) v.output[(row+r)*v.output_stride+j]=reduce(dots.sums[r]);
    }
}

template<unsigned Rows>
void reused(const View& v,std::size_t j,std::size_t row,const float* cache) {
    Dots<Rows> dots{v.input+row*v.cols,v.cols};
    for (std::size_t k=0;k<v.cols;k+=32) dots.decoded(cache+k,k);
    for (unsigned r=0;r<Rows;++r) v.output[(row+r)*v.output_stride+j]=reduce(dots.sums[r]);
}

// The specialized Qwen CPU expert already reuses one unpacked row after
// the first two inputs. Do the same for wider groups, with a fixed scratch
// ceiling independent of matrix/channel count. No persistent decoded weights.
// At most one 8 KiB FP32 row per worker; wider rows did not benefit.
constexpr std::size_t shared_columns=2048;
template<Kind K>
void shared(const View& v,std::size_t first,std::size_t last) {
    alignas(32) float cache[shared_columns];
    for (std::size_t j=first;j<last;++j) {
        tile<2,K,true>(v,j,j+1,0,cache);
        std::size_t row=2;
        for (;v.rows-row>=2;row+=2) reused<2>(v,j,row,cache);
        if (row<v.rows) reused<1>(v,j,row,cache);
    }
}

template<Kind K>
void project(const View& v,std::size_t first,std::size_t last) {
    if (v.rows<=4) {
        switch(v.rows) {
            case 1: return tile<1,K>(v,first,last,0);
            case 2: return tile<2,K>(v,first,last,0);
            case 3: return tile<3,K>(v,first,last,0);
            case 4: return tile<4,K>(v,first,last,0);
            default: return;
        }
    }
    // Large Q6 groups benefit from retaining a single row, as in the
    // specialized expert path. Wider/unproven cases keep bounded direct tiles.
    if constexpr (K==Kind::Q6)
        if (v.cols<=shared_columns) return shared<K>(v,first,last);
    // Retain cache locality of a single packed weight row across token tiles.
    for (std::size_t j=first;j<last;++j) {
        std::size_t row=0;
        for (;v.rows-row>=4;row+=4) tile<4,K>(v,j,j+1,row);
        switch(v.rows-row) {
            case 1: tile<1,K>(v,j,j+1,row); break;
            case 2: tile<2,K>(v,j,j+1,row); break;
            case 3: tile<3,K>(v,j,j+1,row); break;
        }
    }
}
} // namespace

void avx2(const View& v,std::size_t first,std::size_t last) {
    switch(v.format.kind) {
        case Kind::Q4: return project<Kind::Q4>(v,first,last);
        case Kind::Q5: return project<Kind::Q5>(v,first,last);
        case Kind::IQ4_XS: return project<Kind::IQ4_XS>(v,first,last);
        case Kind::IQ4_NL: return project<Kind::IQ4_NL>(v,first,last);
        case Kind::Q6: return project<Kind::Q6>(v,first,last);
        case Kind::Q8: return project<Kind::Q8>(v,first,last);
        case Kind::IQ3_S: return project<Kind::IQ3_S>(v,first,last);
        case Kind::IQ3_XXS: return project<Kind::IQ3_XXS>(v,first,last);
        case Kind::F32: return project<Kind::F32>(v,first,last);
        case Kind::F16: return project<Kind::F16>(v,first,last);
        case Kind::BF16: return project<Kind::BF16>(v,first,last);
    }
}
} // namespace ae::cpu::projection_detail
#else
namespace ae::cpu::projection_detail {
void avx2(const View& v,std::size_t first,std::size_t last) {scalar(v,first,last);}
}
#endif
