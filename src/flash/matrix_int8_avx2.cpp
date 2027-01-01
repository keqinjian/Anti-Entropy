#include "matrix_int8.hpp"

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#include <cstring>

namespace ae::flash::detail {
namespace {
using quant::read16;
using quant::nibble;

__m256i bytes32(const Byte* p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}
float half(const Byte* p) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(read16(p)))); }

__m256i quantize32(const float* x,float d) {
    const auto sign=_mm256_set1_ps(-0.f);
    const auto gain=_mm256_set1_ps(d);
    auto group=[&](unsigned i) {
        const auto v=_mm256_loadu_ps(x+i);
        const auto mag=_mm256_min_ps(_mm256_div_ps(_mm256_andnot_ps(sign,v),gain),_mm256_set1_ps(127.f));
        // Match rounded magnitude, ties away from zero. Adding 0.5 before
        // truncation could round a value immediately below the tie upward.
        const auto whole=_mm256_round_ps(mag,_MM_FROUND_TO_ZERO|_MM_FROUND_NO_EXC);
        const auto inc=_mm256_and_ps(_mm256_cmp_ps(_mm256_sub_ps(mag,whole),_mm256_set1_ps(.5f),_CMP_GE_OQ),
                                     _mm256_set1_ps(1.f));
        return _mm256_sign_epi32(_mm256_cvttps_epi32(_mm256_add_ps(whole,inc)),_mm256_castps_si256(v));
    };
    const auto lo=_mm256_packs_epi32(group(0),group(8));
    const auto hi=_mm256_packs_epi32(group(16),group(24));
    return _mm256_permutevar8x32_epi32(_mm256_packs_epi16(lo,hi),_mm256_setr_epi32(0,4,1,5,2,6,3,7));
}

float peak32(const float* x) {
    // Integer ordering of positive float bit patterns also detects NaNs,
    // infinities and subnormals, independently of DAZ in MXCSR.
    __m256i peak{};
    for (unsigned i=0;i<32;i+=8) {
        const auto mag=_mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(x+i)),_mm256_set1_epi32(0x7fffffff));
        peak=_mm256_max_epu32(peak,mag);
    }
    auto m=_mm_max_epu32(_mm256_castsi256_si128(peak),_mm256_extracti128_si256(peak,1));
    m=_mm_max_epu32(m,_mm_shuffle_epi32(m,0x4e));
    m=_mm_max_epu32(m,_mm_shuffle_epi32(m,0xb1));
    return std::bit_cast<float>(std::uint32_t(_mm_cvtsi128_si32(m)));
}

float finish(__m256 a) {
    auto t=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
    t=_mm_add_ps(t,_mm_movehl_ps(t,t));
    return _mm_cvtss_f32(_mm_add_ss(t,_mm_shuffle_ps(t,t,0x55)));
}

// The AVX2 dot uses unsigned magnitudes and signed activations, with no
// saturating intermediate and no overflow even at the signed scale limits.
static_assert(2*128*127 <= 32767);
static_assert(4*128*127*128 <= 2147483647);
constexpr bool bounded_grid(const auto& table) {
    for (const auto& row:table) for (auto v:row) if (v>128) return false;
    return true;
}
static_assert(bounded_grid(grid::iq2s) && bounded_grid(grid::iq3s) && bounded_grid(grid::iq3xxs));
static_assert([] {
    for (int v:grid::iq4) if (v < -128 || v > 127) return false;
    return true;
}());

template<unsigned Rows,bool Fused>
struct Dots {
    const Int8Block* input;
    unsigned groups;
    __m256 sum[Rows]{};

    void add(unsigned k,__m256i mag,__m256i sign,float d,int s0=1,int s1=1) {
        // A pair contains at most 2*128*127=32512, so maddubs cannot
        // saturate. The second madd folds in the signed integer scales
        // (at most 128) in int32, well below the accumulation limit.
        const auto scales=_mm256_set_m128i(_mm_set1_epi16(short(s1)),_mm_set1_epi16(short(s0)));
        for (unsigned i=0;i<Rows;++i) {
            const auto& b=input[i*groups+k];
            const auto x=_mm256_load_si256(reinterpret_cast<const __m256i*>(b.values.data()));
            const auto pair=_mm256_maddubs_epi16(mag,_mm256_sign_epi8(x,sign));
            const auto partial=_mm256_cvtepi32_ps(_mm256_madd_epi16(pair,scales));
            const auto gain=_mm256_set1_ps(d*b.scale);
            if constexpr (Fused) sum[i]=_mm256_fmadd_ps(partial,gain,sum[i]);
            else sum[i]=_mm256_add_ps(sum[i],_mm256_mul_ps(partial,gain));
        }
    }
    void signed_group(unsigned k,__m256i w,float d,int s0=1,int s1=1) {
        add(k,_mm256_abs_epi8(w),w,d,s0,s1);
    }
};

inline constexpr auto signs=[] {
    std::array<std::uint64_t,256> table{};
    for (unsigned i=0;i<table.size();++i)
        for (unsigned j=0;j<8;++j)
            table[i]|=std::uint64_t((i>>j)&1 ? 255 : 1)<<(8*j);
    return table;
}();
inline constexpr auto parity=[] {
    std::array<std::uint64_t,128> table{};
    for (unsigned i=0;i<table.size();++i) table[i]=signs[i+128*(std::popcount(i)&1)];
    return table;
}();

// Keep the original codebooks, not a second copy with an independent layout.
template<class Grid>
constexpr auto words(const Grid& grid) {
    std::array<int,std::tuple_size_v<Grid>> table{};
    for (unsigned i=0;i<grid.size();++i) table[i]=std::bit_cast<int>(grid[i]);
    return table;
}
inline constexpr auto iq3s=words(grid::iq3s);
inline constexpr auto iq3xxs=words(grid::iq3xxs);

__m256i nonlinear(const Byte* p) {
    constexpr auto codes=[] {
        std::array<std::int8_t,16> table{};
        for (unsigned i=0;i<table.size();++i) table[i]=std::int8_t(grid::iq4[i]);
        return table;
    }();
    const auto table=std::bit_cast<__m128i>(codes);
    const auto q=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), mask=_mm_set1_epi8(15);
    const auto lo=_mm_shuffle_epi8(table,_mm_and_si128(q,mask));
    const auto hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(q,4),mask));
    return _mm256_set_m128i(hi,lo);
}

void iq4_nl(const Byte* p,unsigned k,auto& dots) {
    dots.signed_group(k,nonlinear(p+2),half(p));
}
void iq4_xs(const Byte* p,unsigned k,auto& dots) {
    const float d=half(p);
    const unsigned high=read16(p+2);
    for (unsigned g=0;g<8;++g) {
        const int s=nibble(p+4,g)+16*int((high>>(2*g))&3)-32;
        dots.signed_group(k+g,nonlinear(p+8+16*g),d,s,s);
    }
}
void q8(const Byte* p,unsigned k,auto& dots) {
    dots.signed_group(k,bytes32(p+2),half(p));
}
void q6(const Byte* p,unsigned k,auto& dots) {
    const float d=half(p+208);
    for (unsigned h=0;h<2;++h) {
        const auto a=bytes32(p+64*h), b=bytes32(p+64*h+32), high=bytes32(p+128+32*h);
        auto emit=[&](unsigned g,__m256i lo,__m256i hi) {
            const auto raw=_mm256_or_si256(_mm256_and_si256(lo,_mm256_set1_epi8(15)),
                                          _mm256_and_si256(hi,_mm256_set1_epi8(48)));
            const auto w=_mm256_sub_epi8(raw,_mm256_set1_epi8(32));
            const int s0=std::bit_cast<std::int8_t>(p[192+2*g]);
            const int s1=std::bit_cast<std::int8_t>(p[193+2*g]);
            dots.signed_group(k+g,w,d,s0,s1);
        };
        emit(4*h,a,_mm256_slli_epi16(high,4));
        emit(4*h+1,b,_mm256_slli_epi16(high,2));
        emit(4*h+2,_mm256_srli_epi16(a,4),high);
        emit(4*h+3,_mm256_srli_epi16(b,4),_mm256_srli_epi16(high,2));
    }
}

void iq2(const Byte* p,unsigned k,auto& dots) {
    const float d=half(p)*.125f;
    for (unsigned g=0;g<8;++g) {
        const unsigned high=p[66+g];
        auto code=[&](unsigned j) {
            return std::bit_cast<std::uint64_t>(grid::iq2s[p[2+4*g+j]+256*((high>>(2*j))&3)]);
        };
        const auto mag=_mm256_setr_epi64x(code(0),code(1),code(2),code(3));
        const auto* sb=p+34+4*g;
        const auto sign=_mm256_setr_epi64x(signs[sb[0]],signs[sb[1]],signs[sb[2]],signs[sb[3]]);
        const int gain=p[74+g];
        dots.add(k+g,mag,sign,d,1+2*(gain&15),1+2*(gain>>4));
    }
}
template<bool xxs>
void iq3(const Byte* p,unsigned k,auto& dots) {
    const float d=half(p)*(xxs?.25f:1.f);
    for (unsigned g=0;g<8;++g) {
        const auto* q=p+2+8*g;
        __m256i mag, sign;
        int gain;
        if constexpr (xxs) {
            const auto* sb=p+66+4*g;
            const unsigned bits=read16(sb)+(unsigned(read16(sb+2))<<16);
            mag=_mm256_setr_epi32(iq3xxs[q[0]],iq3xxs[q[1]],iq3xxs[q[2]],iq3xxs[q[3]],
                                  iq3xxs[q[4]],iq3xxs[q[5]],iq3xxs[q[6]],iq3xxs[q[7]]);
            sign=_mm256_setr_epi64x(parity[bits&127],parity[(bits>>7)&127],
                                    parity[(bits>>14)&127],parity[(bits>>21)&127]);
            gain=1+2*int(bits>>28);
        } else {
            const unsigned high=p[66+g];
            auto code=[&](unsigned j) { return iq3s[q[j]+256*((high>>j)&1)]; };
            mag=_mm256_setr_epi32(code(0),code(1),code(2),code(3),code(4),code(5),code(6),code(7));
            const auto* sb=p+74+4*g;
            sign=_mm256_setr_epi64x(signs[sb[0]],signs[sb[1]],signs[sb[2]],signs[sb[3]]);
            gain=1+2*nibble(p+106,g);
        }
        dots.add(k+g,mag,sign,d,gain,gain);
    }
}
void q2(const Byte* p,unsigned k,auto& dots) {
    for (unsigned h=0;h<2;++h,p+=18) {
        const float d=half(p);
        for (unsigned g=0;g<2;++g) {
            std::uint64_t packed;
            std::memcpy(&packed,p+2+8*g,sizeof(packed));
            const auto q=_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(packed));
            auto codes=_mm256_or_si256(q,_mm256_slli_epi32(q,6));
            codes=_mm256_or_si256(codes,_mm256_slli_epi32(q,12));
            codes=_mm256_or_si256(codes,_mm256_slli_epi32(q,18));
            const auto w=_mm256_sub_epi8(_mm256_and_si256(codes,_mm256_set1_epi32(0x03030303)),_mm256_set1_epi8(1));
            dots.signed_group(k+2*h+g,w,d);
        }
    }
}

template<unsigned Rows,bool Fused,class Decode>
void project_tile(const Projection& p,unsigned lo,unsigned hi,const Int8Block* a,float* y,Decode decode) {
    const unsigned groups=p.cols/32;
    const size_t stride=size_t(p.cols/p.code.width)*p.code.bytes;
    const auto* src=p.data+size_t(lo)*stride;
    for (unsigned j=lo;j<hi;++j) {
        Dots<Rows,Fused> dots{a,groups};
        for (unsigned k=0;k<groups;k+=p.code.width/32,src+=p.code.bytes) decode(src,k,dots);
        for (unsigned i=0;i<Rows;++i) y[size_t(i)*p.out+j]=finish(dots.sum[i]);
    }
}

template<bool Fused,class Decode>
void project(const Projection& p,unsigned lo,unsigned hi,const PackedInput& a,float* y,Decode decode) {
    // Four rows balance register pressure and shared block decoding.
    // Advance by exactly the active row count for the final tile.
    auto run=[&]<unsigned Rows>(unsigned first) {
        project_tile<Rows,Fused>(p,lo,hi,a.blocks.data()+size_t(first)*(a.cols/32),y+size_t(first)*p.out,decode);
    };
    unsigned i=0;
    for (;i+4<=a.rows;i+=4) run.template operator()<4>(i);
    switch (a.rows-i) {
        case 3: run.template operator()<3>(i); break;
        case 2: run.template operator()<2>(i); break;
        case 1: run.template operator()<1>(i); break;
    }
}
} // namespace

std::optional<PackedInput> pack_int8_avx2(const float* x,unsigned cols,unsigned rows) {
    // Magnitude division and signed division agree at quantization ties
    // under round-to-nearest. Respect an embedding caller's directed rounding
    // mode by using the existing FP32 fallback rather than changing MXCSR.
    if (_MM_GET_ROUNDING_MODE()!=_MM_ROUND_NEAREST) return std::nullopt;
    PackedInput result{cols,rows,std::vector<Int8Block>(size_t(cols/32)*rows)};
    for (auto& b:result.blocks) {
        const float m=peak32(x);
        // For finite half scales and at most 4*width weights, these bounds
        // keep nonzero gain products normal and absolute dot sums finite.
        // Use bits for the lower bound as DAZ could compare subnormals as zero.
        const auto bits=std::bit_cast<std::uint32_t>(m);
        if (bits) {
            if (bits<std::bit_cast<std::uint32_t>(0x1p-90f) ||
                bits>std::bit_cast<std::uint32_t>(0x1p80f)) return std::nullopt;
            b.scale=m/127;
            _mm256_store_si256(reinterpret_cast<__m256i*>(b.values.data()),quantize32(x,b.scale));
        }
        x+=32;
    }
    return result;
}

void rows_int8_avx2(const Projection& p,unsigned lo,unsigned hi,const PackedInput& a,float* y) {
    const auto d=p.code.decode;
    if (d==quant::iq4_nl) return project<false>(p,lo,hi,a,y,[](auto* q,unsigned k,auto& v){ iq4_nl(q,k,v); });
    if (d==quant::q8_0) return project<false>(p,lo,hi,a,y,[](auto* q,unsigned k,auto& v){ q8(q,k,v); });
    if (d==quant::q6_k) return project<true>(p,lo,hi,a,y,[](auto* q,unsigned k,auto& v){ q6(q,k,v); });
    if (d==quant::iq2_s) return project<true>(p,lo,hi,a,y,[](auto* q,unsigned k,auto& v){ iq2(q,k,v); });
    if (d==quant::iq3_s) return project<true>(p,lo,hi,a,y,[](auto* q,unsigned k,auto& v){ iq3<false>(q,k,v); });
    if (d==quant::iq3_xxs) return project<true>(p,lo,hi,a,y,[](auto* q,unsigned k,auto& v){ iq3<true>(q,k,v); });
    if (d==quant::iq4_xs) return project<true>(p,lo,hi,a,y,[](auto* q,unsigned k,auto& v){ iq4_xs(q,k,v); });
    if (d==quant::q2_0) return project<true>(p,lo,hi,a,y,[](auto* q,unsigned k,auto& v){ q2(q,k,v); });
    throw std::invalid_argument("unsupported INT8 codec");
}
}
#endif
