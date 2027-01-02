#include "backends/cpu_attention_host.detail.hpp"

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#include <array>

namespace ae::cpu::detail {
namespace {

template<unsigned G>
void shared_heads(GqaShape shape,GqaKv kv,std::span<const std::size_t> slots,
                  std::size_t first,const float* q,float* dst,std::span<float> scratch,
                  float scale,const std::stop_token& stop) {
    static_assert(G==4 || G==8 || G==12);
    constexpr std::size_t dim=256;
    constexpr unsigned wide=G>=8?8:0,tail=G-wide;
    const auto pitch=shape.kv_heads*dim;
    const auto kv_offset=first/(shape.query_heads/shape.kv_heads)*dim;
    auto* weights=scratch.data();
    auto* pack=weights+slots.size()*G;
    for (std::size_t d=0;d<dim;++d)
        for (unsigned h=0;h<G;++h) pack[d*G+h]=q[h*2*dim+d];

    // Lanes are distinct query heads, never terms of the same dot product.
    // Broadcast one K channel and accumulate in increasing channel order.
    auto peak8=_mm256_set1_ps(-std::numeric_limits<float>::infinity());
    auto peak4=_mm_set1_ps(-std::numeric_limits<float>::infinity());
    const auto scale8=_mm256_set1_ps(scale);
    const auto scale4=_mm_set1_ps(scale);
    for (std::size_t t=0;t<slots.size();++t) {
        gqa_cancel(stop,t);
        const auto* k=kv.keys.data()+slots[t]*pitch+kv_offset;
        auto dot8=_mm256_setzero_ps();
        auto dot4=_mm_setzero_ps();
        for (std::size_t d=0;d<dim;++d) {
            if constexpr (wide)
                dot8=_mm256_fmadd_ps(_mm256_loadu_ps(pack+d*G),_mm256_set1_ps(k[d]),dot8);
            if constexpr (tail)
                dot4=_mm_fmadd_ps(_mm_loadu_ps(pack+d*G+wide),_mm_set1_ps(k[d]),dot4);
        }
        if constexpr (wide) {
            const auto score=_mm256_mul_ps(dot8,scale8);
            _mm256_storeu_ps(weights+t*G,score);
            peak8=_mm256_max_ps(peak8,score);
        }
        if constexpr (tail) {
            const auto score=_mm_mul_ps(dot4,scale4);
            _mm_storeu_ps(weights+t*G+wide,score);
            peak4=_mm_max_ps(peak4,score);
        }
    }
    std::array<float,G> peak{},denom{};
    if constexpr (wide) _mm256_storeu_ps(peak.data(),peak8);
    if constexpr (tail) _mm_storeu_ps(peak.data()+wide,peak4);
    for (std::size_t t=0;t<slots.size();++t) {
        gqa_cancel(stop,t);
        for (unsigned h=0;h<G;++h) {
            auto& w=weights[t*G+h];
            if (!std::isfinite(w)) throw std::runtime_error("nonfinite GQA score");
            w=std::exp(w-peak[h]);
            denom[h]+=w;
        }
    }
    std::fill_n(dst,G*dim,0.f);
    // Each V vector is shared by all heads in this tile. SIMD lanes now
    // represent independent output channels; token FMA order stays fixed.
    for (std::size_t t=0;t<slots.size();++t) {
        gqa_cancel(stop,t);
        const auto* v=kv.values.data()+slots[t]*pitch+kv_offset;
        __m256 w[G];
        for (unsigned h=0;h<G;++h) w[h]=_mm256_set1_ps(weights[t*G+h]);
        for (std::size_t d=0;d<dim;d+=8) {
            const auto val=_mm256_loadu_ps(v+d);
            for (unsigned h=0;h<G;++h) {
                auto* output=dst+h*dim+d;
                _mm256_storeu_ps(output,_mm256_fmadd_ps(w[h],val,_mm256_loadu_ps(output)));
            }
        }
    }
    for (unsigned h=0;h<G;++h) for (std::size_t d=0;d<dim;++d) {
        auto& x=dst[h*dim+d];
        x=(x/denom[h])/(1.f+std::exp(-q[h*2*dim+dim+d]));
        if (!std::isfinite(x)) throw std::runtime_error("nonfinite GQA output");
    }
}
}

void gqa_shared_avx2(GqaShape shape,GqaKv kv,std::span<const std::size_t> slots,
                     std::size_t first,std::size_t heads,const float* q,float* dst,
                     std::span<float> scratch,float scale,const std::stop_token& stop) {
    switch (heads) {
        case 4: return shared_heads<4>(shape,kv,slots,first,q,dst,scratch,scale,stop);
        case 8: return shared_heads<8>(shape,kv,slots,first,q,dst,scratch,scale,stop);
        case 12: return shared_heads<12>(shape,kv,slots,first,q,dst,scratch,scale,stop);
    }
    throw std::invalid_argument("unsupported shared GQA head count");
}
}
#else
namespace ae::cpu::detail {
void gqa_shared_avx2(GqaShape,GqaKv,std::span<const std::size_t>,std::size_t,std::size_t,
                     const float*,float*,std::span<float>,float,const std::stop_token&) {
    throw std::invalid_argument("GQA AVX2/FMA unavailable");
}
}
#endif
