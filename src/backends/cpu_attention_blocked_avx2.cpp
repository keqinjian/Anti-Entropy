#include "backends/cpu_attention_blocked.hpp"
#include "backends/cpu_attention_host.detail.hpp"

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

namespace ae::cpu::detail {
namespace {
constexpr unsigned dim=256;

// A key channel is broadcast to both active query rows and all the heads
// in this tile. Each lane follows the original increasing channel FMA order.
template<unsigned G,unsigned N>
void score(const float* key,const float* const* pack,float* const* weights,
           __m256* peak8,__m128* peak4,float scale) {
    __m256 dot8[N];
    __m128 dot4[N];
    for (unsigned r=0;r<N;++r) {
        dot8[r]=_mm256_setzero_ps(); dot4[r]=_mm_setzero_ps();
    }
    static_assert(G==4 || G==8);
    for (unsigned d=0;d<dim;++d) {
        if constexpr (G==8) {
            const auto k=_mm256_set1_ps(key[d]);
            for (unsigned r=0;r<N;++r)
                dot8[r]=_mm256_fmadd_ps(_mm256_loadu_ps(pack[r]+d*G),k,dot8[r]);
        } else {
            const auto k=_mm_set1_ps(key[d]);
            for (unsigned r=0;r<N;++r)
                dot4[r]=_mm_fmadd_ps(_mm_loadu_ps(pack[r]+d*G),k,dot4[r]);
        }
    }
    for (unsigned r=0;r<N;++r) {
        if constexpr (G==8) {
            const auto s=_mm256_mul_ps(dot8[r],_mm256_set1_ps(scale));
            _mm256_storeu_ps(weights[r],s);
            peak8[r]=_mm256_max_ps(peak8[r],s);
        } else {
            const auto s=_mm_mul_ps(dot4[r],_mm_set1_ps(scale));
            _mm_storeu_ps(weights[r],s);
            peak4[r]=_mm_max_ps(peak4[r],s);
        }
    }
}

// A V vector is shared across rows/heads, without sharing any accumulation.
// Each destination sees only its own increasing logical token sequence.
template<unsigned G,unsigned N>
void accumulate(const float* value,const float* const* weights,float* const* dst) {
    __m256 w[N][G];
    for (unsigned r=0;r<N;++r) for (unsigned h=0;h<G;++h)
        w[r][h]=_mm256_set1_ps(weights[r][h]);
    for (unsigned d=0;d<dim;d+=8) {
        const auto v=_mm256_loadu_ps(value+d);
        for (unsigned r=0;r<N;++r) for (unsigned h=0;h<G;++h) {
            auto* y=dst[r]+h*dim+d;
            _mm256_storeu_ps(y,_mm256_fmadd_ps(w[r][h],v,_mm256_loadu_ps(y)));
        }
    }
}
template<unsigned G>
void tile(GqaShape shape,GqaKv kv,std::span<const GqaBlockRun> runs,std::size_t first,
          const float* const* q,float* const* dst,const std::size_t* lengths,
          std::span<float> scratch,float scale,const std::stop_token& stop) {
    const auto pitch=shape.kv_heads*dim,offset=first/(shape.query_heads/shape.kv_heads)*dim;
    const unsigned rows=lengths[1]?2:1;
    float* weights[]{scratch.data(),scratch.data()+(lengths[0]+dim)*G};
    float* pack[]{weights[0]+lengths[0]*G,weights[1]+lengths[1]*G};
    const float* packed[]{pack[0],pack[1]};
    __m256 peak8[2];
    __m128 peak4[2];
    for (unsigned r=0;r<rows;++r) {
        peak8[r]=_mm256_set1_ps(-std::numeric_limits<float>::infinity());
        peak4[r]=_mm_set1_ps(-std::numeric_limits<float>::infinity());
        for (unsigned d=0;d<dim;++d) for (unsigned h=0;h<G;++h)
            pack[r][d*G+h]=q[r][h*2*dim+d];
    }
    std::size_t pos[2]{},visited=0;
    for (auto run:runs) {
        const auto* key=kv.keys.data()+run.slot*pitch+offset;
        if (run.mask==3) {
            for (std::size_t t=0;t<run.count;++t) {
                gqa_cancel(stop,visited++);
                float* w[]{weights[0]+pos[0]++*G,weights[1]+pos[1]++*G};
                score<G,2>(key+t*pitch,packed,w,peak8,peak4,scale);
            }
        } else {
            const unsigned r=run.mask==1?0:1;
            for (std::size_t t=0;t<run.count;++t) {
                gqa_cancel(stop,visited++);
                float* w=weights[r]+pos[r]++*G;
                score<G,1>(key+t*pitch,packed+r,&w,peak8+r,peak4+r,scale);
            }
        }
    }
    float denom[2][G]{};
    for (unsigned r=0;r<rows;++r) {
        float peak[G];
        if constexpr (G==8) _mm256_storeu_ps(peak,peak8[r]);
        else _mm_storeu_ps(peak,peak4[r]);
        for (std::size_t t=0;t<lengths[r];++t) {
            gqa_cancel(stop,t);
            for (unsigned h=0;h<G;++h) {
                auto& w=weights[r][t*G+h];
                if (!std::isfinite(w)) throw std::runtime_error("nonfinite GQA score");
                w=std::exp(w-peak[h]);
                denom[r][h]+=w;
            }
        }
        std::fill_n(dst[r],G*dim,0.f);
    }
    pos[0]=pos[1]=visited=0;
    for (auto run:runs) {
        const auto* value=kv.values.data()+run.slot*pitch+offset;
        if (run.mask==3) {
            for (std::size_t t=0;t<run.count;++t) {
                gqa_cancel(stop,visited++);
                const float* w[]{weights[0]+pos[0]++*G,weights[1]+pos[1]++*G};
                accumulate<G,2>(value+t*pitch,w,dst);
            }
        } else {
            const unsigned r=run.mask==1?0:1;
            for (std::size_t t=0;t<run.count;++t) {
                gqa_cancel(stop,visited++);
                const float* w=weights[r]+pos[r]++*G;
                accumulate<G,1>(value+t*pitch,&w,dst+r);
            }
        }
    }
    for (unsigned r=0;r<rows;++r) for (unsigned h=0;h<G;++h) for (unsigned d=0;d<dim;++d) {
        auto& x=dst[r][h*dim+d];
        x=(x/denom[r][h])/(1.f+std::exp(-q[r][h*2*dim+dim+d]));
        if (!std::isfinite(x)) throw std::runtime_error("nonfinite GQA output");
    }
}
} // namespace

void gqa_blocked_avx2(GqaShape shape,GqaKv kv,std::span<const GqaBlockRun> runs,std::size_t first,
                      std::size_t heads,const float* const* q,float* const* out,
                      const std::size_t* lengths,std::span<float> scratch,
                      float scale,const std::stop_token& stop) {
    switch (heads) {
        case 4: return tile<4>(shape,kv,runs,first,q,out,lengths,scratch,scale,stop);
        case 8: return tile<8>(shape,kv,runs,first,q,out,lengths,scratch,scale,stop);
    }
    throw std::invalid_argument("unsupported blocked GQA head count");
}
} // namespace ae::cpu::detail
#else
namespace ae::cpu::detail {
void gqa_blocked_avx2(GqaShape,GqaKv,std::span<const GqaBlockRun>,std::size_t,std::size_t,
                      const float* const*,float* const*,const std::size_t*,std::span<float>,
                      float,const std::stop_token&) {
    throw std::invalid_argument("blocked GQA AVX2/FMA unavailable");
}
} // namespace ae::cpu::detail
#endif
