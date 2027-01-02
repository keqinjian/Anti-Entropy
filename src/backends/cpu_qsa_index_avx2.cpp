#include "cpu_qsa_index.hpp"

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

namespace ae::cpu::detail {
namespace {
constexpr auto width=qsa_index_width,heads=qsa_index_heads;
static_assert(width%4==0 && heads==4);

template<unsigned Channel,unsigned Pairs>
void accumulate(const float* q,const __m256 (&key)[Pairs],__m256 (&sum)[Pairs]) {
    const auto q4=_mm_loadu_ps(q+heads*Channel);
    const auto q8=_mm256_insertf128_ps(_mm256_castps128_ps256(q4),q4,1);
    for (unsigned i=0;i<Pairs;++i) {
        const auto k=_mm256_permute_ps(key[i],_MM_SHUFFLE(Channel,Channel,Channel,Channel));
        sum[i]=_mm256_fmadd_ps(q8,k,sum[i]);
    }
}

template<unsigned Pairs>
void block(const float* q,const float* keys,std::size_t count,float* dots) {
    // Duplicate the last real key for an odd count. Its unused dot lanes
    // are never ranked; this never touches an unmaterialized pool.
    std::array<const float*,2*Pairs> k{};
    for (unsigned i=0;i<2*Pairs;++i)
        k[i]=keys+std::min<std::size_t>(i,count-1)*width;
    __m256 sum[Pairs];
    for (auto& s:sum) s=_mm256_setzero_ps();
    // Four consecutive key channels per load. Each independent lane uses
    // the same increasing channel FMA order as the scalar reference.
    // Interleave two pairs to hide the dependency latency when possible.
    for (std::size_t d=0;d<width;d+=4) {
        __m256 key[Pairs];
        for (unsigned i=0;i<Pairs;++i)
            key[i]=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(k[2*i]+d)),
                                        _mm_loadu_ps(k[2*i+1]+d),1);
        accumulate<0>(q+d*heads,key,sum);
        accumulate<1>(q+d*heads,key,sum);
        accumulate<2>(q+d*heads,key,sum);
        accumulate<3>(q+d*heads,key,sum);
    }
    for (unsigned i=0;i+1<Pairs;++i) _mm256_storeu_ps(dots+2*heads*i,sum[i]);
    auto* last=dots+2*heads*(Pairs-1);
    if (count%2) _mm_storeu_ps(last,_mm256_castps256_ps128(sum[Pairs-1]));
    else _mm256_storeu_ps(last,sum[Pairs-1]);
}
} // namespace

void qsa_index_block_avx2(const float* q,const float* keys,std::size_t count,float* dots) {
    if (count>2) block<2>(q,keys,count,dots);
    else block<1>(q,keys,count,dots);
}

} // namespace ae::cpu::detail
#else
namespace ae::cpu::detail {

// The resolver never selects this on a non-x86 host, but the same sources
// link on every supported architecture without including x86 intrinsics.
void qsa_index_block_avx2(const float* q,const float* keys,std::size_t count,float* dots) {
    for (std::size_t g=0;g<count;++g)
        for (std::size_t h=0;h<qsa_index_heads;++h) {
            float dot=0;
            for (std::size_t d=0;d<qsa_index_width;++d)
                dot=std::fma(q[d*qsa_index_heads+h],keys[g*qsa_index_width+d],dot);
            dots[g*qsa_index_heads+h]=dot;
        }
}

} // namespace ae::cpu::detail
#endif
