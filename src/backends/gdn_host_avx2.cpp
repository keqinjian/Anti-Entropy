#include "gdn_host.hpp"

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

namespace ae::cpu::detail {
namespace {
constexpr unsigned width=GdnShape<32>::width, tile=8;
static_assert(width%tile==0);

// Transpose an 8x8 tile. Each SIMD lane then owns one value channel;
// a time step's two dot products keep the scalar key-channel FMA order.
void transpose(__m256* r) {
    const auto a0=_mm256_unpacklo_ps(r[0],r[1]), a1=_mm256_unpackhi_ps(r[0],r[1]);
    const auto a2=_mm256_unpacklo_ps(r[2],r[3]), a3=_mm256_unpackhi_ps(r[2],r[3]);
    const auto a4=_mm256_unpacklo_ps(r[4],r[5]), a5=_mm256_unpackhi_ps(r[4],r[5]);
    const auto a6=_mm256_unpacklo_ps(r[6],r[7]), a7=_mm256_unpackhi_ps(r[6],r[7]);
    const auto b0=_mm256_shuffle_ps(a0,a2,0x44), b1=_mm256_shuffle_ps(a0,a2,0xee);
    const auto b2=_mm256_shuffle_ps(a1,a3,0x44), b3=_mm256_shuffle_ps(a1,a3,0xee);
    const auto b4=_mm256_shuffle_ps(a4,a6,0x44), b5=_mm256_shuffle_ps(a4,a6,0xee);
    const auto b6=_mm256_shuffle_ps(a5,a7,0x44), b7=_mm256_shuffle_ps(a5,a7,0xee);
    r[0]=_mm256_permute2f128_ps(b0,b4,0x20); r[4]=_mm256_permute2f128_ps(b0,b4,0x31);
    r[1]=_mm256_permute2f128_ps(b1,b5,0x20); r[5]=_mm256_permute2f128_ps(b1,b5,0x31);
    r[2]=_mm256_permute2f128_ps(b2,b6,0x20); r[6]=_mm256_permute2f128_ps(b2,b6,0x31);
    r[3]=_mm256_permute2f128_ps(b3,b7,0x20); r[7]=_mm256_permute2f128_ps(b3,b7,0x31);
}
} // namespace

void gdn_step_avx2(float* matrix, const float* q, const float* k, const float* v,
                   float decay, float beta, float* y) {
    const auto d=_mm256_set1_ps(decay), b=_mm256_set1_ps(beta);
    for (unsigned base=0; base<width; base+=tile) {
        __m256 columns[width];
        auto* state=matrix+base*width;
        for (unsigned c=0; c<width; c+=tile) {
            __m256 rows[tile];
            for (unsigned j=0; j<tile; ++j) rows[j]=_mm256_loadu_ps(state+j*width+c);
            transpose(rows);
            for (unsigned j=0; j<tile; ++j) columns[c+j]=rows[j];
        }
        auto p=_mm256_setzero_ps(), output=p;
        for (unsigned c=0; c<width; ++c)
            p=_mm256_fmadd_ps(_mm256_set1_ps(k[c]),columns[c],p);
        // Keep this multiply/subtract separate, as in the scalar contract.
        const auto delta=_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v+base),_mm256_mul_ps(d,p)),b);
        for (unsigned c=0; c<width; ++c) {
            columns[c]=_mm256_fmadd_ps(_mm256_set1_ps(k[c]),delta,_mm256_mul_ps(d,columns[c]));
            output=_mm256_fmadd_ps(columns[c],_mm256_set1_ps(q[c]),output);
        }
        for (unsigned c=0; c<width; c+=tile) {
            __m256 rows[tile];
            for (unsigned j=0; j<tile; ++j) rows[j]=columns[c+j];
            transpose(rows);
            for (unsigned j=0; j<tile; ++j) _mm256_storeu_ps(state+j*width+c,rows[j]);
        }
        _mm256_storeu_ps(y+base,output);
    }
}

} // namespace ae::cpu::detail
#else
namespace ae::cpu::detail {
void gdn_step_avx2(float* matrix, const float* q, const float* k, const float* v,
                   float decay, float beta, float* y) {
    gdn_step_reference(matrix,q,k,v,decay,beta,y);
}
}
#endif
