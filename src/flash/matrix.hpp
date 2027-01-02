#pragma once

#include "quant.hpp"
#include "backends/cpu_features.hpp"
#include "experts.hpp"
#include "core/workers.hpp"
#include "model/container.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ae::flash::detail {
using quant::Byte;
using quant::Codec;
using Floats=std::vector<float>;

inline constexpr Codec bf16{"BF16",32,64,[](const Byte* p,float* w){
    for (int k=0; k<32; ++k)
        w[k]=std::bit_cast<float>(std::uint32_t(quant::read16(p+2*k))<<16);
}};

inline const Codec& codec(const Tensor& t) {
    if (t.type=="BF16") return bf16;
    for (const auto& c:quant::codecs) if (t.type==c.name) return c;
    throw std::invalid_argument(t.name+": unsupported Flash encoding "+t.type);
}

inline void expand(const Codec& c, const Byte* p, unsigned cols, float* out) {
    for (unsigned i=0; i<cols; i+=c.width,p+=c.bytes) c.decode(p,out+i);
}

inline float dot(const float* x, const float* w, unsigned cols) {
    // Every Flash projection width is a multiple of 16.
    float a[16]{};
    for (unsigned k=0; k<cols; k+=16)
        for (int j=0; j<16; ++j) a[j]+=x[k+j]*w[k+j];
    for (int step=8; step; step/=2)
        for (int j=0; j<step; ++j) a[j]+=a[j+step];
    return a[0];
}

// Flash's sparse index shares one pooled key across four query heads.
inline constexpr unsigned index_heads=4, index_dim=128;
struct IndexCandidate { float score; unsigned group; };
void index_scores_avx2(const float* query,const float* keys,unsigned groups,IndexCandidate* out);

inline void index_scores_scalar(const float* query,const float* keys,unsigned groups,IndexCandidate* out) {
    for (unsigned g=0;g<groups;++g) {
        float score=0;
        for (unsigned h=0;h<index_heads;++h)
            score+=std::max(0.f,dot(query+h*index_dim,keys+std::size_t(g)*index_dim,index_dim))/std::sqrt(float(index_dim));
        out[g]={score,g};
    }
}

inline void index_scores(const float* query,const float* keys,unsigned groups,IndexCandidate* out) {
// Eight live accumulators plus shared key loads require the x64 register file.
#if defined(_M_X64) || defined(__x86_64__)
    static const bool simd=cpu::supports_avx2();
    if (simd) return index_scores_avx2(query,keys,groups,out);
#endif
    index_scores_scalar(query,keys,groups,out);
}

struct Projection;
void rows_avx2(const Projection&,unsigned lo,unsigned hi,unsigned n,const float*,float*);
void rank_experts_avx2(float* logits,float total,Pick* picks);

// Assign independent output channels, never split the reduction. Start
// with the groups admitted last (more visits) to bound the CPU tail.
template<unsigned channels>
void project_groups(Workers& workers,Crew crew,unsigned groups,auto&& apply) {
    constexpr unsigned tiles=8;
    static_assert(channels%(16*tiles)==0);
    workers.jobs(groups*tiles,[&](unsigned,unsigned job) {
        const unsigned start=job%tiles*(channels/tiles);
        apply(groups-1-job/tiles,start,start+channels/tiles);
    },crew);
}

// Row-major. Expand at most one weight row for all input tokens together.
struct Projection {
    const Codec& code;
    unsigned cols, out;
    const Byte* data;

    void rows(unsigned lo, unsigned hi, unsigned n, const float* x, float* y) const {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
        static const bool simd=cpu::supports_avx2();
        if (simd) return rows_avx2(*this,lo,hi,n,x,y);
#endif
        alignas(64) float w[4*width];
        const auto stride=cols/code.width*code.bytes;
        for (unsigned j=lo; j<hi; ++j) {
            expand(code,data+j*stride,cols,w);
            for (unsigned i=0; i<n; ++i) y[i*out+j]=dot(x+i*cols,w,cols);
        }
    }
};

inline float sigmoid(float x) { return 1.f/(1.f+std::exp(-x)); }
inline float ple_gain(float score,float eps) {
    return score==0 ? .5f : sigmoid(std::copysign(std::sqrt(std::max(std::abs(score),eps)),score));
}
void ple_gate_avx2(float* key,float* dst,const float* value,const float* kn,const float* qn,
                   const float* cn,float eps);
void ple_filter_avx2(float* residual,const float* key,const float* history,const float* kernel,
                     unsigned begin,unsigned lo,unsigned hi);

class ExpertGroup {
    struct Lane;
    const Container& part_;
    Workers& workers_;
    const bool cpu_int8_;
    std::vector<std::unique_ptr<Lane>> lanes_;
public:
    ExpertGroup(const Model&, Workers&, bool cpu_int8=false);
    ~ExpertGroup();
    Result run(unsigned layer, std::span<const float> input);
};
} // namespace ae::flash::detail
