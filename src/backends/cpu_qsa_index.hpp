#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

namespace ae::cpu {

// Qwen4's four-head sparse index, for plain text and contiguous logical
// history. No IMRoPE/vision grid support. Shared index geometry can also
// serve Flash's attention consumer,
// but this serial FP32 reference does not replace either existing reduction.
inline constexpr std::size_t qsa_index_width=128,qsa_index_heads=4;
inline constexpr std::size_t qsa_index_group=4,qsa_index_selected=512;

struct QsaHostIndex {
    // Completed groups in logical order; the caller supplies the current
    // materialized cursor. Only start%4 rows of tail are live at append.
    std::span<float> pools,tail;
};
struct QsaHostCandidate {
    float score;
    int id;
};

namespace detail {
inline void qsa_index_normalize(float* row,std::span<const float> gamma,std::size_t position) {
    float sum=0;
    for (std::size_t d=0;d<qsa_index_width;++d) sum=std::fma(row[d],row[d],sum);
    if (!std::isfinite(sum)) throw std::runtime_error("nonfinite host QSA index RMS");
    const float inv=1.f/std::sqrt(sum/qsa_index_width+1e-6f);
    for (std::size_t d=0;d<qsa_index_width;++d) row[d]=row[d]*inv*gamma[d];
    for (unsigned d=0;d<32;++d) {
        const float theta=float(position)*std::pow(1e7f,-float(d)/32.f);
        const float a=row[d],b=row[d+32],c=std::cos(theta),s=std::sin(theta);
        row[d]=a*c-b*s;
        row[d+32]=a*s+b*c;
    }
    for (std::size_t d=0;d<qsa_index_width;++d)
        if (!std::isfinite(row[d])) throw std::runtime_error("nonfinite host QSA index transform");
}
} // namespace detail

// Append raw projected keys [n,128], pooling each complete group in FP32
// before RMS + RoPE at its first position. No query work, no allocations.
// Prefix/tail ownership and cursor publication belong to the caller. A
// speculative append must use private state or restore the live tail and
// cursor before replay; completed prefix pools are never overwritten.
// Spans must be disjoint (unchecked precondition); numeric input and
// intermediates must be finite.
inline void qsa_index_append(QsaHostIndex state,std::size_t start,
                             std::span<const float> raw,std::span<const float> knorm) {
    constexpr auto width=qsa_index_width,group=qsa_index_group;
    const auto n=raw.size()/width;
    if (raw.size()%width || knorm.size()!=width || state.pools.size()%width ||
        state.tail.size()!=(group-1)*width ||
        start>std::numeric_limits<std::size_t>::max()-n ||
        (start+n)/group>state.pools.size()/width)
        throw std::invalid_argument("inconsistent host QSA append spans or position");
    for (std::size_t r=0;r<n;++r) {
        const auto pos=start+r,offset=pos%group;
        const auto* key=raw.data()+r*width;
        if (offset!=group-1) {
            std::copy_n(key,width,state.tail.data()+offset*width);
            continue;
        }
        auto* pool=state.pools.data()+(pos/group)*width;
        for (std::size_t d=0;d<width;++d) {
            float acc=0;
            for (std::size_t t=0;t<group-1;++t) acc+=state.tail[t*width+d];
            pool[d]=(acc+key[d])*.25f;
        }
        detail::qsa_index_normalize(pool,knorm,pos-offset);
    }
}

// Select at a zero-based query position, after the caller materialized at
// least that prefix. Future pools may exist but are never read. Dense rows
// return an empty span (full causal prefix); sparse rows return exactly 512
// strictly ascending complete-group IDs for GqaRow. The GQA consumer includes
// the 0..3 live tail tokens, irrespective of group scores.
// Uses a bounded heap: O(groups*heads*width + groups*log(512)), no full sort
// or score bank, and never normalizes/scores queries for a dense row.
// The caller owns output and scratch. Their spans must be disjoint from
// each other and every input (unchecked precondition). Numeric inputs must
// be finite; a nonfinite sparse score is an error, not a sortable candidate.
// On failure scratch may change, but no selected IDs are written.
inline std::span<const int> qsa_index_select(std::span<const float> pools,
    std::size_t position,std::span<const float> raw_q,std::span<const float> qnorm,
    std::span<int> selected,std::span<QsaHostCandidate> scratch) {
    constexpr auto width=qsa_index_width,heads=qsa_index_heads,keep=qsa_index_selected;
    if (position==std::numeric_limits<std::size_t>::max() || pools.size()%width ||
        raw_q.size()!=heads*width || qnorm.size()!=width)
        throw std::invalid_argument("inconsistent host QSA select spans or position");
    const auto groups=(position+1)/qsa_index_group;
    if (groups>pools.size()/width || groups>std::size_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("host QSA select needs materialized groups");
    if (groups<=keep) return {};
    if (selected.size()<keep || scratch.size()<keep)
        throw std::invalid_argument("host QSA sparse selection scratch too small");

    std::array<float,heads*width> q;
    std::copy(raw_q.begin(),raw_q.end(),q.begin());
    for (std::size_t h=0;h<heads;++h)
        detail::qsa_index_normalize(q.data()+h*width,qnorm,position);
    const auto better=[](QsaHostCandidate a,QsaHostCandidate b) {
        return a.score>b.score || (a.score==b.score && a.id<b.id);
    };
    auto* heap=scratch.data();
    for (std::size_t g=0;g<groups;++g) {
        const auto* key=pools.data()+g*width;
        float score=0;
        for (std::size_t h=0;h<heads;++h) {
            float dot=0;
            for (std::size_t d=0;d<width;++d) dot=std::fma(q[h*width+d],key[d],dot);
            if (!std::isfinite(dot)) throw std::runtime_error("nonfinite host QSA index dot");
            score+=std::max(0.f,dot)*0.08838834764831844f;
        }
        if (!std::isfinite(score)) throw std::runtime_error("nonfinite host QSA index score");
        const QsaHostCandidate candidate{score,int(g)};
        if (g<keep) {
            heap[g]=candidate;
            if (g+1==keep) std::make_heap(heap,heap+keep,better);
        } else if (better(candidate,heap[0])) {
            std::pop_heap(heap,heap+keep,better);
            heap[keep-1]=candidate;
            std::push_heap(heap,heap+keep,better);
        }
    }
    for (std::size_t i=0;i<keep;++i) selected[i]=heap[i].id;
    std::sort(selected.begin(),selected.begin()+keep);
    return selected.first(keep);
}

} // namespace ae::cpu
