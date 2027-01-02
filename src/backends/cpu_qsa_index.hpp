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
#ifdef AE_QWEN_OBSERVE
struct QsaHostCutoff {
    QsaHostCandidate kept{0,-1},rejected{0,-1};
};
// Optional research-only storage for the actual scalar operands and score bank.
// The two writable spans must be mutually disjoint and disjoint from all
// selector input, output and scratch spans (unchecked caller precondition).
struct QsaHostReplay {
    std::span<float> query,scores;
};
#endif

// Explicit opt-in dot kernel. The query uses channel-major [128,4]
// layout; keys are 1..4 consecutive complete group rows, and dots writes
// exactly count*4 floats. Each YMM keeps two
// independent groups of four head dots, and two pairs may share the query
// load. Resolve once per caller, never dispatch unsupported ISA instructions.
inline constexpr std::size_t qsa_index_dot_groups=4;
inline constexpr std::size_t qsa_index_packed_floats=qsa_index_width*qsa_index_heads;
using QsaIndexBlockDot = void(*)(const float*,const float*,std::size_t,float*);
QsaIndexBlockDot qsa_index_block_dot(bool allow_simd=true);

struct QsaIndexAcceleration {
    // Null dot preserves the original scalar reference. The caller can
    // reserve exactly qsa_index_packed_floats floats only when opting in.
    QsaIndexBlockDot dot=nullptr;
    std::span<float> packed_query{};
};

namespace detail {
void qsa_index_block_avx2(const float*,const float*,std::size_t,float*);

inline float qsa_index_add_score(float score,float dot) {
    if (!std::isfinite(dot)) throw std::runtime_error("nonfinite host QSA index dot");
    return score+std::max(0.f,dot)*0.08838834764831844f;
}
inline float qsa_index_score(const float* dots) {
    float score=0;
    for (std::size_t h=0;h<qsa_index_heads;++h) score=qsa_index_add_score(score,dots[h]);
    return score;
}
inline bool qsa_index_better(QsaHostCandidate a,QsaHostCandidate b) {
    return a.score>b.score || (a.score==b.score && a.id<b.id);
}
// Seen is the local insertion ordinal (or keep once full), distinct from
// the candidate's logical ID. This also supports exact merging of heaps.
inline void qsa_index_heap_add(QsaHostCandidate* heap,std::size_t seen,QsaHostCandidate candidate) {
    constexpr auto keep=qsa_index_selected;
    if (!std::isfinite(candidate.score)) throw std::runtime_error("nonfinite host QSA index score");
    if (seen<keep) {
        heap[seen]=candidate;
        if (seen+1==keep) std::make_heap(heap,heap+keep,qsa_index_better);
    } else if (qsa_index_better(candidate,heap[0])) {
        std::pop_heap(heap,heap+keep,qsa_index_better);
        heap[keep-1]=candidate;
        std::push_heap(heap,heap+keep,qsa_index_better);
    }
}
inline void qsa_index_insert(QsaHostCandidate* heap,std::size_t id,float score) {
    qsa_index_heap_add(heap,id,{score,int(id)});
}

inline std::size_t qsa_index_visible_groups(std::span<const float> pools,std::size_t position,
                                            std::span<const float> raw_q,std::span<const float> qnorm) {
    constexpr auto width=qsa_index_width,heads=qsa_index_heads;
    if (position==std::numeric_limits<std::size_t>::max() || pools.size()%width ||
        raw_q.size()!=heads*width || qnorm.size()!=width)
        throw std::invalid_argument("inconsistent host QSA select spans or position");
    const auto groups=(position+1)/qsa_index_group;
    if (groups>pools.size()/width || groups>std::size_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("host QSA select needs materialized groups");
    return groups;
}
inline void qsa_index_require_scratch(std::span<int> selected,std::span<QsaHostCandidate> scratch) {
    if (selected.size()<qsa_index_selected || scratch.size()<qsa_index_selected)
        throw std::invalid_argument("host QSA sparse selection scratch too small");
}
inline std::span<const int> qsa_index_selected_ids(std::span<int> selected,const QsaHostCandidate* heap) {
    constexpr auto keep=qsa_index_selected;
    for (std::size_t i=0;i<keep;++i) selected[i]=heap[i].id;
    std::sort(selected.begin(),selected.begin()+keep);
    return selected.first(keep);
}

// Consume a contiguous logical range, outputting each score in order. The
// last block can be short; the kernel reads only keys in this range.
template<class Emit>
void qsa_index_scan(std::span<const float> pools,std::size_t begin,std::size_t end,
                    const float* packed,QsaIndexBlockDot dot,Emit&& emit) {
    constexpr auto width=qsa_index_width,heads=qsa_index_heads;
    for (std::size_t g=begin;g<end;g+=qsa_index_dot_groups) {
        const auto count=std::min(end-g,qsa_index_dot_groups);
        std::array<float,qsa_index_dot_groups*heads> dots;
        dot(packed,pools.data()+g*width,count,dots.data());
        for (std::size_t i=0;i<count;++i)
            emit(g+i,qsa_index_score(dots.data()+i*heads));
    }
}

inline float qsa_index_inv_rms(const float* row) {
    float sum=0;
    for (std::size_t d=0;d<qsa_index_width;++d) sum=std::fma(row[d],row[d],sum);
    if (!std::isfinite(sum)) throw std::runtime_error("nonfinite host QSA index RMS");
    return 1.f/std::sqrt(sum/qsa_index_width+1e-6f);
}
inline void qsa_index_normalize(float* row,std::span<const float> gamma,std::size_t position) {
    const float inv=qsa_index_inv_rms(row);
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
// Pack normalized head queries directly into the caller's 2 KiB panel.
// No second normalized copy or duplicated pair query is needed. All four
// heads have the same text position, so reuse the same FP32 sine/cosine.
inline void qsa_index_pack_query(std::span<const float> raw_q,std::span<const float> gamma,
                                 std::size_t position,float* packed) {
    constexpr auto width=qsa_index_width,heads=qsa_index_heads;
    for (std::size_t h=0;h<heads;++h) {
        const auto* row=raw_q.data()+h*width;
        const float inv=qsa_index_inv_rms(row);
        for (std::size_t d=0;d<width;++d) packed[d*heads+h]=row[d]*inv*gamma[d];
    }
    for (unsigned d=0;d<32;++d) {
        const float theta=float(position)*std::pow(1e7f,-float(d)/32.f);
        const float c=std::cos(theta),s=std::sin(theta);
        for (std::size_t h=0;h<heads;++h) {
            auto& a=packed[d*heads+h];
            auto& b=packed[(d+32)*heads+h];
            const float x=a,y=b;
            a=x*c-y*s;
            b=x*s+y*c;
        }
    }
    for (std::size_t i=0;i<qsa_index_packed_floats;++i)
        if (!std::isfinite(packed[i])) throw std::runtime_error("nonfinite host QSA index transform");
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
// The caller owns output and all acceleration scratch. The spans must be disjoint from
// each other and every input (unchecked precondition). Numeric inputs must
// be finite; a nonfinite sparse score is an error, not a sortable candidate.
// On failure scratch may change, but no selected IDs are written.
inline std::span<const int> qsa_index_select(std::span<const float> pools,
    std::size_t position,std::span<const float> raw_q,std::span<const float> qnorm,
    std::span<int> selected,std::span<QsaHostCandidate> scratch,
    QsaIndexAcceleration accel={}
#ifdef AE_QWEN_OBSERVE
    ,QsaHostCutoff* cutoff=nullptr,QsaHostReplay* replay=nullptr
#endif
    ) {
    constexpr auto width=qsa_index_width,heads=qsa_index_heads,keep=qsa_index_selected;
    const auto groups=detail::qsa_index_visible_groups(pools,position,raw_q,qnorm);
#ifdef AE_QWEN_OBSERVE
    if (cutoff) *cutoff={};
    if (replay && (groups<=keep || accel.dot || replay->query.size()!=heads*width ||
                   replay->scores.size()!=groups))
        throw std::invalid_argument("invalid QSA scalar replay capture");
#endif
    if (groups<=keep) return {};
    detail::qsa_index_require_scratch(selected,scratch);

    auto* heap=scratch.data();
    auto insert=[&](std::size_t id,float score) {
#ifdef AE_QWEN_OBSERVE
        if (replay) replay->scores[id]=score;
        if (cutoff && id>=keep) {
            const QsaHostCandidate candidate{score,int(id)};
            const auto excluded=detail::qsa_index_better(candidate,heap[0])?heap[0]:candidate;
            if (cutoff->rejected.id<0 || detail::qsa_index_better(excluded,cutoff->rejected))
                cutoff->rejected=excluded;
        }
#endif
        detail::qsa_index_insert(heap,id,score);
    };
    if (!accel.dot) {
        std::array<float,heads*width> q;
        std::copy(raw_q.begin(),raw_q.end(),q.begin());
        for (std::size_t h=0;h<heads;++h)
            detail::qsa_index_normalize(q.data()+h*width,qnorm,position);
#ifdef AE_QWEN_OBSERVE
        if (replay) std::copy(q.begin(),q.end(),replay->query.begin());
#endif
        for (std::size_t g=0;g<groups;++g) {
            const auto* key=pools.data()+g*width;
            float score=0;
            for (std::size_t h=0;h<heads;++h) {
                float dot=0;
                for (std::size_t d=0;d<width;++d)
                    dot=std::fma(q[h*width+d],key[d],dot);
                score=detail::qsa_index_add_score(score,dot);
            }
            insert(g,score);
        }
    } else {
        if (accel.packed_query.size()<qsa_index_packed_floats)
            throw std::invalid_argument("host QSA packed query scratch too small");
        auto* q=accel.packed_query.data();
        detail::qsa_index_pack_query(raw_q,qnorm,position,q);
        // No score bank: score a small block, then insert in exactly the
        // same logical group order as the scalar path. The last block may
        // have 1..3 groups and cannot read a future row.
        detail::qsa_index_scan(pools,0,groups,q,accel.dot,[&](std::size_t id,float score) {
            insert(id,score);
        });
    }
#ifdef AE_QWEN_OBSERVE
    if (cutoff) cutoff->kept=heap[0];
#endif
    return detail::qsa_index_selected_ids(selected,heap);
}

} // namespace ae::cpu
