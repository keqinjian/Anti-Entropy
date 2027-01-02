#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

namespace ae::cpu {
// Decoder attention over already normalized/rotated queries and committed
// FP32 K/V. No projection, RoPE, append, index ranking, or ownership of KV.
struct GqaShape {
    std::size_t query_heads,kv_heads,dim;
};
struct GqaKv {
    // Both banks are [physical token,kv head,channel], with the same extent.
    std::span<const float> keys,values;
    // Optional QSA mapping: logical -> physical 64-token pages.
    // Unreferenced pages need not be allocated. An empty table is contiguous.
    // The caller owns page identity/commit rules. If logical pages alias
    // physical data, attend to each logical token separately.
    std::span<const int> pages{};
};
struct GqaRow {
    std::size_t position; // zero based; can see tokens [0,position]
    // Empty: full causal prefix. Otherwise strictly increasing, unique
    // complete four-token logical group IDs. Include the incomplete tail
    // automatically. The caller chooses the groups (e.g. QSA's top 512).
    std::span<const int> groups{};
};
struct GqaScratch {
    // At least max(gqa_visible_tokens(row)) entries in each span, reused
    // across all rows and heads. No allocation or persistent state is owned.
    std::span<std::size_t> slots;
    std::span<float> scores;
};

inline constexpr std::size_t gqa_group_tokens=4,gqa_page_tokens=64;

inline std::size_t gqa_visible_tokens(GqaRow row) {
    if (row.position==std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("GQA position overflow");
    const auto context=row.position+1;
    if (row.groups.empty()) return context;
    const auto complete=context/gqa_group_tokens;
    int previous=-1;
    for (int id:row.groups) {
        if (id<=previous || std::size_t(id)>=complete)
            throw std::invalid_argument("GQA groups must be unique, ordered and causal");
        previous=id;
    }
    // The ordered group check implies groups.size() <= complete.
    return row.groups.size()*gqa_group_tokens+context%gqa_group_tokens;
}

namespace detail {
inline std::size_t gqa_product(std::size_t a,std::size_t b) {
    if (b && a>std::numeric_limits<std::size_t>::max()/b)
        throw std::invalid_argument("GQA extent overflow");
    return a*b;
}

inline std::size_t gqa_slot(std::size_t logical,std::span<const int> pages,std::size_t capacity) {
    if (pages.empty()) {
        if (logical<capacity) return logical;
    } else {
        const auto page=logical/gqa_page_tokens,offset=logical%gqa_page_tokens;
        if (page<pages.size() && pages[page]>=0 && capacity &&
            std::size_t(pages[page])<=(capacity-1)/gqa_page_tokens) {
            const auto base=std::size_t(pages[page])*gqa_page_tokens;
            if (offset<capacity-base) return base+offset;
        }
    }
    throw std::invalid_argument("GQA missing or out-of-range KV token");
}

template<class F>
void gqa_tokens(GqaRow row,F&& visit) {
    const auto context=row.position+1;
    if (row.groups.empty()) {
        for (std::size_t t=0;t<context;++t) visit(t);
        return;
    }
    for (int group:row.groups)
        for (std::size_t j=0;j<gqa_group_tokens;++j)
            visit(std::size_t(group)*gqa_group_tokens+j);
    for (auto t=context-context%gqa_group_tokens;t<context;++t) visit(t);
}
struct GqaGeometry {
    std::size_t pitch,head_row,capacity,visible;
};
template<class CancelPoint>
inline GqaGeometry gqa_validate(GqaShape shape,GqaKv kv,std::span<const GqaRow> rows,
                                std::span<const float> q_gate,std::span<float> out,
                                std::size_t visible_limit,CancelPoint&& cancel) {
    const auto [qh,kh,dim]=shape;
    if (!qh || !kh || !dim || qh%kh)
        throw std::invalid_argument("invalid GQA geometry");
    const auto pitch=gqa_product(kh,dim),head_row=gqa_product(qh,dim);
    const auto output_size=gqa_product(rows.size(),head_row);
    if (kv.keys.size()!=kv.values.size() || kv.keys.size()%pitch ||
        out.size()!=output_size || q_gate.size()!=gqa_product(output_size,2))
        throw std::invalid_argument("invalid GQA bank or query extent");
    const auto capacity=kv.keys.size()/pitch;
    std::size_t visible=0;
    for (const auto& row:rows) {
        visible=std::max(visible,gqa_visible_tokens(row));
        if (visible>visible_limit) throw std::invalid_argument("GQA scratch is too small");
        std::size_t checked=0;
        gqa_tokens(row,[&](std::size_t t) {
            cancel(checked++);
            (void)gqa_slot(t,kv.pages,capacity);
        });
    }
    return {pitch,head_row,capacity,visible};
}

// The reference and explicitly selected shared-head host paths use this same
// scalar arithmetic contract. CancelPoint is a no-op in the existing path.
template<class CancelPoint>
inline void gqa_head_scalar(GqaShape shape,GqaKv kv,std::span<const std::size_t> slots,
                            std::size_t h,const float* q,float* dst,std::span<float> scores,
                            float scale,CancelPoint&& cancel) {
    const auto dim=shape.dim,pitch=shape.kv_heads*dim;
    const auto kv_offset=h/(shape.query_heads/shape.kv_heads)*dim;
    float peak=-std::numeric_limits<float>::infinity();
    for (std::size_t t=0;t<slots.size();++t) {
        cancel(t);
        const auto* key=kv.keys.data()+slots[t]*pitch+kv_offset;
        float dot=0;
        for (std::size_t d=0;d<dim;++d) dot=std::fma(q[d],key[d],dot);
        const auto score=dot*scale;
        if (!std::isfinite(score)) throw std::runtime_error("nonfinite GQA score");
        scores[t]=score;
        peak=std::max(peak,score);
    }
    float denominator=0;
    for (std::size_t t=0;t<slots.size();++t) {
        cancel(t);
        const auto weight=std::exp(scores[t]-peak);
        scores[t]=weight;
        denominator+=weight;
    }
    std::fill_n(dst,dim,0.f);
    for (std::size_t t=0;t<slots.size();++t) {
        cancel(t);
        const auto* value=kv.values.data()+slots[t]*pitch+kv_offset;
        for (std::size_t d=0;d<dim;++d)
            dst[d]=std::fma(scores[t],value[d],dst[d]);
    }
    for (std::size_t d=0;d<dim;++d) {
        dst[d]=(dst[d]/denominator)/(1.f+std::exp(-q[dim+d]));
        if (!std::isfinite(dst[d])) throw std::runtime_error("nonfinite GQA output");
    }
}
} // namespace detail

// Each row is independent: process consecutive rows or any subspan with
// unchanged output. Q/gate: [row,query head,2,dim] (Q followed by gate).
// Output: [row,query head,dim]. Adjacent query heads share a KV head.
// Caller precondition (not checked): output and scratch must not alias any
// input or each other, and referenced Q/gate/K/V inputs must be finite.
// Extents/positions/group order and all referenced slots are validated before
// writing output. Nonfinite attention logits or outputs are arithmetic
// errors and may leave partial output. The sigmoid saturates at extreme gates.
// FP32 FMA follows increasing channel/token order, subtracts the peak before
// exp, then applies sigmoid(gate). This is a host reference, not bitwise
// equivalence to CUDA warp/tree sums or the existing Flash strict path.
inline void gqa_attention(GqaShape shape,GqaKv kv,std::span<const GqaRow> rows,
                          std::span<const float> q_gate,std::span<float> out,GqaScratch scratch) {
    const auto geometry=detail::gqa_validate(shape,kv,rows,q_gate,out,
                                              std::min(scratch.slots.size(),scratch.scores.size()),
                                              [](std::size_t){});
    const auto [qh,kh,dim]=shape;
    const auto scale=1.f/std::sqrt(float(dim));
    for (std::size_t r=0;r<rows.size();++r) {
        std::size_t length=0;
        detail::gqa_tokens(rows[r],[&](std::size_t t) {
            scratch.slots[length++]=detail::gqa_slot(t,kv.pages,geometry.capacity);
        });
        for (std::size_t h=0;h<qh;++h) {
            const auto* q=q_gate.data()+(r*qh+h)*2*dim;
            auto* dst=out.data()+(r*qh+h)*dim;
            detail::gqa_head_scalar(shape,kv,scratch.slots.first(length),h,q,dst,
                                    scratch.scores,scale,[](std::size_t){});
        }
    }
}
} // namespace ae::cpu
