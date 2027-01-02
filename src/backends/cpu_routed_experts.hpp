#pragma once

#include "cpu_projection.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace ae::cpu {

// Research entry point for resident packed expert matrices. A caller with
// streamed weights or insufficient scratch keeps its serial expert path.
// It owns the existing crew, every byte of scratch, and the immutable bank;
// no private pool, decoded weight cache or default placement change.
struct ExpertMatrices {
    ProjectionWeights gate,up,down;
};

enum class RoutedResult { complete, insufficient_scratch, cancelled };
struct RoutedScratchSize {
    std::size_t floats,indices;
    std::size_t bytes() const {
        if (floats>std::numeric_limits<std::size_t>::max()/sizeof(float) ||
            indices>(std::numeric_limits<std::size_t>::max()-floats*sizeof(float))/sizeof(std::size_t))
            throw std::invalid_argument("CPU routed scratch bytes overflow");
        return floats*sizeof(float)+indices*sizeof(std::size_t);
    }
};

namespace routed_detail {
constexpr std::size_t experts_max=256;
inline std::size_t mul(std::size_t a,std::size_t b) {
    if (b && a>std::numeric_limits<std::size_t>::max()/b)
        throw std::invalid_argument("CPU routed shape overflow");
    return a*b;
}
inline std::size_t add(std::size_t a,std::size_t b) {
    if (a>std::numeric_limits<std::size_t>::max()-b)
        throw std::invalid_argument("CPU routed shape overflow");
    return a+b;
}
inline unsigned checked_jobs(std::size_t count,unsigned crew_width) {
    // Workers::jobs uses an unsigned fetch_add counter. Every participating
    // worker also claims one terminal index, so reserve that counter space
    // for the parallel path. The single-worker path needs no terminal claim.
    const auto active=std::min(count,std::size_t(crew_width));
    constexpr auto limit=std::numeric_limits<unsigned>::max();
    if (!active || count>limit || (active>1 && count>limit-active))
        throw std::invalid_argument("CPU routed job count overflow");
    return unsigned(count);
}
inline bool overlaps(std::span<const std::byte> a,std::span<const std::byte> b) {
    if (a.empty() || b.empty()) return false;
    const std::less<const std::byte*> less;
    return less(a.data(),b.data()+b.size()) && less(b.data(),a.data()+a.size());
}
inline void disjoint(std::span<const std::byte> a,std::span<const std::byte> b) {
    if (overlaps(a,b)) throw std::invalid_argument("CPU routed buffers overlap");
}
inline float sigmoid(float x) { return 1.f/(1.f+std::exp(-x)); }
struct Group {
    std::size_t id,first,count;
};
} // namespace routed_detail

inline RoutedScratchSize routed_scratch(std::size_t rows,std::size_t routes,
                                        std::size_t width,std::size_t hidden) {
    using namespace routed_detail;
    if (!rows || !routes || routes>experts_max || !width || !hidden)
        throw std::invalid_argument("CPU routed invalid dimensions");
    // All routed copies plus the shared expert. The original packed bank
    // remains borrowed. Per-worker projection stack is unchanged.
    const auto picks=mul(rows,routes), total=add(picks,rows);
    const RoutedScratchSize layout{mul(total,mul(2,add(width,hidden))),picks};
    (void)layout.bytes();
    return layout;
}

// The caller supplies unique per-row expert IDs in original router rank
// order. The shared expert is always the final FMA term. The output is
// published only after both phases and a final submitter cancellation poll.
// No worker calls the cancellation callback; Workers joins even on exceptions.
// Scratch may be dirty after cancellation/failure; it has no persistent state.
inline RoutedResult routed_experts(std::span<const ExpertMatrices> bank,const ExpertMatrices& shared,
                                   std::size_t rows,std::size_t routes,std::span<const float> input,
                                   std::span<const unsigned> ids,std::span<const float> gains,
                                   std::span<const float> shared_scores,std::span<float> output,
                                   std::span<float> scratch,std::span<std::size_t> indices,
                                   Workers& workers,Crew crew={},
                                   const std::function<bool()>& cancelled={}) {
    using namespace routed_detail;
    const auto width=shared.gate.cols,hidden=shared.gate.channels;
    const auto need=routed_scratch(rows,routes,width,hidden);
    const auto picks=need.indices,total=add(picks,rows);
    if (bank.empty() || bank.size()>experts_max || routes>bank.size() || ids.size()!=picks ||
        gains.size()!=picks || shared_scores.size()!=rows ||
        input.size()!=mul(rows,width) || output.size()!=input.size())
        throw std::invalid_argument("CPU routed span length");
    if (!crew.end) crew.end=workers.size();
    if (crew.begin>=crew.end || crew.end>workers.size())
        throw std::invalid_argument("CPU routed invalid worker crew");
    if (scratch.size()<need.floats || indices.size()<need.indices)
        return RoutedResult::insufficient_scratch;
    const auto finite=[](float v){return std::isfinite(v);};
    if (!std::ranges::all_of(gains,finite) || !std::ranges::all_of(shared_scores,finite))
        throw std::invalid_argument("CPU routed nonfinite route gain");
    scratch=scratch.first(need.floats);
    indices=indices.first(need.indices);
    const auto out_bytes=std::as_bytes(output),tmp=std::as_bytes(scratch),map=std::as_bytes(indices);
    disjoint(out_bytes,tmp); disjoint(out_bytes,map); disjoint(tmp,map);
    for (auto read:{std::as_bytes(input),std::as_bytes(ids),std::as_bytes(gains),
                   std::as_bytes(shared_scores),std::as_bytes(bank),std::as_bytes(std::span(&shared,1))}) {
        disjoint(out_bytes,read); disjoint(tmp,read); disjoint(map,read);
    }

    // Bounded descriptors on the submitter stack: at most 256 active
    // routed groups and the shared group, independent of sequence length.
    std::array<std::size_t,experts_max> counts{},cursor{};
    std::array<Group,experts_max+1> groups{};
    for (std::size_t r=0;r<rows;++r) {
        std::array<bool,experts_max> seen{};
        for (std::size_t rank=0;rank<routes;++rank) {
            const auto id=ids[r*routes+rank];
            if (id>=bank.size() || seen[id]) throw std::invalid_argument("CPU routed invalid or duplicate expert ID");
            seen[id]=true;
            ++counts[id];
        }
    }
    auto matrix=[&](ProjectionWeights p,std::size_t k,std::size_t m) {
        if (p.cols!=k || p.channels!=m || p.bytes.size()!=mul(m,projection_row_bytes(p.encoding,k)))
            throw std::invalid_argument("CPU routed matrix shape mismatch");
        auto read=std::as_bytes(p.bytes);
        disjoint(out_bytes,read); disjoint(tmp,read); disjoint(map,read);
    };
    auto expert=[&](const ExpertMatrices& x) {
        matrix(x.gate,width,hidden); matrix(x.up,width,hidden); matrix(x.down,hidden,width);
    };
    std::size_t n=0,first=0;
    for (std::size_t id=0;id<bank.size();++id) if (counts[id]) {
        expert(bank[id]);
        cursor[id]=first;
        groups[n++]={id,first,counts[id]};
        first+=counts[id];
    }
    expert(shared);
    groups[n++]={bank.size(),picks,rows};
    const auto gate_tiles=(hidden-1)/64+1, down_tiles=(width-1)/256+1;
    const auto gate_jobs=checked_jobs(mul(n,gate_tiles),crew.end-crew.begin);
    const auto down_jobs=checked_jobs(mul(n,down_tiles),crew.end-crew.begin);
    if (cancelled && cancelled()) return RoutedResult::cancelled;

    auto packed=scratch.first(total*width);
    scratch=scratch.subspan(packed.size());
    auto gate=scratch.first(total*hidden);
    scratch=scratch.subspan(gate.size());
    auto up=scratch.first(total*hidden);
    auto down=scratch.subspan(up.size());
    for (std::size_t pick=0;pick<picks;++pick) {
        const auto at=cursor[ids[pick]]++;
        indices[pick]=at;
        std::copy_n(input.data()+(pick/routes)*width,width,packed.data()+at*width);
    }
    std::copy(input.begin(),input.end(),packed.begin()+picks*width);
    auto selected=[&](const Group& group)->const ExpertMatrices& {
        return group.id==bank.size()?shared:bank[group.id];
    };
    // Schedule channels within each expert without recursively waking the
    // same helper. Each tile owns disjoint columns and completes SwiGLU
    // inline; worker scheduling never changes any projection reduction.
    workers.jobs(gate_jobs,[&](unsigned,unsigned task) {
        const auto& g=groups[task/gate_tiles];
        const auto& w=selected(g);
        const auto lo=(task%gate_tiles)*64,hi=lo+std::min<std::size_t>(64,hidden-lo);
        auto x=packed.subspan(g.first*width,g.count*width);
        auto a=gate.subspan(g.first*hidden,g.count*hidden),b=up.subspan(g.first*hidden,g.count*hidden);
        project_channels(w.gate,g.count,x,a,lo,hi);
        project_channels(w.up,g.count,x,b,lo,hi);
        for (std::size_t r=0;r<g.count;++r) for (std::size_t j=lo;j<hi;++j) {
            auto& v=a[r*hidden+j];
            v=(v*sigmoid(v))*b[r*hidden+j];
        }
    },crew);
    if (cancelled && cancelled()) return RoutedResult::cancelled;
    workers.jobs(down_jobs,[&](unsigned,unsigned task) {
        const auto& g=groups[task/down_tiles];
        const auto lo=(task%down_tiles)*256,hi=lo+std::min<std::size_t>(256,width-lo);
        project_channels(selected(g).down,g.count,gate.subspan(g.first*hidden,g.count*hidden),
                         down.subspan(g.first*width,g.count*width),lo,hi);
    },crew);
    if (cancelled && cancelled()) return RoutedResult::cancelled;
    for (std::size_t r=0;r<rows;++r) {
        const auto gain=sigmoid(shared_scores[r]);
        for (std::size_t j=0;j<width;++j) {
            float v=0;
            for (std::size_t rank=0;rank<routes;++rank) {
                const auto pick=r*routes+rank;
                v=std::fma(down[indices[pick]*width+j],gains[pick],v);
            }
            output[r*width+j]=std::fma(down[(picks+r)*width+j],gain,v);
        }
    }
    return RoutedResult::complete;
}

} // namespace ae::cpu
