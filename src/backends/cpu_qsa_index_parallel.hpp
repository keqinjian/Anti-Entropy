#pragma once

#include "cpu_qsa_index.hpp"
#include "core/workers.hpp"

#include <utility>

namespace ae::cpu {

// Maximum additional candidate payload for a caller-granted crew, beyond
// the ordinary 512-entry result heap. The leader can use that result heap
// as its local heap. No per-history score bank or private worker pool.
// A caller may price the full grant even if fewer workers can participate.
inline std::size_t qsa_index_parallel_extra(unsigned workers) {
    constexpr auto keep=qsa_index_selected;
    if (!workers || std::size_t(workers-1)>std::numeric_limits<std::size_t>::max()/keep)
        throw std::invalid_argument("host QSA parallel heap extent overflow");
    return std::size_t(workers-1)*keep;
}

// Explicit parallel research path. Dense rows, unsupported ISA (null dot),
// or a single granted worker use the existing selector without additional
// scratch. No automatic performance threshold: callers should retain the
// serial path where dispatch/merge overhead dominates. Other calls use a
// single dispatch and one fixed heap per active
// worker. The caller owns the existing crew, the packed query, ordinary
// result heap, and extra heaps; all range disjointness is an unchecked
// precondition. Caller must keep the FP environment identical across all
// participating threads. On error the crew joins before rethrow; no IDs
// are published.
// Same group ranking and score bits as the scalar reference, not necessarily
// the same internal heap ordering (the heap is scratch, not a result format).
inline std::span<const int> qsa_index_select_parallel(
    std::span<const float> pools,std::size_t position,std::span<const float> raw_q,
    std::span<const float> qnorm,std::span<int> selected,std::span<QsaHostCandidate> scratch,
    QsaIndexAcceleration accel,Workers& workers,Crew crew,std::span<QsaHostCandidate> extra) {
    constexpr auto keep=qsa_index_selected,block=qsa_index_dot_groups;
    const auto groups=detail::qsa_index_visible_groups(pools,position,raw_q,qnorm);
    if (groups<=keep || !accel.dot)
        return qsa_index_select(pools,position,raw_q,qnorm,selected,scratch,accel);
    const unsigned end=crew.end?crew.end:workers.size();
    if (crew.begin>=end || end>workers.size())
        throw std::invalid_argument("inconsistent host QSA parallel crew");
    const auto blocks=(groups+block-1)/block;
    const unsigned active=unsigned(std::min<std::size_t>(end-crew.begin,blocks));
    if (active==1)
        return qsa_index_select(pools,position,raw_q,qnorm,selected,scratch,accel);
    detail::qsa_index_require_scratch(selected,scratch);
    if (accel.packed_query.size()<qsa_index_packed_floats || extra.size()<qsa_index_parallel_extra(active))
        throw std::invalid_argument("host QSA parallel scratch too small");
    auto* query=accel.packed_query.data();
    detail::qsa_index_pack_query(raw_q,qnorm,position,query);

    // Split whole blocks, except the final partial block. Quotient and
    // remainder avoid overflow even for an impractically large crew.
    const auto range=[&](unsigned lane) {
        const auto per=blocks/active, remainder=blocks%active;
        const auto first=std::size_t(lane)*per+std::min<std::size_t>(lane,remainder);
        const auto count=per+(lane<remainder);
        return std::pair{first*block,std::min(groups,(first+count)*block)};
    };
    const auto heap=[&](unsigned lane) {
        return lane?extra.data()+std::size_t(lane-1)*keep:scratch.data();
    };
    workers.run([&](unsigned worker) {
        const auto lane=worker-crew.begin;
        const auto [begin,finish]=range(lane);
        auto* local=heap(lane);
        detail::qsa_index_scan(pools,begin,finish,query,accel.dot,[&](std::size_t id,float score) {
            detail::qsa_index_heap_add(local,id-begin,{score,int(id)});
        });
    },{crew.begin,crew.begin+active});

    // Under the total (score descending, logical ID ascending) order, any
    // global top-K entry must appear in the top-K of its own disjoint range:
    // otherwise K strictly better entries in that range already precede it.
    // Thus only the retained local sets need merging. Keep the leader's
    // heap in place; a short local range holds its (unheapified) full list.
    auto* global=heap(0);
    const auto [first,last]=range(0);
    auto retained=std::min(keep,last-first);
    for (unsigned lane=1;lane<active;++lane) {
        const auto [begin,finish]=range(lane);
        const auto count=std::min(keep,finish-begin);
        const auto* local=heap(lane);
        for (std::size_t i=0;i<count;++i) {
            detail::qsa_index_heap_add(global,retained,local[i]);
            if (retained<keep) ++retained;
        }
    }
    if (retained!=keep) throw std::logic_error("host QSA parallel heap did not fill");
    return detail::qsa_index_selected_ids(selected,global);
}

} // namespace ae::cpu
