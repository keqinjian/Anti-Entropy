#pragma once

#include "codec/kv.hpp"
#include <cstdint>

namespace ae::planner {

struct KvChoice { unsigned half=0, i8=0; bool prefix=false; };

// Exposure to downstream routing decisions, in FP16 last-bank units.
// Count each affected suffix once and INT8 a second time. This is a prior
// for ranking legal placements, not an error bound or an accuracy score.
constexpr double kv_risk(unsigned layers,unsigned half,unsigned i8) {
    const auto triangle=[](unsigned n) { return double(n)*(n+1)*0.5; };
    return layers ? (triangle(half+i8)+triangle(i8))/triangle(layers) : 0;
}

constexpr KvChoice choose_kv(unsigned layers,unsigned capacity,uint64_t deficit) {
    if (!deficit || !capacity) return {};
    constexpr auto saved=[](KvStorage f) {
        return 2ull*sizeof(float)*(kv_words(KvStorage::f32)-kv_words(f));
    };
    const uint64_t fp16=saved(KvStorage::f16)*capacity, int8=saved(KvStorage::i8)*capacity;
    if (deficit>int8*layers) return {};
    KvChoice best{};
    double risk=3;
    for (unsigned i=0;i<=layers;++i) {
        const unsigned h=deficit>i*int8 ? unsigned((deficit-i*int8+fp16-1)/fp16) : 0;
        if (h+i>layers) continue;
        if (const auto cost=kv_risk(layers,h,i);cost<risk) {
            best={h,i};
            risk=cost;
        }
        if (!h) break;
    }
    // Give the dense prefix back to the INT8 suffix if doing so does
    // not force a single additional bank into reduced precision.
    best.prefix=best.i8 && capacity>kv_prefix &&
        best.half*fp16+best.i8*saved(KvStorage::i8)*(capacity-kv_prefix)>=deficit;
    return best;
}

// Account only the K and V planes. Index, recurrent state, draft history
// and transient loans have separate owners and are never savings here.
struct KvCost {
    uint64_t bytes=0, fp32=0;
    double risk=0;
    constexpr uint64_t saved() const { return fp32-bytes; }
};

constexpr KvCost kv_cost(const auto& p) {
    const auto rows=p.kv_capacity;
    KvCost cost{};
    for (unsigned i=0;i<p.kv_layers;++i) {
        const bool mirror=p.kv_replica_begin<=i && i<p.kv_replica_end;
        const uint64_t scale=(mirror?4:2)*sizeof(float);
        cost.fp32+=scale*kv_extent(KvStorage::f32,rows);
        cost.bytes+=scale*kv_extent(p.kv_storage(i),rows);
    }
    cost.risk=kv_risk(p.kv_layers,p.kv_half_layers,p.kv_i8_layers);
    if (p.kv_prefix8 && rows) {
        const double protected_fraction=rows>kv_prefix ? double(kv_prefix)/rows : 1.;
        const auto protected_layers=p.kv_prefix16 ? p.kv_half_layers : 0;
        cost.risk-=kv_risk(p.kv_layers,protected_layers,p.kv_i8_layers)*protected_fraction;
    }
    return cost;
}

} // namespace ae::planner
