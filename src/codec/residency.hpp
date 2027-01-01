#pragma once

#include "codec/policy.hpp"
#include "planner/execution_cost.hpp"
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace ae::codec {

constexpr bool changes_layout(CodecPolicy p) {
    return p==CodecPolicy::representation || p==CodecPolicy::joint || phase_policy(p);
}
constexpr bool changes_residency(CodecPolicy p) {
    return p==CodecPolicy::residency || p==CodecPolicy::joint || phase_policy(p);
}

struct Lease {
    std::uint64_t room;
    unsigned reads, before_return;
    constexpr unsigned uses() const { return std::min(reads,before_return); }
};

// A known prompt has whole windows and at most one tail. For an open
// service, price the shortest and longest eligible calls at break-even.
// A view shared by both gets credit for both. Mutually exclusive views
// cannot each claim the same calls.
struct WindowDemand {
    unsigned window,minimum;
    std::uint64_t tokens;

    // Full tiles may share a temporary view within a window. A remainder
    // still makes its own representation choice.
    template<class Visit>
    constexpr void each(unsigned tile,bool shared,Visit visit) const {
        auto emit=[&](unsigned n,unsigned count) {
            if (!count) return;
            if (n>=tile) visit(tile,shared ? count : count*(n/tile));
            if (n%tile>=minimum) visit(n%tile,count);
        };
        if (tokens) {
            emit(window,unsigned(tokens/window));
            emit(unsigned(tokens%window),1);
        } else {
            emit(window,2);
            if (window>minimum) emit(minimum,2);
        }
    }
};

// Both paths present the same weight representation to the GEMM.
// Compare the extra reads of the packed tensor and writes of the panel.
// The temporary path borrows an already reserved per-stream slab.
struct Panel {
    std::uint64_t packed, bytes;
    double prepare_us=0, saved_us=0;
    unsigned passes=1; // materializations per lease visit, before retention

    constexpr double density(Lease l) const {
        const auto visits=l.uses()*passes;
        if (!bytes || visits<2) return 0;
        if (prepare_us || saved_us) {
            const planner::ExecutionCost temporary{0,0,0,visits*saved_us};
            const planner::ExecutionCost retained{bytes,0,0,prepare_us};
            return planner::compare_execution(temporary,retained,l.room).saved_us/bytes;
        }
        // Uncalibrated layouts compete on avoided traffic alone.
        return bytes<=l.room ? double((visits-1)*(packed+bytes))/bytes : 0;
    }
};

// Each entry is indivisible. Work in exact allocation units, normally
// whole MiB for layer views, and skip the search when all views fit.
template<class T>
void select_measured(std::vector<T>& items,std::uint64_t room) {
    std::uint64_t total=0,unit=0;
    for (const auto& item:items) {
        total+=item.bytes;
        unit=std::gcd(unit,item.bytes);
    }
    if (total<=room) return;
    auto remaining=room/unit;
    std::vector<double> best(remaining+1);
    std::vector<std::vector<bool>> take(items.size(),std::vector<bool>(remaining+1));
    for (size_t i=0;i<items.size();++i) {
        const auto width=items[i].bytes/unit;
        for (auto b=remaining;b>=width;--b) {
            const auto saved=best[b-width]+items[i].value;
            if (saved<=best[b]) continue;
            take[i][b]=true;
            best[b]=saved;
        }
    }
    size_t start=items.size();
    for (auto i=start;i-->0;) if (take[i][remaining]) {
        remaining-=items[i].bytes/unit;
        items[--start]=items[i];
    }
    items.erase(items.begin(),items.begin()+start);
}

// Streaming expert banks consist of fixed layers followed by a shared
// slot pool. Keep enough dynamic slots for a sweep and the decode horizon.
// Whole-layer promotion can remove a disk dependency in a single step.
struct ExpertBank {
    unsigned layers, width, slots, reserve;

    constexpr unsigned promote(unsigned hot,unsigned wanted) const {
        const auto floor=reserve+layers*hot;
        if (hot>=width || floor>=slots) return 0;
        return std::min({layers,wanted,(slots-floor)/(width-hot)});
    }
};

// Use a single unit for a whole list: calibrated exposed time if available,
// otherwise avoided traffic. No codecs or tensor names cross this boundary.
template<class T,class Describe>
void select_panels(std::vector<T>& items,Lease lease,Describe describe) {
    struct Candidate { T view; std::uint64_t bytes; double gain; };
    std::vector<Candidate> ranked;
    ranked.reserve(items.size());
    for (const auto& item:items) {
        const auto p=describe(item);
        if (const auto gain=p.density(lease); gain>0)
            ranked.push_back({item,p.bytes,gain});
    }
    std::stable_sort(ranked.begin(),ranked.end(),[](const auto& a,const auto& b) {
        return a.gain==b.gain ? a.bytes<b.bytes : a.gain>b.gain;
    });
    items.clear();
    for (const auto& item:ranked) {
        if (item.bytes>lease.room) continue;
        items.push_back(item.view);
        lease.room-=item.bytes;
    }
}

} // namespace ae::codec
