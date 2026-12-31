#pragma once
#include <array>
#include <cstdint>

namespace ae::codec {
// Logical packed bytes absent from the primary expert directory before
// secondary-cache recovery or CPU assignment. One count per layer window.
struct ExpertDemand {
    std::array<std::uint64_t,5> bytes{}; // 1–2, 3–4, 5–8, 9–16 and 17+ visits

    void add(unsigned rows,std::uint64_t payload) {
        if (rows) bytes[(rows>2)+(rows>4)+(rows>8)+(rows>16)]+=payload;
    }
    void record(const auto& counts,std::uint64_t payload) {
        for (unsigned n:counts) add(n,payload);
    }
    void accumulate(const ExpertDemand& end) { accumulate(end,ExpertDemand{}); }
    void accumulate(const ExpertDemand& end,const ExpertDemand& start) {
        for (unsigned i=0;i<bytes.size();++i) bytes[i]+=end.bytes[i]-start.bytes[i];
    }
};

struct HostTraffic {
    std::uint64_t experts=0, rows=0, wire=0, single=0;
    ExpertDemand demand;

    void accumulate(const HostTraffic& end) { accumulate(end,HostTraffic{}); }
    void accumulate(const HostTraffic& end,const HostTraffic& start) {
        experts+=end.experts-start.experts;
        rows+=end.rows-start.rows;
        wire+=end.wire-start.wire;
        single+=end.single-start.single;
        demand.accumulate(end.demand,start.demand);
    }
};
}
