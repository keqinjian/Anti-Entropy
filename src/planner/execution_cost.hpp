#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace ae::planner {

// Compare alternatives over the same lease. Charge preparation, eviction
// and dependent work to serial_us. Only the three parallel lanes overlap.
struct ExecutionCost {
    std::uint64_t bytes=0,transfer=0;
    double cpu_us=0,gpu_us=0,serial_us=0;

    constexpr double elapsed(double link_gbps) const {
        if (transfer && !(link_gbps>0)) return std::numeric_limits<double>::infinity();
        const double dma=transfer ? transfer/(1000*link_gbps) : 0.;
        return serial_us+std::max({dma,cpu_us,gpu_us});
    }
};

enum class Reason { faster, no_gain, capacity, unmeasured };

struct Decision {
    Reason reason;
    double saved_us=0,us_per_mib=0;
    constexpr bool take() const { return reason==Reason::faster; }
};

// The current path is already feasible. No extra bytes means there is no
// scarce storage to rank, so compare its absolute saving directly.
constexpr Decision compare_execution(ExecutionCost current,ExecutionCost candidate,
                                     std::uint64_t room,double link_gbps=0) {
    if (candidate.bytes>room) return {Reason::capacity};
    if ((current.transfer || candidate.transfer) && !(link_gbps>0)) return {Reason::unmeasured};
    const auto saved=current.elapsed(link_gbps)-candidate.elapsed(link_gbps);
    const auto extra=candidate.bytes>current.bytes ? candidate.bytes-current.bytes : 0;
    return {saved>0 ? Reason::faster : Reason::no_gain,saved,extra ? saved*(1<<20)/extra : 0};
}

} // namespace ae::planner
