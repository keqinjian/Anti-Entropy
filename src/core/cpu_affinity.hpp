#pragma once

#ifdef __linux__
#include <algorithm>
#include <cerrno>
#include <memory>
#include <sched.h>
#include <span>
#include <stdexcept>
#include <vector>

namespace ae::detail {

// A probe implementation limit, not an engine resource grant: 128 KiB
// represents over a million logical CPU IDs, far beyond current hosts.
// Refuse an unrepresentable mask rather than truncate it or keep allocating
// on repeated EINVAL.
inline constexpr std::size_t max_affinity_bytes=128u<<10;
inline constexpr std::size_t max_affinity_slots=max_affinity_bytes*8;
static_assert(CPU_SETSIZE<=max_affinity_slots);

// Linux can expose more logical CPU IDs than a fixed cpu_set_t can hold.
// Use the native sized mask API, including for a sparse high-ID cpuset.
struct CpuMask {
    std::size_t bytes;
    std::unique_ptr<cpu_set_t,void(*)(cpu_set_t*)> set;

    static std::size_t checked_size(std::size_t slots) {
        if (!slots || slots>max_affinity_slots)
            throw std::runtime_error("CPU affinity mask exceeds 128 KiB probe limit");
        const auto bytes=CPU_ALLOC_SIZE(slots);
        if (bytes>max_affinity_bytes)
            throw std::runtime_error("CPU affinity mask exceeds 128 KiB probe limit");
        return bytes;
    }

    explicit CpuMask(std::size_t slots)
        :bytes(checked_size(slots)),set(CPU_ALLOC(slots),[](cpu_set_t* p){CPU_FREE(p);}) {
        if (!set) throw std::bad_alloc();
        CPU_ZERO_S(bytes,set.get());
    }

    std::vector<int> ids() const {
        std::vector<int> result;
        for (std::size_t i=0;i<bytes*8;++i)
            if (CPU_ISSET_S(i,bytes,set.get())) result.push_back(static_cast<int>(i));
        return result;
    }
};

// EINVAL for the current thread's getaffinity means the kernel mask
// needs a larger buffer; the number of online CPUs alone is not a bound
// on its size (offline CPUs, sparse numbering, restricted affinity).
inline CpuMask read_cpu_mask(auto&& query) {
    for (std::size_t slots=CPU_SETSIZE;;slots=std::min(2*slots,max_affinity_slots)) {
        CpuMask mask(slots);
        const auto error=query(mask.bytes,mask.set.get());
        if (!error) return mask;
        if (error!=EINVAL) throw std::runtime_error("CPU affinity unavailable");
        if (slots==max_affinity_slots)
            throw std::runtime_error("CPU affinity mask exceeds 128 KiB probe limit");
    }
}

inline CpuMask read_cpu_mask() {
    return read_cpu_mask([](std::size_t bytes,cpu_set_t* set) {
        return sched_getaffinity(0,bytes,set)==0 ? 0 : errno;
    });
}

inline CpuMask selected_cpu_mask(std::span<const int> ids) {
    std::size_t slots=CPU_SETSIZE;
    for (auto id:ids) {
        if (id<0 || static_cast<std::size_t>(id)>=max_affinity_slots)
            throw std::runtime_error("CPU affinity ID outside 128 KiB probe limit");
        slots=std::max(slots,static_cast<std::size_t>(id)+1);
    }
    CpuMask mask(slots);
    for (auto id:ids) CPU_SET_S(id,mask.bytes,mask.set.get());
    return mask;
}
} // namespace ae::detail
#endif
