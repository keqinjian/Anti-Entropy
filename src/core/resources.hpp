#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace ae {
inline constexpr uint64_t MiB = 1ull << 20;
struct Device {
    int ordinal, sm;
    std::string name, pci;
    uint64_t total, free;
    int sms=0;
    std::string uuid;
};
struct Host {
    unsigned cores;
    uint64_t total_ram, free_ram;
    std::vector<Device> devices;
    std::string gpu_status;

    // Filtered probes retain CUDA ordinals, not positions in this vector.
    const Device* device(int ordinal) const {
        for (const auto& d:devices) if (d.ordinal==ordinal) return &d;
        return nullptr;
    }
};

#ifdef AE_CUDA
std::string device_uuid(const char (&bytes)[16]);
#endif

// An empty device list means CPU only. Probe memory only on authorized devices.
Host probe(const std::vector<int>& gpus, bool inventory = false);
// Apply a feasible core budget before initializing CUDA. Retain the original
// core capacity in Host so planners can report an excessive requested budget.
// On Linux the mask affects only the calling thread and threads it creates.
Host probe_limited(const std::vector<int>& gpus, unsigned cores);
// Call before the first CUDA operation in entry points that bypass probe().
void require_cuda_host();
void require_budget(const char* resource, uint64_t needed, uint64_t available);
// A CUDA build defaults to a driver-safe mask. CPU-only paths can opt out.
void limit_cores(unsigned count);
void limit_cores(unsigned count, bool use_cuda);
}
