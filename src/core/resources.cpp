#include "core/resources.hpp"
#ifdef __linux__
#include "core/cgroup_memory.hpp"
#include "core/cpu_affinity.hpp"
#endif
#ifndef _WIN32
#include "core/cpu_topology.hpp"
#endif
#include <algorithm>
#include <bit>
#include <span>
#include <stdexcept>
#include <utility>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fstream>
#include <sched.h>
#include <unistd.h>
#endif
#ifdef AE_CUDA
#include "backends/greedy.cuh"
#include <cuda_runtime_api.h>
#endif

namespace ae {
#ifdef AE_CUDA
std::string device_uuid(const char (&bytes)[16]) {
    constexpr char hex[]="0123456789abcdef";
    std::string uuid;
    uuid.reserve(32);
    for (unsigned char byte:bytes) {
        uuid+=hex[byte>>4];
        uuid+=hex[byte&15];
    }
    return uuid;
}
#endif

void require_budget(const char* resource, uint64_t needed, uint64_t available) {
    if (needed <= available) return;
    throw std::runtime_error(std::string(resource) + " short by " + std::to_string(needed - available)
        + " bytes (need " + std::to_string(needed) + ", available " + std::to_string(available) + ")");
}

namespace {
#ifdef _WIN32
DWORD_PTR process_mask() {
    DWORD_PTR available, system;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &available, &system))
        throw std::runtime_error("CPU affinity unavailable");
    return available;
}

void require_cuda_mask(DWORD_PTR mask) {
    if (std::popcount(mask)<2)
        throw std::runtime_error("Windows CUDA requires at least two logical CPUs. Restore process affinity or use --cores 2.");
}

std::vector<DWORD_PTR> core_masks() {
    const auto available = process_mask();
    DWORD bytes = 0;
    GetLogicalProcessorInformation(nullptr, &bytes);
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> info(bytes / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
    if (!GetLogicalProcessorInformation(info.data(), &bytes))
        throw std::runtime_error("CPU topology unavailable");
    std::vector<DWORD_PTR> cores;
    for (const auto& item : info)
        if (item.Relationship == RelationProcessorCore && (item.ProcessorMask & available))
            cores.push_back(item.ProcessorMask & available);
    return cores;
}

constexpr DWORD_PTR budget_mask(std::span<const DWORD_PTR> cores, unsigned count, bool use_cuda) {
    if (count==1) {
        // A partial parent mask can leave the first core without its SMT sibling.
        for (auto core:cores)
            if (!use_cuda || std::popcount(core)>=2) return core;
        return 0;
    }
    DWORD_PTR mask = 0;
    for (unsigned i=0; i<count; ++i) mask |= cores[i] & (0 - cores[i]);
    return mask;
}

// Exercise partial and absent SMT without changing a running process's affinity.
static_assert([] {
    constexpr DWORD_PTR partial[]{1,12}, singles[]{1,4};
    return budget_mask(partial,1,true)==12 && budget_mask(partial,2,true)==5 &&
           budget_mask(singles,1,true)==0 && budget_mask(singles,1,false)==1;
}());
#else
std::vector<int> core_masks() {
    std::vector<int> ids;
#ifdef __linux__
    ids=detail::read_cpu_mask().ids();
#else
    cpu_set_t available;
    if (sched_getaffinity(0, sizeof(available), &available))
        throw std::runtime_error("CPU affinity unavailable");
    for (int id=0;id<CPU_SETSIZE;++id) if (CPU_ISSET(id,&available)) ids.push_back(id);
#endif
    std::vector<detail::LogicalCpu> visible;
    bool missing=false;
    for (int id:ids) {
        auto path="/sys/devices/system/cpu/cpu"+std::to_string(id)+"/topology/";
        int socket,core;
        std::optional<detail::CoreId> identity;
        if (std::ifstream(path+"physical_package_id")>>socket && std::ifstream(path+"core_id")>>core)
            identity=detail::CoreId{socket,core};
        missing=missing || !detail::known_core(identity);
        visible.push_back({id,identity});
    }
    std::ifstream cpuinfo;
    if (missing) cpuinfo.open("/proc/cpuinfo");
    auto cores=detail::physical_cpu_ids(visible,cpuinfo);
#ifdef __linux__
    // Standalone operator calibration must see the same effective budget as the planner.
    auto count=static_cast<unsigned>(cores.size());
    detail::clamp_cgroup_cpu(count);
    cores.resize(count);
#endif
    return cores;
}
#endif
}

void require_cuda_host() {
#if defined(_WIN32) && defined(AE_CUDA)
    require_cuda_mask(process_mask());
#endif
}

void limit_cores(unsigned count) {
    limit_cores(count,true);
}

static void apply_cores(const auto& cores, unsigned count, bool use_cuda) {
    if (!count || count > cores.size()) throw std::runtime_error("invalid physical CPU budget");
#ifdef _WIN32
#ifndef AE_CUDA
    use_cuda=false;
#endif
    const auto mask=budget_mask(cores,count,use_cuda);
    if (use_cuda) require_cuda_mask(mask);
    if (!SetProcessAffinityMask(GetCurrentProcess(), mask))
#elif defined(__linux__)
    auto mask=detail::selected_cpu_mask(std::span(cores).first(count));
    if (sched_setaffinity(0,mask.bytes,mask.set.get()))
#else
    cpu_set_t mask;
    CPU_ZERO(&mask);
    for (unsigned i=0; i<count; ++i) CPU_SET(cores[i], &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask))
#endif
        throw std::runtime_error("cannot apply CPU budget");
}

void limit_cores(unsigned count, bool use_cuda) {
    apply_cores(core_masks(),count,use_cuda);
}

namespace {
Host probe_host(const std::vector<int>& gpus, bool inventory, unsigned core_budget) {
    Host host{};
    const auto cores=core_masks();
    host.cores = static_cast<unsigned>(cores.size());
#ifdef _WIN32
    MEMORYSTATUSEX mem{sizeof(mem)};
    if (!GlobalMemoryStatusEx(&mem)) throw std::runtime_error("RAM unavailable");
    host.total_ram = mem.ullTotalPhys;
    host.free_ram = mem.ullAvailPhys;
#else
    std::ifstream mem("/proc/meminfo");
    std::string key, unit;
    uint64_t value;
    while (mem >> key >> value >> unit) {
        if (key=="MemTotal:") host.total_ram = value*1024;
        if (key=="MemAvailable:") { host.free_ram = value*1024; break; }
    }
#ifdef __linux__
    detail::clamp_cgroup_memory(host.total_ram,host.free_ram);
#endif
#endif
    // Keep the original capacity for planning. On Linux, CUDA may create
    // helper threads during its first call; those threads inherit the current
    // affinity, not a mask applied later to the calling thread.
    if (core_budget && core_budget<=host.cores) apply_cores(cores,core_budget,!gpus.empty());
    host.gpu_status = "disabled";
#ifdef AE_CUDA
    if (!inventory && gpus.empty()) return host;
    require_cuda_host();
    int n = 0;
    auto status = cudaGetDeviceCount(&n);
    if (status != cudaSuccess) {
        host.gpu_status = cudaGetErrorString(status);
        return host;
    }
    host.gpu_status = n ? "available" : "no_cuda_device";
    for (int id=0; id<n; ++id) {
        if (!inventory && std::find(gpus.begin(),gpus.end(),id)==gpus.end()) continue;
        auto check=[](cudaError_t code) {
            if (code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
        };
        cudaDeviceProp props{};
        char pci[32]{};
        check(cudaGetDeviceProperties(&props,id));
        check(cudaDeviceGetPCIBusId(pci,sizeof(pci),id));
        size_t free=0, total=props.totalGlobalMem;
        if (!inventory) {
            check(cudaSetDevice(id));
            // The driver resolves native images and PTX. An SM list alone
            // cannot predict whether this device can load the executable.
            const auto image=cuda::check_kernel_image();
            if (image!=cudaSuccess)
                throw std::runtime_error("CUDA kernel probe failed on GPU "+std::to_string(id)+
                    " (SM "+std::to_string(props.major*10+props.minor)+"): "+cudaGetErrorName(image));
            check(cudaMemGetInfo(&free,&total));
        }
        auto uuid=device_uuid(props.uuid.bytes);
        if (uuid.find_first_not_of('0')==std::string::npos) uuid.clear();
        host.devices.push_back({id, props.major*10+props.minor, props.name,pci,total,free,
                                props.multiProcessorCount,std::move(uuid)});
    }
#else
    host.gpu_status = "cpu_build";
#endif
    return host;
}
}

Host probe(const std::vector<int>& gpus, bool inventory) {
    return probe_host(gpus,inventory,0);
}

Host probe_limited(const std::vector<int>& gpus, unsigned cores) {
    return probe_host(gpus,false,cores);
}
}
