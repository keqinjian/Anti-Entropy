#include "core/resources.hpp"
#include <future>
#include <sched.h>
#include <stdexcept>

static cpu_set_t affinity() {
    cpu_set_t mask;
    if (sched_getaffinity(0,sizeof(mask),&mask)) throw std::runtime_error("CPU affinity unavailable");
    return mask;
}

int main() {
    // This executable runs in its own process and never starts CUDA.
    const auto before=affinity();
    const auto host=ae::probe({});
    if (!host.cores) throw std::runtime_error("invalid host capacity");
    auto current=affinity();
    if (!CPU_EQUAL(&before,&current)) throw std::runtime_error("ordinary probe changed CPU affinity");
    const auto oversized=ae::probe_limited({},host.cores+1);
    current=affinity();
    if (oversized.cores!=host.cores || !CPU_EQUAL(&before,&current))
        throw std::runtime_error("infeasible budget changed host capacity or affinity");
    const auto scoped=ae::probe_limited({},1);
    current=affinity();
    cpu_set_t intersection;
    CPU_AND(&intersection,&current,&before);
    if (scoped.cores!=host.cores || CPU_COUNT(&current)!=1 || !CPU_EQUAL(&current,&intersection))
        throw std::runtime_error("core budget did not preserve capacity and narrow affinity");
    const auto worker=std::async(std::launch::async,affinity).get();
    if (!CPU_EQUAL(&current,&worker)) throw std::runtime_error("new worker did not inherit the core budget");
}
