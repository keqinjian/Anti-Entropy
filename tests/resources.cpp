#include "core/resources.hpp"
#include "core/cpu_topology.hpp"
#include <sstream>
#include <future>
#include <sched.h>
#include <stdexcept>

static cpu_set_t affinity() {
    cpu_set_t mask;
    if (sched_getaffinity(0,sizeof(mask),&mask)) throw std::runtime_error("CPU affinity unavailable");
    return mask;
}

static void topology_fixtures() {
    using ae::detail::CoreId;
    using ae::detail::LogicalCpu;
    const auto check=[](const char* name,std::span<const LogicalCpu> cpus,const char* info,std::vector<int> expected) {
        std::istringstream input(info);
        if (ae::detail::physical_cpu_ids(cpus,input)!=expected)
            throw std::runtime_error(std::string(name)+": unexpected CPU topology");
    };
    constexpr auto info=
        "processor : 0\nphysical id : 0\ncore id : 3\n\n"
        "processor : 1\nphysical id : 1\ncore id : 3\n\n"
        "processor : 7\nphysical id : 0\ncore id : 3\n\n"
        "processor : 8\nphysical id : 0\ncore id : 4\n";
    const LogicalCpu missing[]={{0,{}},{1,{}},{7,{}}};
    check("missing sysfs with SMT and repeated core id on another socket",missing,info,{0,1});
    const LogicalCpu partial[]={{0,CoreId{0,3}},{7,{}},{8,{}}};
    check("partial sysfs",partial,info,{0,8});
    const LogicalCpu affinity_only[]={{7,{}},{8,{}}};
    check("never add a sibling outside affinity",affinity_only,info,{7,8});
    const LogicalCpu complete[]={{0,CoreId{0,3}},{7,CoreId{0,3}},{8,CoreId{0,4}}};
    check("authoritative sysfs",complete,"processor : 7\nphysical id : 8\ncore id : 9",{0,8});
    check("conflicting interfaces",partial,
          "processor: 0\nphysical id: 1\ncore id: 3\n\n"
          "processor: 7\nphysical id: 0\ncore id: 3\n",{0,7,8});
    check("missing core IDs do not interpret aggregate counts",missing,
          "processor: 0\ncpu cores: 1\nsiblings: 2\n\n"
          "processor: 7\ncpu cores: 1\nsiblings: 2\n",{0,1,7});
    check("duplicate processor records invalidated",partial,
          "processor: 7\nphysical id: 0\ncore id: 3\n\n"
          "processor: 7\nphysical id: 0\ncore id: 3\n",{0,7,8});
    check("malformed and negative topology IDs",partial,
          "processor: 7\nphysical id: 0\ncore id: 3 trailing\n\n"
          "processor: 8\nphysical id: -1\ncore id: 3\n",{0,7,8});
    check("absent cpuinfo retains affinity",missing,"",{0,1,7});
    const LogicalCpu unknown[]={{0,CoreId{-1,-1}},{7,CoreId{-1,-1}},{8,CoreId{0,-1}}};
    check("negative sysfs sentinels allow cpuinfo confirmation",unknown,info,{0,8});
    check("unconfirmed sentinels represent logical slots, not physical identity",unknown,"",{0,7,8});
    const LogicalCpu partial_unknown[]={{0,CoreId{0,3}},{7,CoreId{-1,3}},{8,CoreId{0,-1}}};
    check("one negative coordinate is unknown",partial_unknown,info,{0,8});

}

int main() {
    topology_fixtures();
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
