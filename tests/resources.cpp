#include "core/resources.hpp"
#include "core/cpu_topology.hpp"
#include "core/cpu_affinity.hpp"
#include <sstream>
#include <future>
#include <limits>
#include <sched.h>
#include <stdexcept>

static std::vector<int> affinity() {
    return ae::detail::read_cpu_mask().ids();
}

static void affinity_fixtures() {
    using namespace ae::detail;
    const std::vector<int> sparse{7,CPU_SETSIZE,3*CPU_SETSIZE+1};
    unsigned calls=0;
    const auto observed=read_cpu_mask([&](std::size_t bytes,cpu_set_t* set) {
        ++calls;
        if (bytes<CPU_ALLOC_SIZE(sparse.back()+1)) return EINVAL;
        for (int cpu:sparse) CPU_SET_S(cpu,bytes,set);
        return 0;
    });
    if (calls!=3 || observed.ids()!=sparse)
        throw std::runtime_error("large sparse affinity not recovered");
    const auto selected=selected_cpu_mask(std::span(sparse).subspan(1));
    if (selected.ids()!=std::vector<int>(sparse.begin()+1,sparse.end()))
        throw std::runtime_error("large sparse affinity grant widened or lost high IDs");
    const auto rejects=[](auto operation,std::string_view message) {
        try { operation(); }
        catch (const std::runtime_error& error) {
            if (std::string_view(error.what()).find(message)!=std::string_view::npos) return;
            throw;
        }
        throw std::runtime_error("invalid affinity accepted");
    };
    calls=0;
    rejects([&]{ read_cpu_mask([&](std::size_t,cpu_set_t*) { ++calls; return EPERM; }); },
            "CPU affinity unavailable");
    if (calls!=1) throw std::runtime_error("unrelated affinity error retried");

    std::size_t largest=0;
    unsigned attempts=0;
    rejects([&]{
        read_cpu_mask([&](std::size_t bytes,cpu_set_t*) {
            if (bytes<=largest || bytes>max_affinity_bytes)
                throw std::runtime_error("probe growth exceeded its bound");
            largest=bytes;
            ++attempts;
            return EINVAL;
        });
    },"128 KiB probe limit");
    if (largest!=max_affinity_bytes || attempts<2)
        throw std::runtime_error("probe stopped before its explicit safety limit");

    const int edge[]={static_cast<int>(max_affinity_slots)-1};
    if (selected_cpu_mask(edge).ids()!=std::vector<int>{edge[0]})
        throw std::runtime_error("last representable affinity ID lost");
    for (int cpu:{-1,static_cast<int>(max_affinity_slots),std::numeric_limits<int>::max()}) {
        const int invalid[]={cpu};
        rejects([&]{ selected_cpu_mask(invalid); },"ID outside");
    }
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
    affinity_fixtures();
    // This executable runs in its own process and never starts CUDA.
    const auto before=affinity();
    const auto host=ae::probe({});
    if (!host.cores) throw std::runtime_error("invalid host capacity");
    auto current=affinity();
    if (before!=current) throw std::runtime_error("ordinary probe changed CPU affinity");
    const auto oversized=ae::probe_limited({},host.cores+1);
    current=affinity();
    if (oversized.cores!=host.cores || before!=current)
        throw std::runtime_error("infeasible budget changed host capacity or affinity");
    const auto scoped=ae::probe_limited({},1);
    current=affinity();
    if (scoped.cores!=host.cores || current.size()!=1 ||
        std::find(before.begin(),before.end(),current.front())==before.end())
        throw std::runtime_error("core budget did not preserve capacity and narrow affinity");
    const auto worker=std::async(std::launch::async,affinity).get();
    if (current!=worker) throw std::runtime_error("new worker did not inherit the core budget");
}
