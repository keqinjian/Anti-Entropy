#include "core/cgroup_memory.hpp"

#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {
using ae::detail::clamp_cgroup_memory;
using ae::detail::clamp_cgroup_cpu;
using Values=std::map<std::string,std::string>;
using Budget=std::pair<std::uint64_t,std::uint64_t>;

void check(const char* name,const char* member,const char* mounts,const Values& files,
           Budget expected,Budget host={64,40},bool no_reads=false) {
    std::istringstream membership(member),mountinfo(mounts);
    unsigned reads=0;
    auto read=[&](const std::filesystem::path& path)->std::optional<std::string> {
        ++reads;
        auto it=files.find(path.string());
        if (it==files.end()) return {};
        return it->second;
    };
    clamp_cgroup_memory(membership,mountinfo,read,4096,host.first,host.second);
    if (host!=expected || (no_reads && reads))
        throw std::runtime_error(std::string(name)+": unexpected memory budget or mount access");
}

void v2() {
    constexpr auto member="0::/team/job\n";
    constexpr auto mount="12 1 0:3 / /quota rw shared:7 - cgroup2 none rw\n";
    check("v2 ancestor remaining",member,mount,{
        {"/quota/team/job/memory.max","16\n"},{"/quota/team/job/memory.current","4\n"},
        {"/quota/team/memory.max","20\n"},{"/quota/team/memory.current","18\n"},
        {"/quota/memory.max","max\n"}
    },{16,2});
    check("unlimited leaf still uses ancestor",member,mount,{
        {"/quota/team/job/memory.max","max"},
        {"/quota/team/memory.max","20"},{"/quota/team/memory.current","18"}
    },{20,2});
    check("over current",member,mount,{
        {"/quota/team/job/memory.max","8"},{"/quota/team/job/memory.current","9"}
    },{8,0});
    check("zero limit",member,mount,{
        {"/quota/team/job/memory.max","0"},{"/quota/team/job/memory.current","0"}
    },{0,0});
    check("host limit remains lower",member,mount,{
        {"/quota/team/job/memory.max","128"},{"/quota/team/job/memory.current","3"}
    },{64,40});
    check("current unreadable",member,mount,{
        {"/quota/team/job/memory.max","16"}
    },{16,0});
    check("current malformed",member,mount,{
        {"/quota/team/job/memory.max","16"},{"/quota/team/job/memory.current","unknown"}
    },{16,0});
    check("limit unreadable",member,mount,{
        {"/quota/team/job/memory.current","3"},
        {"/quota/team/memory.max","20"},{"/quota/team/memory.current","18"}
    },{20,2});
    check("no finite limit",member,mount,{
        {"/quota/team/job/memory.max","max"},{"/quota/team/memory.max","max"},
        {"/quota/team/job/memory.high","1"}
    },{64,40});
    check("malformed limit",member,mount,{
        {"/quota/team/job/memory.max","16 bytes"},
        {"/quota/team/memory.max","18446744073709551616"}
    },{64,40});

    // The wider mount exposes the parent; another alias exposes the current
    // charge when the first mount provides only the limit.
    check("aliases",member,
        "12 1 0:3 /team/job /job-view rw - cgroup2 none rw\n"
        "13 1 0:3 / /whole rw - cgroup2 none rw\n",{
        {"/job-view/memory.max","16"},
        {"/whole/team/job/memory.current","4"},
        {"/whole/team/memory.max","20"},{"/whole/team/memory.current","18"}
    },{16,2});
    check("escaped subtree",
        "0::/slice with space/job\\name\n",
        "12 1 0:3 /slice\\040with\\040space /quota\\040mount rw - cgroup2 none rw\n",{
        {"/quota mount/job\\name/memory.max","12"},
        {"/quota mount/job\\name/memory.current","3"},
        {"/quota mount/memory.max","20"},{"/quota mount/memory.current","17"}
    },{12,3});
    check("namespace root","0::/\n",mount,{
        {"/quota/memory.max","16"},{"/quota/memory.current","5"}
    },{16,11});
}

void cache_estimate() {
    constexpr auto member="0::/team/job\n";
    constexpr auto mount="12 1 0:3 / /quota rw - cgroup2 none rw\n";
    constexpr auto topology="nr_descendants 0\nnr_dying_descendants 0\n";
    constexpr auto stat="inactive_file 20\nfile_dirty 1\nfile_writeback 2\nactive_file 2\nanon 5\n";
    const Values download{
        {"/quota/team/job/memory.max","32"},{"/quota/team/job/memory.current","27"},
        {"/quota/team/job/cgroup.stat",topology},{"/quota/team/job/memory.stat",stat}
    };
    check("download cache",member,mount,download,{32,22});
    check("host free stays lower",member,mount,download,{32,10},{64,10});
    auto copy=download;
    copy["/quota/team/memory.max"]="30";
    copy["/quota/team/memory.current"]="29";
    copy["/quota/team/memory.stat"]="inactive_file 29\nfile_dirty 0\nfile_writeback 0\n";
    check("ancestor current includes siblings",member,mount,copy,{30,18});
    copy["/quota/team/memory.current"]="20"; // Below leaf.current, but above its cache credit.
    check("ancestor sample smaller than leaf",member,mount,copy,{30,10});
    copy["/quota/team/memory.max"]="16";
    copy["/quota/team/memory.current"]="3";
    check("inconsistent ancestor charge",member,mount,copy,{16,13});
    copy=download;
    copy["/quota/team/job/memory.current"]="32";
    check("cache at cap",member,mount,copy,{32,17});
    copy["/quota/team/job/memory.current"]="33";
    check("over cap with cache",member,mount,copy,{32,0});
    copy=download;
    copy["/quota/team/job/memory.stat"]="inactive_file 20\nfile_dirty 19\nfile_writeback 4\n";
    check("dirty and writeback eat credit",member,mount,copy,{32,5});
    copy["/quota/team/job/memory.stat"]="inactive_file 20\nfile_dirty 0\n";
    check("missing writeback",member,mount,copy,{32,5});
    copy["/quota/team/job/memory.stat"]="inactive_file 20\nfile_dirty 0\nfile_writeback unknown\n";
    check("unreadable writeback",member,mount,copy,{32,5});
    copy["/quota/team/job/memory.stat"]="inactive_file 28\nfile_dirty 0\nfile_writeback 0\n";
    check("inconsistent inactive cache",member,mount,copy,{32,5});
    copy=download;
    copy["/quota/team/job/cgroup.stat"]="nr_descendants 1\nnr_dying_descendants 0\n";
    check("not a leaf",member,mount,copy,{32,5});
    copy["/quota/team/job/cgroup.stat"]="nr_descendants 0\nnr_dying_descendants 1\n";
    check("dying descendants",member,mount,copy,{32,5});
    copy.erase("/quota/team/job/cgroup.stat");
    check("unknown topology",member,mount,copy,{32,5});

    check("alias provides complete leaf statistics",member,
          "12 1 0:3 /team/job /job-view rw - cgroup2 none rw\n"
          "13 1 0:3 / /whole rw - cgroup2 none rw\n",{
        {"/job-view/memory.max","32"},
        {"/whole/team/job/memory.current","27"},
        {"/whole/team/job/memory.stat",stat},
        {"/whole/team/job/cgroup.stat",topology}
    },{32,22});
    check("v1 only local file cache","3:memory:/team/job\n",
          "8 1 0:5 / /tree rw - cgroup none rw,memory\n",{
        {"/tree/team/job/memory.limit_in_bytes","32"},
        {"/tree/team/job/memory.usage_in_bytes","27"},
        {"/tree/team/job/memory.stat","inactive_file 10\ndirty 1\nwriteback 2\n"
                                      "total_inactive_file 25\ntotal_dirty 1\ntotal_writeback 2\n"}
    },{32,12});
}

void v1() {
    constexpr auto member="3:cpu,cpuacct:/other\n4:memory:/team/job\n0::/unified\n";
    constexpr auto mount="7 1 0:4 /unified /v2 rw - cgroup2 none rw\n"
                         "8 1 0:5 / /v1rw rw - cgroup none rw,memory\n";
    check("hybrid uses memory v1",member,mount,{
        {"/v2/memory.max","1"},{"/v2/memory.current","0"},
        {"/v1rw/team/job/memory.limit_in_bytes","16"},
        {"/v1rw/team/job/memory.usage_in_bytes","5"},
        {"/v1rw/team/memory.limit_in_bytes","20"},
        {"/v1rw/team/memory.usage_in_bytes","19"},
        {"/v1rw/team/memory.use_hierarchy","1"},
        {"/v1rw/memory.limit_in_bytes","9223372036854771712"}
    },{16,1});
    check("legacy non-hierarchical ancestor",member,mount,{
        {"/v1rw/team/job/memory.limit_in_bytes","16"},
        {"/v1rw/team/job/memory.usage_in_bytes","5"},
        {"/v1rw/team/memory.limit_in_bytes","6"},
        {"/v1rw/team/memory.usage_in_bytes","5"},
        {"/v1rw/team/memory.use_hierarchy","0"}
    },{16,11});
    check("v1 unlimited sentinel",member,mount,{
        {"/v1rw/team/job/memory.limit_in_bytes","9223372036854771712"},
        {"/v1rw/team/job/memory.stat","cache 5\nhierarchical_memory_limit 9223372036854771712\n"},
        {"/v1rw/team/memory.limit_in_bytes","-1"}
    },{64,40});
    constexpr auto subtree="8 1 0:5 /team/job /local rw - cgroup none rw,memory\n";
    check("v1 invisible ancestor capacity",member,subtree,{
        {"/local/memory.limit_in_bytes","9223372036854771712"},
        {"/local/memory.usage_in_bytes","4"},
        {"/local/memory.stat","cache 1\nhierarchical_memory_limit 12\n"}
    },{12,0});
    check("v1 visible hierarchy headroom",member,
        "8 1 0:5 /team/job /local rw - cgroup none rw,memory\n"
        "9 1 0:5 / /tree rw - cgroup none rw,memory\n",{
        {"/local/memory.stat","hierarchical_memory_limit 12\n"},
        {"/tree/team/memory.limit_in_bytes","12"},
        {"/tree/team/memory.usage_in_bytes","7"}
    },{12,5});
}

void no_mapping() {
    check("no membership","","1 0 0:1 / / rw - cgroup2 none rw\n",{}, {64,40},{64,40},true);
    check("no visible cgroup","0::/team/job\n","1 0 0:1 / / rw - tmpfs none rw\n",{},
          {64,40},{64,40},true);
    check("prefix is not a group boundary","0::/teamwork/job\n",
          "1 0 0:1 /team /quota rw - cgroup2 none rw\n",{}, {64,40},{64,40},true);
    check("unresolvable namespace mount root","0::/\n",
          "1 0 0:1 /.. /quota rw - cgroup2 none rw\n",{}, {64,40},{64,40},true);
    check("memory controller must be exact","3:memory:/job\n",
          "1 0 0:1 / /quota rw - cgroup none rw,notmemory\n",{}, {64,40},{64,40},true);
}

void check_cpu(const char* name,const char* member,const char* mounts,const Values& files,
               unsigned expected,unsigned cores=16,bool no_reads=false) {
    std::istringstream membership(member),mountinfo(mounts);
    unsigned reads=0;
    auto read=[&](const std::filesystem::path& path)->std::optional<std::string> {
        ++reads;
        auto it=files.find(path.string());
        if (it==files.end()) return {};
        return it->second;
    };
    clamp_cgroup_cpu(membership,mountinfo,read,cores);
    if (cores!=expected || (no_reads && reads))
        throw std::runtime_error(std::string(name)+": unexpected CPU budget or mount access");
}

void cpu_v2() {
    constexpr auto member="0::/team/job\n";
    constexpr auto mount="12 1 0:3 / /quota rw shared:7 - cgroup2 none rw\n";
    check_cpu("v2 leaf quota",member,mount,{{"/quota/team/job/cpu.max","250000 100000\n"}},3);
    check_cpu("v2 narrower ancestor",member,mount,{
        {"/quota/team/job/cpu.max","400000 100000"},
        {"/quota/team/cpu.max","70000 50000"},
        {"/quota/cpu.max","max 100000"}
    },2);
    check_cpu("v2 unlimited leaf",member,mount,{
        {"/quota/team/job/cpu.max","max 100000"},
        {"/quota/team/cpu.max","50000 100000"}
    },1);
    check_cpu("v2 missing leaf",member,mount,{{"/quota/team/cpu.max","300000 100000"}},3);
    check_cpu("v2 affinity already lower",member,mount,{{"/quota/team/job/cpu.max","800000 100000"}},4,4);
    check_cpu("v2 no finite limit",member,mount,{
        {"/quota/team/job/cpu.max","max 100000"},{"/quota/team/cpu.max","max 100000"}
    },16);
    check_cpu("v2 malformed and zero",member,mount,{
        {"/quota/team/job/cpu.max","200000 100000 extra"},
        {"/quota/team/cpu.max","200000 0"},{"/quota/cpu.max","0 100000"}
    },16);
    check_cpu("v2 overflow and missing period",member,mount,{
        {"/quota/team/job/cpu.max","18446744073709551616 100000"},
        {"/quota/team/cpu.max","1"}
    },16);
    check_cpu("v2 large ratio",member,mount,{{"/quota/team/job/cpu.max","18446744073709551615 1"}},16);
    check_cpu("v2 multiple mounts",member,
        "12 1 0:3 /team/job /job-view rw - cgroup2 none rw\n"
        "13 1 0:3 / /whole rw - cgroup2 none rw\n",{
        {"/job-view/cpu.max","800000 100000"},{"/whole/team/cpu.max","300000 100000"}
    },3);
    check_cpu("v2 namespace root","0::/\n",mount,{{"/quota/cpu.max","150000 100000"}},2);
    check_cpu("v2 escaped subtree","0::/slice with space/job\\name\n",
        "12 1 0:3 /slice\\040with\\040space /quota\\040mount rw - cgroup2 none rw\n",{
        {"/quota mount/job\\name/cpu.max","500000 100000"},
        {"/quota mount/cpu.max","100000 100000"}
    },1);
}

void cpu_v1() {
    constexpr auto member="3:cpu,cpuacct:/team/job\n4:memory:/other\n0::/unified\n";
    constexpr auto mount="7 1 0:4 /unified /v2 rw - cgroup2 none rw\n"
                         "8 1 0:5 / /cpu-mount rw - cgroup none rw,cpu,cpuacct\n"
                         "9 1 0:6 / /memory rw - cgroup none rw,memory\n";
    check_cpu("hybrid CPU uses v1",member,mount,{
        {"/v2/cpu.max","1000 100000"},
        {"/memory/team/job/cpu.cfs_quota_us","1000"},
        {"/memory/team/job/cpu.cfs_period_us","100000"},
        {"/cpu-mount/team/job/cpu.cfs_quota_us","450000"},
        {"/cpu-mount/team/job/cpu.cfs_period_us","100000"},
        {"/cpu-mount/team/cpu.cfs_quota_us","250000"},
        {"/cpu-mount/team/cpu.cfs_period_us","100000"}
    },3);
    check_cpu("v1 unlimited leaf",member,mount,{
        {"/cpu-mount/team/job/cpu.cfs_quota_us","-1"},
        {"/cpu-mount/team/job/cpu.cfs_period_us","100000"},
        {"/cpu-mount/team/cpu.cfs_quota_us","150000"},
        {"/cpu-mount/team/cpu.cfs_period_us","100000"}
    },2);
    check_cpu("v1 malformed quota and absent period",member,mount,{
        {"/cpu-mount/team/job/cpu.cfs_quota_us","400000"},
        {"/cpu-mount/team/cpu.cfs_quota_us","-2"},
        {"/cpu-mount/team/cpu.cfs_period_us","100000"}
    },16);
    check_cpu("hybrid CPU uses unified when only memory v1",
        "4:memory:/other\n0::/unified\n",mount,{{"/v2/cpu.max","250000 100000"}},3);
    check_cpu("v1 namespace subtree",member,
        "9 1 0:5 /team /local rw - cgroup none rw,cpu\n",{
        {"/local/cpu.cfs_quota_us","100000"},{"/local/cpu.cfs_period_us","100000"}
    },1);
}

void cpu_no_mapping() {
    check_cpu("no membership","","1 0 0:1 / / rw - cgroup2 none rw\n",{},16,16,true);
    check_cpu("unrelated view","0::/team/job\n",
        "1 0 0:1 /teamwork /quota rw - cgroup2 none rw\n",{},16,16,true);
    check_cpu("unresolvable namespace mount root","0::/\n",
        "1 0 0:1 /.. /quota rw - cgroup2 none rw\n",{},16,16,true);
    check_cpu("exact CPU controller","3:cpu:/job\n",
        "1 0 0:1 / /quota rw - cgroup none rw,cpuacct\n",{},16,16,true);
    check_cpu("not a cgroup mount","0::/team/job\n",
        "1 0 0:1 / /quota rw - tmpfs none rw\n",{},16,16,true);
}

}

int main() try {
    v2();
    cache_estimate();
    v1();
    no_mapping();
    cpu_v2();
    cpu_v1();
    cpu_no_mapping();
    std::cout<<"Linux cgroup resource budget tests passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
