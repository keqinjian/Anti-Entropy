#include "core/cgroup_memory.hpp"
#ifdef __linux__

#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string_view>
#include <vector>
#include <linux/magic.h>
#include <sys/vfs.h>
#include <unistd.h>

namespace ae::detail {
namespace {
using u64=std::uint64_t;
using Path=std::filesystem::path;
using namespace std::literals;

bool includes(std::string_view list,std::string_view item) {
    while (!list.empty()) {
        const auto pos=list.find(',');
        if (list.substr(0,pos)==item) return true;
        if (pos==list.npos) break;
        list.remove_prefix(pos+1);
    }
    return false;
}

// There is no reliable mapping for a cgroup outside the namespace root
// (for example /.. in mountinfo). Never guess a host-side mount path.
bool absolute_path(std::string_view path) {
    if (!path.starts_with('/')) return false;
    if (path=="/") return true;
    path.remove_prefix(1);
    while (!path.empty()) {
        const auto sep=path.find('/');
        const auto part=path.substr(0,sep);
        if (part.empty() || part=="." || part=="..") return false;
        if (sep==path.npos) return true;
        path.remove_prefix(sep+1);
    }
    return false;
}

// mountinfo escapes these four characters, unlike /proc/self/cgroup.
std::optional<std::string> mount_path(std::string_view value) {
    std::string out;
    for (size_t i=0;i<value.size();++i) {
        if (value[i]!='\\') { out+=value[i]; continue; }
        if (i+3>=value.size()) return {};
        const auto code=value.substr(i+1,3);
        if (code=="040") out+=' ';
        else if (code=="011") out+='\t';
        else if (code=="012") out+='\n';
        else if (code=="134") out+='\\';
        else return {};
        i+=3;
    }
    if (!absolute_path(out)) return {};
    return out;
}

struct Membership {
    std::string path;
    bool v2;
};

std::optional<Membership> controller_member(std::istream& input,std::string_view controller) {
    std::optional<Membership> legacy,unified;
    for (std::string line;std::getline(input,line);) {
        const auto a=line.find(':');
        if (a==line.npos) return {};
        const auto b=line.find(':',a+1);
        if (b==line.npos) return {};
        const auto controllers=std::string_view(line).substr(a+1,b-a-1);
        const auto path=line.substr(b+1);
        if (includes(controllers,controller)) {
            if (legacy) return {};
            legacy=Membership{path,false};
        } else if (controllers.empty() && line.substr(0,a)=="0") {
            if (unified) return {};
            unified=Membership{path,true};
        }
    }
    // In a hybrid hierarchy each controller belongs to v1 OR v2.
    auto member=legacy ? legacy : unified;
    if (member && !absolute_path(member->path)) return {};
    return member;
}

std::optional<std::string_view> relative_member(std::string_view root,std::string_view member) {
    if (root=="/") return member.substr(1);
    if (root==member) return ""sv;
    if (member.starts_with(root) && member.size()>root.size() && member[root.size()]=='/')
        return member.substr(root.size()+1);
    return {};
}

template<class Visit>
void visit_mounts(std::istream& mounts,const Membership& member,std::string_view controller,Visit visit) {
    // Traverse every matching mount: a wider view may expose a limiting
    // ancestor hidden by another mount of the same hierarchy.
    for (std::string line;std::getline(mounts,line);) {
        std::istringstream in(line);
        std::string id,parent,device,root,point,options,field,fs,source,super;
        if (!(in>>id>>parent>>device>>root>>point>>options)) continue;
        while (in>>field && field!="-") {}
        if (!(in>>fs>>source>>super)) continue;
        if (member.v2 ? fs!="cgroup2" : (fs!="cgroup" || !includes(super,controller))) continue;
        auto from=mount_path(root),to=mount_path(point);
        if (!from || !to) continue;
        auto relative=relative_member(*from,member.path);
        if (!relative) continue;
        const Path mount=*to;
        const Path group=relative->empty() ? mount : mount/Path(*relative);
        visit(mount,group);
    }
}

std::optional<u64> number(std::string_view value) {
    const auto first=value.find_first_not_of(" \t\r\n");
    if (first==value.npos) return {};
    const auto last=value.find_last_not_of(" \t\r\n");
    value=value.substr(first,last-first+1);
    u64 n{};
    const auto [end,ec]=std::from_chars(value.data(),value.data()+value.size(),n);
    if (ec!=std::errc{} || end!=value.data()+value.size()) return {};
    return n;
}

std::optional<u64> finite_limit(std::string_view text,bool v2,u64 page) {
    auto n=number(text); // v2 "max", v1 "-1", and failed reads are not numeric limits.
    // v1 exposes the kernel page counter's unlimited sentinel as bytes.
    const auto max64=static_cast<u64>(std::numeric_limits<std::int64_t>::max());
    if (!v2 && n) {
        if (*n>=max64-max64%page) return {};
        if constexpr (sizeof(long)==4) {
            if (*n==static_cast<u64>(std::numeric_limits<std::int32_t>::max())*page) return {};
        }
    }
    return n;
}

std::optional<u64> control_number(const CgroupReader& read,const Path& path) {
    if (auto text=read(path)) return number(*text);
    return {};
}

std::map<std::string,std::string> stat(const CgroupReader& read,const Path& path) {
    auto text=read(path);
    if (!text) return {};
    std::istringstream in(*text);
    std::map<std::string,std::string> fields;
    for (std::string key,value;in>>key>>value;)
        if (!fields.emplace(key,value).second) return {};
    return fields;
}

std::optional<u64> field(const std::map<std::string,std::string>& fields,const char* key) {
    auto it=fields.find(key);
    return it==fields.end() ? std::nullopt : number(it->second);
}

struct Cache {
    u64 inactive,dirty,writeback;

    std::optional<u64> clean(u64 used) const {
        if (inactive>used || dirty>used || writeback>used) return {};
        // Dirty and writeback can include active pages, and may overlap.
        // Deduct both anyway; never credit anonymous, active or slab memory.
        const auto rest=inactive>dirty ? inactive-dirty : 0;
        return rest>writeback ? rest-writeback : 0;
    }
};

struct Bounds {
    std::optional<u64> limit,headroom,hierarchy;
    std::vector<Cache> caches;
    static void narrow(std::optional<u64>& bound,u64 value) {
        bound=bound ? std::min(*bound,value) : value;
    }
    void group(u64 cap,std::optional<u64> used,u64 credit=0) {
        narrow(limit,cap);
        // Bytes of clean inactive file cache in our group may be reclaimable.
        // Keep each ancestor's other charges. An unknown usage or a group
        // already over its cap does not establish any usable headroom.
        if (!used || *used>cap) return narrow(headroom,0);
        if (credit>*used) credit=0; // Unreliable sample, no credit at this level.
        narrow(headroom,cap-(*used-credit));
    }
};

void sample_cache(Bounds& bounds,const CgroupReader& read,const Path& group,bool v2,u64 page) {
    if (v2) {
        // v2 memory.stat includes descendants. Do not count another group's
        // cache unless the current group is a leaf with no dying descendants.
        const auto topology=stat(read,group/"cgroup.stat");
        if (field(topology,"nr_descendants")!=0 || field(topology,"nr_dying_descendants")!=0) return;
    }
    const auto fields=stat(read,group/"memory.stat");
    if (!v2) {
        if (auto it=fields.find("hierarchical_memory_limit");it!=fields.end())
            if (auto limit=finite_limit(it->second,false,page)) Bounds::narrow(bounds.hierarchy,*limit);
    }
    const auto inactive=field(fields,"inactive_file");
    // v1 has local counters as well as total_* hierarchical counters. Use
    // only the local ones; on a leaf they are equal to the hierarchical values.
    const auto dirty=field(fields,v2 ? "file_dirty" : "dirty");
    const auto writeback=field(fields,v2 ? "file_writeback" : "writeback");
    if (inactive && dirty && writeback) bounds.caches.push_back({*inactive,*dirty,*writeback});
}

struct Charge {
    std::optional<u64> limit,used;
    bool excluded=false;
};

void sample(Bounds& bounds,std::map<Path,Charge>& charges,const CgroupReader& read,
            const Path& mount,Path group,Path logical,bool v2,u64 page) {
    sample_cache(bounds,read,group,v2,page);
    const auto* limit_file=v2 ? "memory.max" : "memory.limit_in_bytes";
    const auto* current_file=v2 ? "memory.current" : "memory.usage_in_bytes";
    for (bool leaf=true;;leaf=false,group=group.parent_path(),logical=logical.parent_path()) {
        // Different mount views of the same group can have different read
        // permissions. Collect evidence by group, not by physical pathname.
        auto& charge=charges[logical];
        // Older v1 kernels allowed non-hierarchical parents. Modern ones
        // always account descendants, but retain this compatibility knob.
        if (!v2 && !leaf && control_number(read,group/"memory.use_hierarchy")==0)
            charge.excluded=true;
        else {
            if (auto text=read(group/limit_file))
                if (auto cap=finite_limit(*text,v2,page)) Bounds::narrow(charge.limit,*cap);
            if (auto used=control_number(read,group/current_file))
                charge.used=charge.used ? std::max(*charge.used,*used) : *used;
        }
        if (group==mount) break;
    }
}

std::optional<std::string> read_control(const Path& path) {
    // A mount can be covered by another filesystem. Never interpret an
    // ordinary file with a familiar name as a kernel resource counter.
    struct statfs fs{};
    if (statfs(path.c_str(),&fs) ||
        (fs.f_type!=CGROUP_SUPER_MAGIC && fs.f_type!=CGROUP2_SUPER_MAGIC)) return {};
    std::ifstream file(path);
    if (!file) return {};
    std::string text,line;
    while (std::getline(file,line)) { text+=line; text+='\n'; }
    if (file.bad() || !file.eof()) return {};
    return text;
}

// CPU bandwidth is hierarchical on both v1 and v2. Ignore malformed or
// unlimited counters, but still inspect every visible ancestor.
std::optional<u64> cpu_quota(const CgroupReader& read,const Path& group,bool v2) {
    std::optional<u64> quota,period;
    if (v2) {
        if (auto text=read(group/"cpu.max")) {
            std::istringstream in(*text);
            std::string quota_text,period_text,extra;
            if (!(in>>quota_text>>period_text) || in>>extra) return {};
            quota=number(quota_text);
            period=number(period_text);
        }
    } else {
        quota=control_number(read,group/"cpu.cfs_quota_us");
        period=control_number(read,group/"cpu.cfs_period_us");
    }
    if (!quota || !period || !*quota || !*period) return {};
    return 1+(*quota-1)/(*period);
}
}

void clamp_cgroup_memory(std::istream& membership,std::istream& mounts,const CgroupReader& read,
                         u64 page,u64& total,u64& free) {
    auto member=controller_member(membership,"memory");
    if (!member || !page) return;
    Bounds bounds;
    std::map<Path,Charge> charges;
    visit_mounts(mounts,*member,"memory",[&](const Path& mount,const Path& group) {
        sample(bounds,charges,read,mount,group,Path(member->path),member->v2,page);
    });
    std::optional<u64> credit,leaf_used;
    if (const auto leaf=charges.find(Path(member->path));leaf!=charges.end() && leaf->second.used) {
        leaf_used=leaf->second.used;
        for (const auto& cache:bounds.caches)
            if (auto clean=cache.clean(*leaf_used)) Bounds::narrow(credit,*clean);
    }
    for (const auto& [path,charge]:charges) {
        if (!charge.limit || charge.excluded) continue;
        // A hierarchical parent must include the member's charge. A racy
        // smaller snapshot cannot support using the member's cache credit.
        const auto reclaim=leaf_used && charge.used && *charge.used>=*leaf_used ? credit.value_or(0) : 0;
        bounds.group(*charge.limit,charge.used,reclaim);
    }
    // v1 can reveal a tighter but invisible ancestor's capacity in stat.
    // Its siblings' current usage is unknown, so capacity alone cannot
    // justify a memory grant. If another mount exposed it, use that reading.
    if (bounds.hierarchy && (!bounds.limit || *bounds.hierarchy<*bounds.limit))
        bounds.group(*bounds.hierarchy,{});
    if (bounds.limit) total=std::min(total,*bounds.limit);
    if (bounds.headroom) free=std::min({free,total,*bounds.headroom});
}

void clamp_cgroup_memory(u64& total,u64& free) {
    std::ifstream membership("/proc/self/cgroup"),mounts("/proc/self/mountinfo");
    if (!membership || !mounts) return;
    const auto page=sysconf(_SC_PAGESIZE);
    if (page<=0) return;
    clamp_cgroup_memory(membership,mounts,read_control,static_cast<u64>(page),total,free);
}

void clamp_cgroup_cpu(std::istream& membership,std::istream& mounts,const CgroupReader& read,unsigned& cores) {
    const auto member=controller_member(membership,"cpu");
    if (!member) return;
    visit_mounts(mounts,*member,"cpu",[&](const Path& mount,const Path& group) {
        for (Path ancestor=group;;ancestor=ancestor.parent_path()) {
            if (const auto cap=cpu_quota(read,ancestor,member->v2))
                cores=static_cast<unsigned>(std::min<u64>(cores,*cap));
            if (ancestor==mount) break;
        }
    });
}

void clamp_cgroup_cpu(unsigned& cores) {
    std::ifstream membership("/proc/self/cgroup"),mounts("/proc/self/mountinfo");
    if (!membership || !mounts) return;
    clamp_cgroup_cpu(membership,mounts,read_control,cores);
}

}
#endif
