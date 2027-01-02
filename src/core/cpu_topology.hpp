#pragma once

#include <algorithm>
#include <charconv>
#include <istream>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ae::detail {
using CoreId=std::pair<int,int>; // socket, core
struct LogicalCpu {
    int id;
    std::optional<CoreId> core;
};

// Linux topology uses negative IDs as an unknown marker, not a socket/core.
inline bool known_core(const std::optional<CoreId>& core) {
    return core && core->first>=0 && core->second>=0;
}

inline std::string_view topology_trim(std::string_view text) {
    const auto first=text.find_first_not_of(" \t\r");
    if (first==text.npos) return {};
    return text.substr(first,text.find_last_not_of(" \t\r")-first+1);
}

inline std::optional<int> topology_id(std::string_view text) {
    text=topology_trim(text);
    if (text.empty()) return {};
    int id;
    const auto [end,ec]=std::from_chars(text.data(),text.data()+text.size(),id);
    if (ec!=std::errc{} || end!=text.data()+text.size() || id<0) return {};
    return id;
}

// A container may expose /proc/cpuinfo but not sysfs. Use only explicit,
// per-logical-CPU topology records; aggregate cpu cores/siblings counts do
// not identify which siblings are visible inside the process affinity mask.
inline std::map<int,CoreId> cpuinfo_topology(std::istream& in) {
    std::map<int,CoreId> result;
    std::set<int> seen;
    std::optional<int> processor,socket,core;
    bool invalid=false;
    const auto finish=[&] {
        if (processor) {
            if (!seen.insert(*processor).second) result.erase(*processor);
            else if (!invalid && socket && core) result.emplace(*processor,CoreId{*socket,*core});
        }
        processor=socket=core=std::nullopt;
        invalid=false;
    };
    for (std::string line;std::getline(in,line);) {
        if (topology_trim(line).empty()) { finish(); continue; }
        const auto sep=line.find(':');
        if (sep==line.npos) continue;
        const auto field=topology_trim(std::string_view(line).substr(0,sep));
        auto* value=field=="processor" ? &processor : field=="physical id" ? &socket : field=="core id" ? &core : nullptr;
        if (!value) continue;
        const auto parsed=topology_id(std::string_view(line).substr(sep+1));
        if (*value || !parsed) invalid=true;
        else *value=parsed;
    }
    finish();
    if (in.bad() || !in.eof()) return {};
    return result;
}

inline std::vector<int> physical_cpu_ids(std::span<const LogicalCpu> visible,std::istream& cpuinfo) {
    auto fallback=std::ranges::any_of(visible,[](const auto& cpu){return !known_core(cpu.core);})
        ? cpuinfo_topology(cpuinfo) : std::map<int,CoreId>{};
    // Do not mix identifiers if the readable records disagree. sysfs stays
    // authoritative; unconfirmed IDs keep the original best-effort fallback.
    for (const auto& cpu:visible) {
        const auto found=fallback.find(cpu.id);
        if (known_core(cpu.core) && found!=fallback.end() && *cpu.core!=found->second) {
            fallback.clear();
            break;
        }
    }
    std::set<CoreId> used;
    std::vector<int> cores;
    for (const auto& cpu:visible) {
        auto identity=known_core(cpu.core) ? cpu.core : std::nullopt;
        if (!identity) {
            const auto found=fallback.find(cpu.id);
            if (found!=fallback.end()) identity=found->second;
        }
        // When neither kernel interface confirms topology, keep the legacy
        // logical-ID fallback. This estimates usable logical slots, not
        // independently confirmed physical cores; negative sentinel pairs
        // must never stand for shared physical identity.
        if (!identity || used.insert(*identity).second) cores.push_back(cpu.id);
    }
    return cores;
}
} // namespace ae::detail
