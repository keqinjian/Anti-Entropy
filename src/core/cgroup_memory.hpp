#pragma once

#ifdef __linux__
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <optional>
#include <string>

namespace ae::detail {
using CgroupReader=std::function<std::optional<std::string>(const std::filesystem::path&)>;

// Pure discovery/accounting boundary: the mount and membership records are
// from the same namespace. Only visible, matching cgroup paths are sampled.
void clamp_cgroup_memory(std::istream& membership,std::istream& mounts,const CgroupReader& read,
                         std::uint64_t page_size,std::uint64_t& total,std::uint64_t& free);
void clamp_cgroup_memory(std::uint64_t& total,std::uint64_t& free);
}
#endif
