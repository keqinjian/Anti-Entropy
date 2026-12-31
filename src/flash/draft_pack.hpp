#pragma once

#include "experts.hpp"
#include "model/container.hpp"
#include <array>

namespace ae::flash::detail {

struct DraftExperts {
    std::filesystem::path path;
    std::string type;
    static constexpr unsigned count=flash::experts;
    std::uint64_t stride=0; // bytes per expert

    // Each expert is contiguous. The three ranges are absolute file offsets.
    std::array<Tensor,3> operator[](unsigned id) const; // gate, up, down
};

struct DraftPack {
    Container dense; // [cols, rows]. F32 norm weights already include the Gemma +1.
    DraftExperts experts;
    std::vector<int> vocab; // subhead row -> original token ID. Empty selects the full head.

    // Read only the indices and optional vocabulary. The two weight files stay on disk.
    explicit DraftPack(const std::filesystem::path& dir);
};

} // namespace ae::flash::detail
