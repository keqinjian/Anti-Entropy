#pragma once
#include "codec/policy.hpp"
#include "core/resources.hpp"
#include <array>
#include <optional>
#include <span>

namespace ae::planner {
inline constexpr unsigned max_qwen_stages=4;

// Arithmetic eligibility only. A plan still needs compatible weights,
// memory, context, lane count and kernels in the current build.
enum class FlashRole { none, peer, primary };
struct FlashRtPeers {
    int automatic=0, fixed_phase=0;
};

constexpr FlashRtPeers flash_rt_peers(int primary,bool packed_pairs) {
    return primary==89 ? FlashRtPeers{89,packed_pairs ? 70 : 0} : FlashRtPeers{};
}

// Narrow batched Q8 projections benefit from channel stripes on SM120.
// Ampere uses a different register tile for the same rows.
constexpr bool striped_verify(int sm) { return sm==120; }

struct MatrixCaps {
    std::optional<MatmulMode> qwen_boost;
    FlashRole flash_boost=FlashRole::none;
    // A same-SM helper and, optionally, a phase-only prefix helper.
    std::array<int,2> helpers{};

    constexpr bool accepts_helper(int sm,bool phased) const {
        return sm>0 && (sm==helpers[0] || (phased && sm==helpers[1]));
    }
};

constexpr MatrixCaps matrix_caps(int sm) {
    if (sm<70) return {};
    if (sm<80) return {sm==70 ? MatmulMode::guarded : MatmulMode::staged,FlashRole::peer};
    return {MatmulMode::guarded,FlashRole::primary,{sm,sm==89 ? 70 : 0}};
}

inline std::optional<MatmulMode> qwen_boost(const Host& host,std::span<const int> gpus,bool helper) {
    if (gpus.empty() || gpus.size()>(helper ? max_qwen_stages : 2)) return {};
    const auto* first=host.device(gpus.front());
    if (!first || (helper && gpus.size()<2)) return {};
    const auto primary=matrix_caps(first->sm);
    if (!primary.qwen_boost) return {};
    auto mode=helper ? MatmulMode::staged : *primary.qwen_boost;
    for (int id:gpus.subspan(1)) {
        const auto* d=host.device(id);
        if (!d) return {};
        if (helper) {
            if (!primary.accepts_helper(d->sm,true)) return {};
        } else {
            const auto peer=matrix_caps(d->sm).qwen_boost;
            if (!peer) return {};
            if (*peer==MatmulMode::guarded) mode=*peer;
        }
    }
    return mode;
}
} // namespace ae::planner
