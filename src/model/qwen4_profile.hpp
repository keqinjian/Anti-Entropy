#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace ae {
struct Model;
struct Tensor;
}

namespace ae::qwen {

inline constexpr int vocab=248320, blocks=40, width=2048;

// The two existing execution layouts, independently of PLE storage.
enum class WeightProfile { uniform_q6, mixed_iq, unsupported };
enum class WeightCompatibility { compatible, unsupported, invalid };
enum class WeightRole { routed, ple, mtp, embedding, head, backbone, other };

struct WeightFact {
    // A non-owning view into the original Model. Keep that model alive and
    // unchanged while using the facts; no tensor payload is loaded.
    const Tensor* tensor=nullptr;
    WeightRole role=WeightRole::other;
    int layer=-1;
};

struct WeightIssue {
    std::string code,tensor,detail;
    WeightCompatibility compatibility=WeightCompatibility::invalid;
};

struct Qwen4WeightProfile {
    WeightProfile profile=WeightProfile::unsupported;
    // Recognized quantization schedule, independent of execution eligibility.
    std::string_view variant="custom";
    WeightCompatibility compatibility=WeightCompatibility::unsupported;
    std::string ple_type;
    bool qwen4_architecture=false;
    // Role names have meaning only for the target 41-layer metadata layout.
    bool qwen4_role_scope=false;
    // Only the geometry checks of this structural contract (plus the
    // binder-required routed orientations and PLE row width) are covered.
    bool geometry_valid=false;
    std::vector<WeightFact> facts;
    // Retain a bounded diagnostic sample, but count every issue. The first
    // issue matching final severity is always represented.
    static constexpr size_t max_issues=256;
    size_t issue_count=0;
    std::vector<WeightIssue> issues;

    // Checks the current legacy Qwen4 structural contract, not a promise
    // of full model loading, device availability, or inference correctness.
    bool supported() const { return compatibility==WeightCompatibility::compatible; }
};

// Inspect a Model whose container and shard metadata were already validated
// by read_model, without opening tensor payloads or initializing CUDA.
Qwen4WeightProfile inspect_weight_profile(const Model&);

} // namespace ae::qwen
