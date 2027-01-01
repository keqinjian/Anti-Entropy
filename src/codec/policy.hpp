#pragma once
#include <stdexcept>
#include <string_view>

namespace ae {
// Independent ablations. Observe retains the original execution plan.
enum class CodecPolicy { baseline, observe, representation, residency, joint, phase, phase_fused, elastic, mapped, adaptive };

constexpr bool mapped_policy(CodecPolicy p) {
    return p==CodecPolicy::mapped || p==CodecPolicy::adaptive;
}

constexpr bool phase_policy(CodecPolicy p) {
    return p==CodecPolicy::phase || p==CodecPolicy::phase_fused || p==CodecPolicy::elastic || mapped_policy(p);
}

constexpr const char* codec_policy_name(CodecPolicy policy) {
    switch (policy) {
        case CodecPolicy::baseline: return "baseline";
        case CodecPolicy::observe: return "observe";
        case CodecPolicy::representation: return "representation";
        case CodecPolicy::residency: return "residency";
        case CodecPolicy::joint: return "joint";
        case CodecPolicy::phase: return "phase";
        case CodecPolicy::phase_fused: return "phase-fused";
        case CodecPolicy::elastic: return "elastic";
        case CodecPolicy::mapped: return "mapped";
        case CodecPolicy::adaptive: return "adaptive";
    }
    return "unknown";
}

inline CodecPolicy parse_codec_policy(std::string_view name) {
    for (auto mode:{CodecPolicy::baseline,CodecPolicy::observe,CodecPolicy::representation,
                    CodecPolicy::residency,CodecPolicy::joint,CodecPolicy::phase,CodecPolicy::phase_fused,CodecPolicy::elastic,
                    CodecPolicy::mapped,CodecPolicy::adaptive})
        if (name==codec_policy_name(mode)) return mode;
    throw std::invalid_argument("expected codec policy baseline, observe, representation, residency, joint, phase, phase-fused, elastic, mapped or adaptive");
}

// Chosen at model load, never inferred from a speed objective. flash_iq is
// the resolved Flash boost recipe, not an additional manual CLI mode.
enum class MatmulMode { strict, compensated, fast, compensated4, tail3, staged, cascade, progressive, guarded, tiled,
                        flash_iq };

// Pascal has no Tensor Cores. The compatibility path only admits the
// existing strict recipe; layout and residency remain separate policies.
constexpr bool supports_matmul_mode(int sm,MatmulMode mode) {
    return (sm!=60 && sm!=61) || mode==MatmulMode::strict;
}

constexpr bool guarded_prefill(MatmulMode m) {
    return m==MatmulMode::guarded || m==MatmulMode::tiled;
}

constexpr const char* matmul_name(MatmulMode mode) {
    switch (mode) {
        case MatmulMode::strict: return "strict";
        case MatmulMode::compensated: return "compensated";
        case MatmulMode::compensated4: return "compensated4";
        case MatmulMode::tail3: return "mixed3-tail";
        case MatmulMode::staged: return "staged";
        case MatmulMode::cascade: return "cascade";
        case MatmulMode::progressive: return "progressive";
        case MatmulMode::guarded: return "guarded";
        case MatmulMode::tiled: return "tiled";
        case MatmulMode::fast: return "fast";
        case MatmulMode::flash_iq: return "flash-iq";
    }
    return "unknown";
}

inline MatmulMode parse_matmul(std::string_view name) {
    for (auto mode:{MatmulMode::strict,MatmulMode::compensated,MatmulMode::compensated4,
                    MatmulMode::tail3,MatmulMode::staged,MatmulMode::cascade,
                    MatmulMode::progressive,MatmulMode::guarded,MatmulMode::tiled,MatmulMode::fast})
        if (name==matmul_name(mode)) return mode;
    throw std::invalid_argument("expected matrix mode strict, compensated, compensated4, mixed3-tail, staged, cascade, progressive, guarded, tiled or fast");
}
}
