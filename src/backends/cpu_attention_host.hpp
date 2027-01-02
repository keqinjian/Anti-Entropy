#pragma once

#include "backends/cpu_attention.hpp"
#include "core/workers.hpp"
#include <stop_token>

namespace ae::cpu {

// Experimental opt-in choices. None changes the existing attention entry
// point or chooses a default execution policy. The scalar path accepts the
// reference geometries; shared paths support dim=256, KV=2 and Q=16 or 24.
// A tile never spans different KV heads. shared8 on 24/2 uses 8+4; shared12
// is admitted only for 24/2, where all twelve query heads share one KV head.
enum class GqaHostMode { scalar,shared4,shared8,shared12 };

struct GqaHostScratch {
    std::span<std::size_t> slots; // max visible tokens in a single row
    std::span<float> workers;    // gqa_host_scratch_floats(...)
};

struct GqaHostCancelled : std::runtime_error {
    GqaHostCancelled():std::runtime_error("host GQA cancelled") {}
};

// Can be queried without executing ISA-specific instructions. Unsupported
// explicit SIMD requests are refused; no implicit fallback or budget change.
bool gqa_host_available(GqaShape shape,GqaHostMode mode);

// Allocation bound: min(crew size, independent head tiles) * [visible for
// scalar, or tile*(visible+dim) floats for shared]. No kernel-owned buffers.
std::size_t gqa_host_scratch_floats(GqaShape shape,GqaHostMode mode,
                                    std::size_t max_visible,unsigned workers);

// Same shape, layout and scalar FMA ordering as gqa_attention (not CUDA or
// Flash strict bit equivalence). The caller owns all memory and the crew.
// Input ranges and crew must remain stable throughout the call; do not share
// writable ranges or the same crew with another active invocation. Writable
// ranges may not alias input, other output or scratch. Structural
// errors leave output untouched. Cancellation or arithmetic errors can
// leave partial output/scratch: discard that result. No worker remains
// active on return or throw; no mutable KV/position state is owned here.
void gqa_attention_host(GqaShape shape,GqaKv kv,std::span<const GqaRow> rows,
                        std::span<const float> q_gate,std::span<float> out,
                        GqaHostScratch scratch,Workers& workers,Crew crew,
                        GqaHostMode mode,std::stop_token stop={});

} // namespace ae::cpu
