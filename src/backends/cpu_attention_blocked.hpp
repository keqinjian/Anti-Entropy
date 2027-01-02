#pragma once

#include "backends/cpu_attention_host.hpp"

namespace ae::cpu {

// A contiguous physical KV run in logical token order. The mask indicates
// which of the two neighboring query rows can see every token in this run.
// If separate logical tokens alias a slot they still appear separately.
struct GqaBlockRun {
    std::size_t slot,count;
    unsigned mask;
};
struct GqaBlockLayout {
    std::size_t runs,worker_floats;
};
struct GqaBlockScratch {
    std::span<GqaBlockRun> runs;
    std::span<float> workers;
};

// Explicit research path: same host FP32 FMA/softmax contract as the
// existing shared4/shared8 host AVX2 modes. Pair neighboring input
// rows, sharing each visible KV run while retaining independent score,
// peak, denominator and output per row. A single/odd row is also valid.
// No default execution policy or qwen_qsa runtime integration.
bool gqa_blocked_available(GqaShape shape,GqaHostMode mode);
GqaBlockLayout gqa_blocked_scratch(GqaShape shape,std::span<const GqaRow> rows,
                                  bool paged,GqaHostMode mode,unsigned workers);

// The caller prices the scratch against its resource grant. All writable
// ranges must be disjoint; all input data and the existing crew remain
// stable until return. Structural errors precede output writes. Arithmetic
// failures/cancellation may leave partial output; discard it. No worker
// and no mutable position or KV state remain owned by the operator.
void gqa_attention_blocked(GqaShape shape,GqaKv kv,std::span<const GqaRow> rows,
                           std::span<const float> q_gate,std::span<float> out,
                           GqaBlockScratch scratch,Workers& workers,Crew crew,
                           GqaHostMode mode,std::stop_token stop={});

namespace detail {
void gqa_blocked_avx2(GqaShape,GqaKv,std::span<const GqaBlockRun>,std::size_t first,
                       std::size_t heads,const float* const* q,float* const* out,
                       const std::size_t* lengths,std::span<float> scratch,
                       float scale,const std::stop_token&);
}
} // namespace ae::cpu
