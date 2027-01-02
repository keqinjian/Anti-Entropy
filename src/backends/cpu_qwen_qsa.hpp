#pragma once

#include "backends/cpu_attention_host.hpp"
#include "backends/cpu_qsa_index.hpp"

namespace ae::cpu {

// Qwen4 strict projected attention geometry, plain text, contiguous FP32 KV.
// Projection, output projection, HC mixing, scheduling and paging are outside
// this backend reference.
inline constexpr GqaShape qwen_qsa_shape{16,2,256};
inline constexpr std::size_t qwen_qsa_query=16*2*256;
inline constexpr std::size_t qwen_qsa_kv=2*256;
inline constexpr std::size_t qwen_qsa_output=16*256;
inline constexpr std::size_t qwen_qsa_live_tail=3*qsa_index_width;
inline constexpr std::size_t qwen_qsa_max_visible=qsa_index_selected*4+3;

struct QwenQsaState {
    // [capacity,2,256] each; index pools hold one 128-float row per
    // complete group and tail holds three raw 128-float rows. Dense-only
    // capacity <=2051 can omit both index spans and all index inputs/weights.
    std::span<float> keys,values;
    QsaHostIndex index;
    std::size_t position=0; // count of committed positions
};

struct QwenQsaWeights {
    std::span<const float> query_norm,key_norm;             // [256] each
    std::span<const float> index_query_norm,index_key_norm; // [128] each
};

struct QwenQsaInput {
    std::span<const float> q_gate,key,value,index_query,index_key;
    // Per row respectively [16,2,256], [2,256], [2,256], [4,128], [128].
};

struct QwenQsaScratch {
    std::span<float> query,tail; // one normalized query row (8192); private tail (384)
    std::span<int> selected;   // 512, if any sparse row
    std::span<QsaHostCandidate> candidates; // 512, if any sparse row
    GqaScratch attention; // scalar scores or caller-priced shared-head scratch
    GqaHostMode mode=GqaHostMode::scalar;
    Workers* workers=nullptr; // borrowed session workers for shared mode
    Crew crew{};
};

// Append at state.position; output [rows,16,256]. All input rows are immutable.
// Capacity inferred from KV extents. All writable spans must be mutually
// disjoint and not alias any read-only argument. Normally no allocation; only
// bounded per-row scratch. Explicit research replay allocates a bounded score bank. On failure: position, live tail and committed KV/index
// pools are unchanged. Output/scratch/uncommitted bank suffix may be dirty;
// caller must discard output from a failed call. Reset by setting position=0;
// stale unused slots are never read. Committed state must come from this
// reference (or a compatible import); referenced inputs/intermediates must be
// finite. Scalar FP32 reduction/math, not CUDA bit-exact. No page/vision input.
#ifdef AE_QWEN_OBSERVE
struct QsaSelectionProbe {
    void* context=nullptr;
    bool (*wanted)(void*,std::size_t)=nullptr;
    void (*capture)(void*,std::size_t,std::span<const int>,const QsaHostCutoff&)=nullptr;
    // One explicitly requested sparse row; no score or query copies otherwise.
    // Replay spans are borrowed only for the duration of the callback.
    bool (*replay_wanted)(void*,std::size_t)=nullptr;
    void (*replay)(void*,std::size_t,std::span<const float>,std::span<const float>,
                   std::span<const float>)=nullptr;
};
#endif
void qwen_qsa(QwenQsaState& state,QwenQsaInput in,QwenQsaWeights weights,
              std::span<float> out,QwenQsaScratch scratch
#ifdef AE_QWEN_OBSERVE
              ,QsaSelectionProbe probe={}
#endif
              );

} // namespace ae::cpu
