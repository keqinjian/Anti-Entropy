#pragma once

#include <cuda_runtime_api.h>
#include "codec/kv.hpp"
#include "model/vision_grid.hpp"

namespace ae::cuda {

// Qwen4 attention for a contiguous prefix without index pruning.
// q_gate: [16,2,256], Q overwritten with normalized rotated values.
// K/V caches: [capacity,2,256] each. The caller owns capacity and ordering.
// position points to the current device-side offset (0..capacity-1).
inline constexpr int qsa_dense_limit = 2048;

// Optional split attention workspace, shared across layers. Reserve
// min(n, qsa_split_rows) rows. A null pointer selects the serial FP32 sum.
inline constexpr int qsa_split_rows = 8;
inline constexpr int qsa_lane_rows = 16; // eight lanes, two verification rows each
inline constexpr int qsa_partial_floats = 16 * 16 * (256 + 2);

using qwen::RotaryGrid;

void qsa(float* q_gate, const float* raw_k, const float* raw_v,
         const float* qnorm, const float* knorm, float* keys, float* values,
         float* out, const int* position, cudaStream_t stream, float* partials = nullptr, RotaryGrid grid = {});

// Append n consecutive rows. Query j can read only through start+j.
// The caller guarantees 0 <= start < start+n <= qsa_dense_limit.
void qsa_batch(float* q_gate, const float* raw_k, const float* raw_v,
               const float* qnorm, const float* knorm, float* keys, float* values,
               float* out, int start, int n, cudaStream_t stream,
               float* partials = nullptr, const int* position = nullptr, RotaryGrid grid = {});

// Project the input into four index queries and one unrotated index key.
// Pools remain in logical order. Pages, when present, remap K/V in units of
// 64 positions. A null table addresses consecutive positions directly.
inline constexpr int qsa_page_tokens = 64;
inline constexpr int qsa_pool_width = 128;
inline constexpr int qsa_selected = qsa_dense_limit / 4;
inline constexpr int qsa_score_rows = 512;
struct QsaIndex {
    float* q;                 // [n, 4, 128], normalized and rotated in place
    const float* k;           // [n, 128]
    const float* qnorm;       // [128]
    const float* knorm;       // [128]
    float* pools;             // per layer [ceil(capacity / 4), 128]
    float* tail;              // per layer [3, 128], only position % 4 rows live
    float* scores;            // scratch [min(n,qsa_score_rows), ceil(capacity / 4)]
    int* selected;            // scratch [n, 512], logical pool IDs
    int capacity;
    const int* pages = nullptr;
    float* partials = nullptr;
    RotaryGrid grid{};
};

// Standalone selector for backends sharing the four-head QSA index, but
// using a different attention geometry. For each row with >512 complete
// pools it returns 512 IDs in time order. Always keep the incomplete tail.
void qsa_select(QsaIndex idx, int start, int n, cudaStream_t stream);
// Graph replay reads the live offset from the device and sizes the grid
// for the whole pool. A null cursor uses the host offset.
void qsa_select(QsaIndex idx, int start, int n, cudaStream_t stream, const int* position);

// Use from the first token when the sequence can exceed qsa_dense_limit.
// Non-null position is a device scalar overriding start for graph replay.
// Returns rows dispatched to interval screening, including any FP32 retries.
unsigned qsa_indexed(float* q_gate, const float* raw_k, const float* raw_v,
                     const float* qnorm, const float* knorm, float* keys, float* values,
                     float* out, QsaIndex idx, int start, int n, const int* position,
                     cudaStream_t stream);

// Each lane has a separate cursor, KV pool, page table and scratch row.
// q_gate, raw_k, raw_v and out retain a packed outer lane dimension.
struct QsaLane {
    float* keys;
    float* values;
    int position;
    QsaIndex index;
    const int* cursor = nullptr; // device position overrides host position on graph replay
    KvStorage storage = KvStorage::f32; // single-lane indexed K/V only, pages still address tokens
};

// This idle same-stream arena is separate from Q, output, KV and the index.
struct QsaPrefill {
    float* scratch = nullptr;
    size_t bytes = 0;
    bool late = false; // The caller permits compressed sparse prefill in this layer.
    bool fast = false; // Use half tiles without the residual planes.
};

// Only guarded Qwen4 requests may opt into mixed-precision sparse prefill.
unsigned qsa_indexed(float* q_gate, const float* raw_k, const float* raw_v,
                     const float* qnorm, const float* knorm, float* out,
                     const QsaLane& rows, int n, cudaStream_t stream, QsaPrefill prefill = {});

struct QsaLanes {
    QsaLane rows[8];
    int steps = 1;
};

// [n,steps] rows, up to qsa_lane_rows in total. Each lane owns contiguous index
// scratch and KV history. All lanes use the same indexing and split mode.
void qsa_lanes(float* q_gate, const float* raw_k, const float* raw_v,
               const float* qnorm, const float* knorm, float* out,
               const QsaLanes& lanes, int n, cudaStream_t stream);

// Non-output prompt tiles and teacher-forced MTP need K/V and grouped index keys only.
// Leave idx empty for dense contexts. No query or attention output is read.
void qsa_append(const float* raw_k, const float* raw_v, const float* knorm,
                float* keys, float* values, QsaIndex idx, int start, int n,
                cudaStream_t stream, KvStorage storage = KvStorage::f32);
void qsa_append_lanes(const float* raw_k, const float* raw_v, const float* knorm,
                      const QsaLanes&, int n, cudaStream_t stream);

} // namespace ae::cuda
