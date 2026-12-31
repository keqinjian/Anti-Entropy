#pragma once
#include "codec/policy.hpp"
#include <cstdint>
#include <vector>

namespace ae {
enum class Goal { balanced, decode, prefill, ttft, throughput };
struct StageInfo {
    int device, begin, end;
    std::uint64_t bytes;
    unsigned slots;
    bool graph, shared_branch=false;
    unsigned decode_extra_slots=0, kv_loan_slots=0;
    unsigned host_slots=0,pinned_slots=0; // Host capacity and its direct DMA subset, per layer.
    std::uint64_t cold_bytes=0; // Packed routed weights outside this stage's prefill capacity.
    bool iq_prefill=false; // Stage-local matrix capability after placement.
    std::uint64_t host_cache_bytes=0; // Optional second level for file-backed banks.
    unsigned sm=0; // CUDA compute capability for the live stage, if known.
};

// One request, measured at existing stage fences. Stages overlap in the
// pipeline, so summing their wall times does not give the request latency.
struct StageProfile {
    struct Interval {
        unsigned rows=0;
        std::uint64_t expert_bytes=0;
        double us=0;
    };
    struct Stage {
        StageInfo layout;
        Interval first, repeat, decode;
    };
    unsigned context=0,window=0,prompt=0;
    bool sgemm=false;
    std::vector<Stage> stages;
    MatmulMode matmul=MatmulMode::strict;
};
} // namespace ae
