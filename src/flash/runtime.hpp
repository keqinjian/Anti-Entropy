#pragma once

#include "execution/qwen.hpp"
#include <algorithm>
#include <array>
#include <string_view>

namespace ae { struct Duet; }

namespace ae::flash {
bool matches(const Model&);

using Profile=StageProfile;
inline constexpr unsigned rt_context_limit=262144;
// Placement budget. Appends within this window can use smaller physical tiles.
inline constexpr unsigned iq_min_rows=512;

// Device capability is preliminary. Placement can narrow the requested
// window or leave the IQ bank unpacked, so check the actual plan as well.
inline bool iq_devices(const Host& h,const Limits& l) {
    bool fast=false;
    for (int id:l.gpus) {
        const auto gpu=std::ranges::find(h.devices,id,&Device::ordinal);
        if (gpu==h.devices.end() || gpu->sm<70) return false;
        fast|=gpu->sm>=80;
    }
    return fast;
}
inline bool iq_placement(const qwen::Plan& p) {
    return p.flash_packed_experts && p.window>=iq_min_rows;
}

// One full-layer prefix in an otherwise empty host checkpoint buffer.
struct CheckpointCapacity {
    std::uint64_t full_bytes;
    unsigned tokens;
};
CheckpointCapacity checkpoint_capacity(const qwen::Plan&);

// Empty-service upper bounds. Each pair must also fit its actual prefill
// shape and share the checkpoint budget with any parked conversation.
struct DuetPlan {
    std::uint64_t host_bytes=0;
    unsigned peer_tokens=0,peer_prompt=0;
    std::string_view reason{};
};
#ifdef AE_CUDA
struct DuetUsage {
    unsigned capacity=0;
    std::array<std::size_t,2> state_bytes{},free_scratch{};
    std::size_t host_reserve=0;
};
DuetPlan duet_plan(const qwen::Plan&,unsigned cores,std::uint64_t available);
#endif

// Serial requests share weights, tokenizer and hot expert slots. Opt into
// prefix_cache to reuse one principal's exact committed history on append.
// The model must outlive the runtime. The first constructor loads lazily
// and accepts smaller prefill windows within the same stage allocation.
// flash_checkpoint_bytes optionally parks one displaced prefix in RAM.
// With graph execution, spare bytes hold rewind points in the live KV.
// flash_turn_cache keeps late boundaries for edited or re-tokenized turns.
class Runtime {
    struct Impl;
    std::unique_ptr<Impl> impl_;
#ifdef AE_CUDA
    struct Lead;
    std::array<qwen::Completion,2> pair(std::array<const qwen::Request*,2>,
                                      std::array<const qwen::Callbacks*,2>,DuetUsage*,Lead*);
#endif
public:
    Runtime(const Model&,const Host&,const Limits&,const Profile* prior = nullptr);
    // The common Engine fixes placement at construction and loads eagerly.
    // A prior cold prefill can guide a new placement on the same devices.
    // cpu_int8 is a load-time opt-in here; a later request cannot enable it.
    // Lazy runtimes can change cpu_int8 between requests, discarding old state.
    Runtime(const Model&,const Host&,const Limits&,const qwen::Request&,const qwen::Callbacks&,
            const Profile* prior = nullptr);
    ~Runtime();
    void clear_history(); // Discard both the live and parked prefixes.
    std::size_t input_tokens(const qwen::Request&) const;
    // An eager CUDA runtime can yield at a first-stage layer, a drained
    // window or a decode boundary. One worker owns the backbone at a time.
    // With a draft, on_sample traces single steps by default. trace_pairs
    // reports committed verification rows in emission order.
    qwen::Completion run(const qwen::Request&,const qwen::Callbacks& = {},Profile* = nullptr,
                         bool trace_pairs=false,const Duet* = nullptr);
#ifdef AE_CUDA
    // Dedicated, cold two-request run. The same caller owns both callbacks.
    // Neither request publishes reusable history on this experimental path.
    std::array<qwen::Completion,2> run_duet(const std::array<qwen::Request,2>&,
                                          const std::array<qwen::Callbacks,2>& = {},DuetUsage* = nullptr);
#endif
};

qwen::Completion generate(const Model&, const Host&, const Limits&, const qwen::Request&,
                          const qwen::Callbacks& = {});
} // namespace ae::flash
