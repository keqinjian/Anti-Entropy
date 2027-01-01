#pragma once

#include "device.hpp"
#include "draft_pack.hpp"

#include <chrono>
#include <mutex>
#include <optional>

namespace ae::flash {
using Clock=std::chrono::steady_clock;
inline double elapsed(Clock::time_point from) {
    return std::chrono::duration<double,std::milli>(Clock::now()-from).count();
}

// Keep cold prompt boundaries identical whether the second writer arrives
// during prefill, during generation or after the first writer has finished.
inline unsigned cold_window(const qwen::Plan& p,unsigned rows,unsigned output) {
    auto step=p.window;
    if (p.flash_prefill_split) {
        while (step>=4096 && step%512==0 && rows<step*3) step/=2;
        return step;
    }
#ifdef AE_CUDA
    // Without a replica the full tile leaves no room for a second sequence.
    // Try the widest usable tile down to the PLE read-ahead threshold. A
    // longer document that cannot pair keeps the full allocation for itself.
    constexpr unsigned reader_rows=1024;
    if (p.mtp && p.flash_checkpoint_bytes && p.prefill_buffer_bytes && output>=2)
        for (;step>=reader_rows && step%512==0;step/=2)
            if (detail::Accelerator::can_pair(p,rows+output,std::min(rows,step))) return step;
#endif
    return p.window;
}

// A turn mark changes the projection shape of the last tile. A visiting
// stream must use the same shape even when it cannot keep the mark itself.
inline unsigned turn_tail(const qwen::Plan& p,unsigned fresh,unsigned step) {
    constexpr unsigned panel=256;
    const auto tail=fresh%step;
    return p.flash_turn_cache && fresh>=1032 && tail>=panel+32 ? (tail-32)/panel*panel : 0u;
}

// CPU INT8 changes the recurrence inputs, so even the same allocation and
// prefix owner cannot reuse cached state across this precision boundary.
inline bool reusable_layout(const qwen::Plan& layout,const qwen::Plan& next,unsigned reserved_window) {
    return layout.mtp==next.mtp && layout.context==next.context &&
        layout.sgemm==next.sgemm && layout.matmul==next.matmul && layout.prefix_cache==next.prefix_cache &&
        layout.flash_prefill_split==next.flash_prefill_split && layout.goal==next.goal &&
        layout.ple_cache_bytes==next.ple_cache_bytes &&
        layout.kv_half_layers==next.kv_half_layers && layout.kv_i8_layers==next.kv_i8_layers &&
        layout.kv_prefix8==next.kv_prefix8 && layout.kv_prefix16==next.kv_prefix16 &&
        layout.graph==next.graph && layout.cpu_int8==next.cpu_int8 &&
        layout.codec_policy==next.codec_policy && layout.handoff==next.handoff &&
        layout.flash_parallel_decode==next.flash_parallel_decode &&
        layout.flash_turn_cache==next.flash_turn_cache && layout.flash_ahead==next.flash_ahead &&
        layout.cpu_gate_slots==next.cpu_gate_slots && layout.cpu_gate_workers==next.cpu_gate_workers &&
        (reserved_window==next.window || (layout.prefix_cache && next.window<reserved_window)) &&
        bool(layout.prefill_buffer_bytes)==bool(next.prefill_buffer_bytes) &&
        std::ranges::equal(layout.stages,next.stages,{},&qwen::StageInfo::end,&qwen::StageInfo::end);
}

struct Runtime::Impl {
    const Model& model;
    Host host;
    Limits limits;
    qwen::Plan layout{};
    unsigned reserved_window=0;
    qwen::PleSource ple_source=qwen::PleSource::automatic;
    std::uint64_t checkpoint_limit=0;
    std::optional<Profile> prior;
    bool fixed=false,cpu_sampling=false;
    // Token counting may arrive alongside inference. Bound transient BPE
    // workspace to one reader without serializing any device work.
    std::mutex encode_mutex;
    std::unique_ptr<qwen::Tokenizer> tokenizer_;
    std::filesystem::path draft_path;
    std::unique_ptr<detail::DraftPack> draft;
    std::unique_ptr<detail::Backbone> backbone;
    std::string principal;
    std::vector<int> history;

    // Each snapshot occupies one end of the same bounded allocation.
    // A suspended request is private even from a matching principal.
    struct Snapshot {
        std::size_t offset=0,bytes=0;
        unsigned position=0,completed=layers,saved_rows=0,local_rows=0;
    };
    std::unique_ptr<std::byte[]> buffer;
    std::string parked_owner;
    Snapshot parked,suspended;
    std::vector<detail::PrefixMark> marks;
    // One early and one rolling reply cut, valid only until the next request.
    std::array<detail::PrefixMark,2> reply_marks{};
    void clear_marks() { marks.clear(); reply_marks={}; }

    Impl(const Model& m,const Host& h,const Limits& l):model(m),host(h),limits(l) {}

    void configure(const qwen::Request& r,const qwen::Callbacks& cb);
#ifdef AE_CUDA
    std::size_t snapshot_bytes(unsigned pos,unsigned depth=layers) const {
        return detail::checkpoint_bytes(layout,pos,depth);
    }
    void transfer(detail::Backbone& run,Snapshot snapshot,detail::CheckpointOp op,unsigned begin=0) {
        auto* at=buffer.get()+snapshot.offset+snapshot.position*sizeof(int);
        run.checkpoint(at,snapshot.position,op,snapshot.completed,
                       {.begin=begin,.end=snapshot.saved_rows,.local_rows=snapshot.local_rows});
    }
    std::span<detail::PrefixMark> prepare_marks(unsigned cached,unsigned total,unsigned step);
    std::size_t mark_stride() const {
        // Three is the largest unfinished QSA group. Complete KV rows stay live.
        return detail::checkpoint_bytes(layout,3,layers,true);
    }
    std::byte* mark_slot(std::size_t index,std::size_t stride) const {
        return buffer.get()+(parked.offset ? 0 : parked.bytes)+index*stride;
    }
    bool mark_reply(detail::Backbone& run,unsigned position,qwen::Completion& stats);
    Snapshot save(detail::Backbone& run,std::span<const int> ids,unsigned depth,const Snapshot& keep,
                  unsigned prefix=~0u,unsigned local_rows=0);
    static unsigned rounded_rows(unsigned end) { return (end+1023u)/1024*1024; }
    bool matches_parked(std::string_view user,std::span<const int> ids) const;
    void protect(detail::Backbone& run,unsigned end);
    bool can_park(Snapshot keep) const {
        return !history.empty() && snapshot_bytes(unsigned(history.size()))<=layout.flash_checkpoint_bytes-keep.bytes;
    }
    bool park(detail::Backbone& run,Snapshot keep,unsigned end=0);
    bool fits(unsigned pos,unsigned depth) const {
        return snapshot_bytes(pos,depth)<=layout.flash_checkpoint_bytes-suspended.bytes;
    }
    void handoff(std::unique_ptr<detail::Backbone>& active,std::span<const int> ids,unsigned depth,
                 const qwen::Callbacks& cb,qwen::Completion& stats,const detail::Pause& offer={},
                 unsigned visitor_rows=0);
#endif
    unsigned resume(detail::Backbone& run,std::string_view user,std::span<const int> ids,unsigned end,
                    qwen::Completion& stats);
    std::vector<int> encode(const qwen::Request& request);
};

#ifdef AE_CUDA
struct Runtime::Lead {
    const Duet& dispatch;
    std::unique_ptr<detail::Backbone>& backbone;
    qwen::Completion& stats;
    std::vector<int>& ids;
    Sampler& sampler;
    detail::TargetRows& targets;
    qwen::Request& guest;
    Clock::time_point first;
    int token;
    unsigned depth=0; // Nonzero while the owner's first tile is still on the front card.
    bool claimed=false;
};
#endif
} // namespace ae::flash
