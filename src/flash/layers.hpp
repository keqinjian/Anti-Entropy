#pragma once

#include "runtime.hpp"
#include "experts.hpp"
#include "codec/kv.hpp"
#include <algorithm>
#include <array>
#include <cstddef>

namespace ae::flash::detail {
inline constexpr unsigned vocabulary=248320;

inline constexpr unsigned full_context=2048; // Native indexer keeps every position below this limit.

inline constexpr unsigned max_context=262144, max_gpu_rows=8192;

// Physical prefill projections: QKV + Z + O on recurrent layers, Q + K + V + O
// on every fourth layer. Exclude the indexer and recurrent alpha/beta controls.
inline void note_projections(qwen::Completion& stats,unsigned pos,unsigned n,unsigned first,unsigned end,
                             unsigned digits=0,unsigned block32=0,unsigned compensated=0) {
    if (pos>=stats.prompt_tokens) return;
    const unsigned total=3*(end-first)+end/4-first/4;
    stats.prefill_dense.q8_digits+=digits*n;
    stats.prefill_dense.q8_block32+=block32*n;
    stats.prefill_dense.f16x2+=compensated*n;
    stats.prefill_dense.fp32+=(total-digits-block32-compensated)*n;
}

inline constexpr unsigned pool_rows(unsigned context) {
    return context>full_context ? (context+3)/4 : 0;
}
// Count packed K/V in float-sized words. Index, recurrent and draft states stay FP32.
inline constexpr std::size_t history_floats(unsigned context,KvStorage storage=KvStorage::f32) {
    return 2*kv_extent(storage,context)+(pool_rows(context) ? (pool_rows(context)+3)*128 : 0);
}

inline bool trunk(const Tensor& t,unsigned context) {
    return t.name.find(".ffn_")==std::string::npos &&
           (context>full_context || t.name.find(".indexer.")==std::string::npos);
}
inline std::uint64_t host_bytes(const Tensor& t) { return t.bytes*(t.type=="F16" ? 2 : 1); }

struct DraftPack;

enum class DraftStep { consume, repair, first, estimate, follow, shadow };
struct DraftPick {
    int token=-1;
    float upper=-1; // A fixed-depth draft does not read a score.
    bool extend() const { return upper<0 || upper>=0.65f; }
};
qwen::Plan plan(const Model&,const Host&,const Limits&,const qwen::Request&,
                const Profile* = nullptr,const DraftPack* = nullptr);

enum class CheckpointOp { save,restore };
// KV rows [begin,end). Only the first part includes the non-indexed state.
struct CheckpointRows {
    unsigned begin=0,end=~0u;
    bool in_place=false;
    int stage=-1; // Snapshot one retiring pipeline stage, or all of them.
    bool mirrored=false;
    unsigned local_rows=0; // Width of the visitor while the owner stays on device.
};
struct PrefixMark { unsigned position=0; std::byte* data=nullptr; std::byte* next=nullptr; };

// A partial layer checkpoint owns its original tile even after a handoff
// releases all future prefix marks. Both execution loops use this schedule.
struct PrefillTiles {
    unsigned begin,end,step,tail,lead=0;

    constexpr PrefillTiles(unsigned from,unsigned total,unsigned window,unsigned resumed,
                           std::span<const PrefixMark> marks={})
        :begin(from),end(total),step(window),tail(total) {
        const auto cut=resumed ? resumed : (marks.empty() ? total : marks.back().position);
        const auto last=begin+(end-begin-1)/step*step;
        if (last<cut && cut<end) tail=cut;
    }
    // A 3:5 split primes a roughly 2x slower stage. The next handoff
    // lands on the original boundary, including every later checkpoint.
    constexpr void prime_rear() {
        if (!begin && end>step && step>=4096 && step%2048==0) lead=3*step/8;
    }
    constexpr unsigned count() const { return (tail-begin+step-1)/step+(tail<end)+(lead!=0); }
    constexpr unsigned start(unsigned tile) const {
        if (lead && tile) {
            if (tile==1) return lead;
            --tile;
        }
        return std::min(begin+tile*step,tail);
    }
    constexpr unsigned rows(unsigned pos) const {
        if (lead && pos<step) return pos ? step-pos : lead;
        return std::min(step,(pos<tail ? tail : end)-pos);
    }
};

std::size_t checkpoint_bytes(unsigned context,unsigned position,unsigned completed=layers,bool draft=false,
                             bool in_place=false,KvStorage storage=KvStorage::f32);
std::size_t checkpoint_bytes(const qwen::Plan&,unsigned position,unsigned completed=layers,bool in_place=false);
// (token cursor, completed layers). Earlier cuts only occur in the first tile.
using Pause=std::function<bool(unsigned,unsigned)>;
// False ends interleaving as soon as the other writer retires.
using Turn=std::function<bool()>;

// The sampler and both host rows belong to this request across a handoff.
// The first prefix also serves ordinary prefill and single-row decoding.
struct TargetRows {
    unsigned keep=0;
    Sampling draw{}; // Nonzero temperature selects full-support device sampling.
    std::array<RankedToken,3*(rank_limit+1)> candidates;
    std::vector<float> full;
    int winners[3];
    int third=-1;

    std::span<RankedToken> prefix(unsigned row) { return std::span(candidates).subspan(row*keep,keep); }
    std::span<const float> logits(unsigned row) const { return std::span(full).subspan(row*vocabulary,vocabulary); }
    int sample(unsigned row,Sampler&);
};

#ifdef AE_CUDA
// The outgoing activation and PLE undo cells stay with their own request
// until the other GPU finishes the corresponding target verification.
struct DuetStep {
    unsigned lane=0,rows=0,split=0;
    bool guest=false;
    std::span<const int> ids;
    qwen::Completion* stats=nullptr;
    Sampler* sampler=nullptr;
    TargetRows targets;
    std::vector<float> residual,undo;
    unsigned position() const { return unsigned(ids.size())-rows; }
};
#endif

class Backbone {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    Backbone(const Model&,unsigned cores,const qwen::Plan&,const DraftPack* = nullptr);
    ~Backbone();

    void reset();
    DraftPick draft(int token,bool estimate);
    int draft_follow(int proposal,float* upper=nullptr);
#ifdef AE_CUDA
    void set_preview(bool enabled,float floor=.4f);
    bool preview_survivor(DuetStep&,unsigned capacity);
    std::array<DraftPick,2> preview_drafts(int token) const;
    void discard_preview();
    bool can_draw() const;
    DuetUsage reserve_peer(unsigned capacity,unsigned prefill_rows,unsigned owner_rows);
    void resume_front(unsigned depth,unsigned loan_rows=0,const std::function<void()>& insert={});
    void save_primary(unsigned position);
    void bind_peer(bool guest=true);
    void set_split(DuetStep&,unsigned position,unsigned split);
    bool fits_visitor(unsigned rows,unsigned position=0) const;
    void select_peer(bool peer,unsigned restore=0);
    void duet_wave(DuetStep* front,DuetStep* tail,const std::function<void(int,int)>& consume);
    // Consume the sampled input and its proposal. A rejected proposal
    // leaves a negative bonus and consumes exactly one target draw.
    std::pair<int,int> verify(std::span<const int> both,qwen::Completion&,const qwen::Callbacks&,
                              TargetRows&,Sampler&,Profile*,float preview_score=0,bool promoted=false);
    std::byte* checkpoint(std::byte* host,unsigned position,CheckpointOp,unsigned completed=layers,CheckpointRows rows={});
#endif
    std::vector<float> prefill(std::span<const int> ids,unsigned window,qwen::Completion&,
                               const qwen::Callbacks&,Profile* = nullptr,const Pause& pause = {},
                               std::span<RankedToken> ranked={},std::span<PrefixMark> marks={},
                               const Turn* between=nullptr,unsigned tail_cut=0);

    // history ends at the last input in this chunk. Only its final n entries
    // are new. CUDA may return the winner or top scores instead of a full row.
    std::vector<float> forward(std::span<const int> history, unsigned n, bool logits,
                               qwen::Completion&, const qwen::Callbacks&,Profile* = nullptr,
                               const Pause& pause = {},int* greedy=nullptr,std::span<RankedToken> ranked={},
                               const Turn* between=nullptr);
};
} // namespace ae::flash::detail
