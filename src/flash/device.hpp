#pragma once
#include "layers.hpp"
#include "core/workers.hpp"
#include <array>

namespace ae::flash::detail {

// Shared by the scalar route oracle and the CUDA sparse weight cache.
void select(float* logits,Pick* picks);

// Resident phase graphs can share IQ codes for a single RT proposal.
// The three-row tape remains specific to two-proposal plans.
inline bool packed_verification(const qwen::Plan& plan) {
    return plan.flash_packed_experts && plan.mtp==2;
}

struct PleProjections {
    std::vector<float> key,value;
};

#ifdef AE_CUDA
class Accelerator {
    struct Stage;
    codec::TransferMode handoff_;
    std::vector<std::unique_ptr<Stage>> stages_;
    std::array<Stage*,layers> owners_{};
public:
    static constexpr unsigned draft_tile=256;
    static void plan(const Container&,const Host&,const Limits&,qwen::Plan&,unsigned split,bool wave,
                     const Profile*,const DraftPack*,qwen::KvFormat);
    static bool owns(const Tensor&);
    static void place_experts(const Container&,qwen::Plan&,std::uint64_t ram,std::uint64_t pinned);

    Accelerator(const Container&,const qwen::Plan&,Workers&,const DraftPack*);
    ~Accelerator();
    void reset();
    // A partial first tile has live state only below completed, plus its residual.
    std::byte* checkpoint(std::byte* host,unsigned position,CheckpointOp,unsigned completed,unsigned last_row,CheckpointRows rows);
    // A strict tile returns its two projections for CPU gating. Only the
    // experimental fused path completes the entire PLE and returns true.
    bool ple(std::span<const std::uint8_t> packed,unsigned pos,unsigned n,PleProjections&,float* history,
             const float* kn,const float* qn,const float* cn,const float* conv);
    void project(const Tensor&,unsigned n,const float* x,float* y);
    // Returns the next layer. A resident single-token graph can finish the stage.
    unsigned layer(unsigned stage,unsigned i,unsigned pos,std::span<float> residual,
                   qwen::Completion&,Crew,unsigned split);
    bool same_architecture() const;
    void commit_mirror(unsigned position,qwen::Completion&,unsigned split=0,bool to_tail=false);
    std::vector<float> logits(unsigned n,int* greedy,std::span<RankedToken> ranked);
    // Pair main hidden rows with their following token embeddings. A
    // prompt batch stops after appending KV, a single step returns a token.
    DraftPick draft(unsigned pos,unsigned row,std::span<const float> embeddings,DraftStep);
    void start_pair(unsigned pos,bool three);
    bool can_draw() const;
    void pair_logits(TargetRows&,const Sampler&);
    void finish_pair(unsigned accepted);
    static constexpr unsigned preview_gate=14,preview_layers=21;
    void set_preview(bool enabled);
    bool can_preview() const;
    bool fits_survivor() const;
    void preview_front(unsigned pos,unsigned rows);
    void undo_front(unsigned pos,unsigned rows,unsigned accepted);
    static bool can_pair(const qwen::Plan&,unsigned capacity,unsigned prefill_rows);
    DuetUsage reserve_peer(unsigned capacity,unsigned prefill_rows,unsigned owner_rows);
    bool fits_visitor(unsigned rows,unsigned position=0) const;
    void interleave_prefill(unsigned stage,unsigned depth,const std::function<void()>& step,unsigned loan_rows=0);
    void save_primary(unsigned row);
    void select_peer(bool peer,bool restore=false);
    void select_lane(unsigned stage,bool peer,unsigned rows=1,unsigned pos=0,bool resume=false);
    void finish_lane(unsigned stage,unsigned accepted,unsigned split);
};
#else
struct Accelerator {};
#endif
} // namespace ae::flash::detail
