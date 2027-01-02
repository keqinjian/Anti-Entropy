#pragma once

#include "backends/qsa.cuh"
#include "execution/qwen_workspace.hpp"

namespace ae::qwen {

// Qwen4 native next-token head. Cell i pairs backbone residual H[i] (before
// output_hc) with token[i+1] and predicts token[i+2]. All arrays are on-device.
class Mtp {
    static constexpr unsigned window = 256;
    unsigned context_;
    cuda::Buffer weights_, scratch_, cache_;
    Workspace w_;
    Matrix input_;
    Vocabulary output_;
    Matrix eh_;
    Mixer head_, packed_attn_;
    Layer layer_;
    const float *hnorm_, *enorm_;
    float *keys_, *values_, *saved_tail_;
    cuda::QsaIndex index_{};

    void bind_cache(const float* norm,KvView);
    void project(const float* prior, const int* ids, int token, int n, cudaStream_t, Workspace* retired=nullptr);
    void experts(Workspace&,cudaStream_t,int n=1);
    const float* predict(int pos, const int* cursor, cudaStream_t, const float* guide, int row=0);
    // Solo proposals and short appends use the front of the residual slab.
    // A prompt append may use it all, so only carry bias across draft turns.
    float* bias() const {
        static_assert(window/2>=max_verify_rows+2);
        return w_.residual+(window/2-2)*8192;
    }

public:
    // Extra device storage. Input embedding and vocabulary projection are borrowed.
    static uint64_t weight_bytes(const Model&);
    static uint64_t workspace_bytes(unsigned ctx,unsigned lanes=1,bool pooled=false);
    // One execution stream. Borrow the leader's weights and temporary storage
    // while retaining independent mutable K/V, pools and rollback cursors.
    struct Share {};
    Mtp(const Mtp& leader,Share,KvView={});
    Mtp(const Model&, Matrix input, Vocabulary output, unsigned ctx,KvView={});

    void inherit(const Mtp&,PrefixCopy,size_t physical,cudaStream_t);

    // Teacher forcing over [n,8192] residuals and [n] shifted token IDs.
    // Non-output prompt tiles may supply the input to the final block.
    // Appends history without computing attention outputs, experts or logits.
    void consume(const float* prior, const int* next_ids, int start, int n, cudaStream_t, Workspace* retired=nullptr);
    // For a second speculative token, prior may be hidden() from the first step.
    void step(const float* prior, int token, int pos, cudaStream_t);
    // Project queued teacher-forcing pairs and the new pair together. Only
    // the latter needs a query. Return its hidden row for the next guess.
    const float* propose(const float* prior, const int* ids, const int* positions,
                         cudaStream_t, const float* guide, int queued);
    // [current pairs, accepted pairs waiting for teacher forcing]. Project
    // all of them together, append queued history before querying the KV,
    // and execute experts plus the vocabulary head only for current pairs.
    struct Pending { Mtp* lane; int position; };
    struct Backlog {
        std::span<const Pending> older,recent;
        bool checkpoint=false;
    };
    static const float* propose_lanes(std::span<Mtp*> lanes, const float* prior, const int* ids,
                                      const int* positions, Backlog pending,
                                      float* logits, cudaStream_t, cuda::DraftGuides);
    const float* hidden() const { return w_.residual; }
    const float* logits() const { return w_.logits; }

    void clear_bias(cudaStream_t);
    void adjust_forecast(int row,cudaStream_t);
    void observe_target(const float* target,cudaStream_t);

    // Only partial index pools need a snapshot. Rewind K/V and completed pools
    // by overwriting from the saved cursor. Neither call copies the residual.
    static constexpr size_t tail_width=3*cuda::qsa_pool_width;
    size_t tail_bytes() const;
    void copy_tail(void* storage,bool restore,cudaStream_t);
    void copy_saved_tail(void* storage,int slot,cudaStream_t);
    void checkpoint(cudaStream_t,int slot=0);
    void restore(cudaStream_t,int slot=0);
};
}
