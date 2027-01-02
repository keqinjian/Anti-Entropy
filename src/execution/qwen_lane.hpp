#pragma once
#include "execution/qwen_plan.hpp"
#include <memory>

namespace ae::qwen::detail {

enum class Boundary { generation, document };

// One slot owns its recurrent state and shifted MTP pairs. A stage owns the
// ordering stream and the scratch token buffer, neither belongs to the slot.
struct StageLane {
    cuda::Buffer state,prefix,prior,parked;
    Context layout;
    cuda::Graph graph,verify[max_verify_rows],drafts[3][3]; // distance from max depth, committed pairs
    cuda::Graph device_only;
    std::unique_ptr<Mtp> mtp;
    uint64_t qsa_interval_rows=0;
    unsigned pending=0;
    struct Mark { size_t offset=0; unsigned pending=0; };
    Mark generation,document;

    StageLane(const Request& r,const Context& shape,float* shared,std::byte* scratch,bool interleave)
        : state(shape.bytes),prefix(r.prefix_cache?shape.recurrent_bytes+(shape.segment.drafts(r)?row_bytes:0):0),
          prior(shape.segment.drafts(r)?row_bytes*(1+draft_queue(r)):0),
          parked(interleave?r.window*row_bytes:0),layout(r,shape.segment,shape.packing,state.data(),shared,scratch) {}

    Mark& mark(Boundary kind) { return kind==Boundary::document ? document : generation; }

    void inherit(const StageLane& src,PrefixCopy copy,cudaStream_t s) {
        const int layers=layout.segment.end/4-layout.segment.begin/4;
        if (layout.recurrent_bytes)
            cuda::check(cudaMemcpyAsync(state.data(),src.state.data(),layout.recurrent_bytes,cudaMemcpyDeviceToDevice,s));
        copy.kv(layout.keys,src.layout.keys,layout.physical,2*layers,s);
        copy.pools(layout.pools,src.layout.pools,layout.pool_count,layers,s);
        if (mtp) {
            cuda::check(cudaMemcpyAsync(prior.data(),src.prior.data(),row_bytes,cudaMemcpyDeviceToDevice,s));
            mtp->inherit(*src.mtp,copy,layout.physical,s);
            pending=0;
        }
    }

    void copy_state(cuda::Buffer& slot,bool restore,cudaStream_t s,size_t offset=0) {
        if (!layout.recurrent_bytes) return;
        auto* live=state.data();
        auto* save=slot.data()+offset;
        cuda::check(cudaMemcpyAsync(restore?live:save,restore?save:live,layout.recurrent_bytes,cudaMemcpyDeviceToDevice,s));
    }

    // The exact-prompt slot owns only the last committed residual. Rolling
    // checkpoints also retain deferred MTP pairs and the partial index tail.
    void exact_prefix(bool restore,cudaStream_t s) {
        copy_state(prefix,restore,s);
        if (!mtp) return;
        copy_prior(prefix,{},restore,s);
        if (restore) mtp->restore(s,1);
        else mtp->checkpoint(s,1);
    }

    size_t checkpoint_bytes() const {
        return layout.recurrent_bytes+(mtp?(1+pending)*row_bytes+mtp->tail_bytes():0);
    }

    // A wide final prompt tile borrows the whole residual. Move its earlier
    // boundary out of the exact-prompt slot before generation reuses it.
    void seal_document(size_t capacity,cudaStream_t s) {
        const size_t bytes=layout.recurrent_bytes+(mtp?row_bytes:0);
        document={capacity-bytes-(mtp?mtp->tail_bytes():0),0};
        auto* dst=parked.data()+document.offset;
        if (bytes) cuda::check(cudaMemcpyAsync(dst,prefix.data(),bytes,cudaMemcpyDeviceToDevice,s));
        if (mtp) mtp->copy_saved_tail(dst+bytes,1,s);
    }

    void checkpoint(Boundary kind,size_t capacity,bool restore,cudaStream_t s) {
        auto& at=mark(kind);
        if (!restore) at={capacity-checkpoint_bytes(),pending};
        copy_state(parked,restore,s,at.offset);
        if (mtp) {
            auto* tail=copy_prior(parked,at,restore,s);
            mtp->copy_tail(tail,restore,s);
        }
    }

    // H[0..n-1] pair with the last n IDs. H[n] becomes the next prior.
    void flush(std::span<const int> history,int* tokens,cudaStream_t s) {
        const int n=int(pending);
        if (!n) return;
        auto* h=prior.data<float>();
        cuda::check(cudaMemcpyAsync(tokens,history.last(n).data(),n*sizeof(int),cudaMemcpyHostToDevice,s));
        mtp->consume(h,tokens,int(history.size())-n-1,n,s);
        cuda::check(cudaMemcpyAsync(h,h+n*8192,row_bytes,cudaMemcpyDeviceToDevice,s));
        pending=0;
    }

    // A native proposal already consumed the first shifted pair.
    void retain(const float* residual,unsigned n,cudaStream_t s) {
        cuda::check(cudaMemcpyAsync(prior.data(),residual,n*row_bytes,cudaMemcpyDeviceToDevice,s));
        pending=n-1;
    }

private:
    std::byte* copy_prior(cuda::Buffer& slot,Mark at,bool restore,cudaStream_t s) {
        if (restore) pending=at.pending;
        auto* saved=slot.data()+at.offset+layout.recurrent_bytes;
        auto* live=prior.data();
        const auto bytes=(1+at.pending)*row_bytes;
        cuda::check(cudaMemcpyAsync(restore?live:saved,restore?saved:live,bytes,cudaMemcpyDeviceToDevice,s));
        return saved+bytes;
    }
};

} // namespace ae::qwen::detail
