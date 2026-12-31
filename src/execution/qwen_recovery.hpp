#pragma once

#include "execution/qwen_workspace.hpp"
#include "backends/gdn.cuh"

namespace ae::qwen {

inline constexpr unsigned max_joint_rows=16;

// A state snapshot holds the original nine slots. A verification journal
// holds each evicted value in row order, including repeated ring wraps.
enum class PleBackup { snapshot, evictions };

inline void restore_suffix(const Context& state,PleBackup backup,const float* ple,const float* tail,
                           const float* keys,size_t pitch,int start,int n,int kept,cudaStream_t stream) {
    if (state.ple) {
        int slot=(start+kept)%9;
        // In a long solo window the ring may have wrapped twice. The first
        // eviction of each rejected slot still holds its last committed value.
        const int lost=std::min(n-kept,9), count=std::min(lost,9-slot);
        const auto* first=ple+(backup==PleBackup::evictions?kept:slot)*8192;
        cuda::check(cudaMemcpyAsync(state.ple+slot*8192,first,count*8192*sizeof(float),
                                    cudaMemcpyDeviceToDevice,stream));
        if (count<lost) {
            const auto* rest=backup==PleBackup::evictions?first+count*8192:ple;
            cuda::check(cudaMemcpyAsync(state.ple,rest,(lost-count)*8192*sizeof(float),
                                        cudaMemcpyDeviceToDevice,stream));
        }
    }
    // Before a pooling boundary, all preceding and accepted raw keys
    // are still in place. A later append will replace rejected keys.
    if (!state.tail || start%4+n<4) return;
    constexpr auto key=cuda::qsa_pool_width;
    int layers=state.segment.end/4-state.segment.begin/4;
    int left=(start+kept)%4, from_batch=std::min(left,kept);
    // For two rows, either the old tail survives or the first row
    // closes it. Only longer trials can overwrite needed old keys.
    if (n>2 && left>from_batch)
        cuda::check(cudaMemcpyAsync(state.tail,tail,layers*3*key*sizeof(float),cudaMemcpyDeviceToDevice,stream));
    if (from_batch) {
        float* dst=state.tail+(left-from_batch)*key;
        const float* src=keys+(kept-from_batch)*key;
        cuda::check(cudaMemcpy2DAsync(dst,3*key*sizeof(float),src,pitch*key*sizeof(float),
                                       from_batch*key*sizeof(float),layers,cudaMemcpyDeviceToDevice,stream));
    }
}

// Borrow the ordinary rollback area independently on each device. Across
// a split only decisions and residuals are shared, never device addresses.
struct JointTape {
    static constexpr int key=cuda::qsa_pool_width;
    int deltas,tail_size,pitch;
    size_t bytes=0;
    float *ple,*tail,*keys;
    cuda::GdnUpdate* updates;

    JointTape(const Context& state,unsigned rows,bool joint,std::byte* data=nullptr)
        : pitch(int(joint?std::max(max_joint_rows,rows):rows)) {
        auto s=state.segment;
        deltas=Context::delta_count(s.end)-Context::delta_count(s.begin);
        const int indexes=state.pool_count>cuda::qsa_dense_limit/4?s.end/4-s.begin/4:0;
        tail_size=indexes*3*key;
        WorkspaceCursor take{data,bytes};
        const int lanes=joint ? 8 : 1;
        take(ple,s.owns(1)?pitch*8192:0);
        take(tail,lanes*tail_size);
        take(keys,indexes*pitch*key);
        take(updates,deltas*(pitch-1));
    }
    void save_tail(const Context& state,unsigned j,int steps,cudaStream_t s) const {
        if (steps>2 && tail)
            cuda::check(cudaMemcpyAsync(tail+j*tail_size,state.tail,tail_size*sizeof(float),
                                        cudaMemcpyDeviceToDevice,s));
    }
    // In duplex mode two disjoint cohorts of at most four lanes and two
    // steps share the ordinary sixteen-row rollback area.
    JointTape slice(int stripe) const {
        auto tape=*this;
        if (!stripe) return tape;
        if (ple) tape.ple+=8*8192;
        if (tail) tape.tail+=4*tail_size;
        if (keys) tape.keys+=8*key;
        if (updates) tape.updates+=8*deltas;
        return tape;
    }
    void repair(const Context& state,unsigned j,int start,int n,int kept,cudaStream_t s) const {
        restore_suffix(state,PleBackup::evictions,ple?ple+j*n*8192:nullptr,tail?tail+j*tail_size:nullptr,
                       keys?keys+j*n*key:nullptr,pitch,start,n,kept,s);
    }
};
static_assert(sizeof(Recurrence)==sizeof(float)*(state_count+history_count));

// The verified prefix is causal. Its output, K/V and completed index pools
// are already valid. Only the recurrent part of the model can run ahead.
// Keep the inputs to those recurrences, not an extra model pass per rejection.
class RecoveryTape {
    static constexpr size_t qkvz=12288, ba=64, key=128;
    unsigned rows_;
    int deltas_;
    cuda::Buffer storage_;

    static int deltas(Segment s) { return Context::delta_count(s.end)-Context::delta_count(s.begin); }
public:
    static size_t bytes(const Context& ctx,unsigned rows) {
        if (rows<=1) return 0;
        auto s=ctx.segment;
        auto index_layers=ctx.tail || ctx.pool_count>cuda::qsa_dense_limit/4 ? s.end/4-s.begin/4 : 0;
        return sizeof(float)*rows*(deltas(s)*(qkvz+ba)+index_layers*key);
    }
    RecoveryTape(const Context& ctx,unsigned rows)
        : rows_(rows),deltas_(deltas(ctx.segment)),storage_(bytes(ctx,rows)) {}

    bool records(int n) const { return n>1 && unsigned(n)<=rows_; }
    float* projected(int layer) const { return storage_.data<float>()+layer*rows_*(qkvz+ba); }
    float* scales(int layer) const { return projected(layer)+rows_*qkvz; }
    float* keys(int layer) const { return projected(deltas_)+layer*rows_*key; }

    void repair(Context& state,const cuda::Buffer& live,const cuda::Buffer& saved,const Weights& model,
                float* tmp,int start,int n,int kept,cudaStream_t stream) const {
        auto snapshot=[&](const void* p) -> const float* {
            if (!p) return nullptr;
            auto offset=static_cast<const std::byte*>(p)-live.data();
            return reinterpret_cast<const float*>(saved.data()+offset);
        };
        restore_suffix(state,PleBackup::snapshot,snapshot(state.ple),snapshot(state.tail),
                       keys(0),rows_,start,n,kept,stream);
        auto s=state.segment;
        if (deltas_) cuda::check(cudaMemcpyAsync(state.gdn,snapshot(state.gdn),deltas_*sizeof(Recurrence),
                                                 cudaMemcpyDeviceToDevice,stream));
        int j=0;
        for (int i=s.begin;i<s.end;++i) if (i%4!=3) {
            auto& a=model.layers[i].recurrent;
            auto& r=state.gdn[j];
            cuda::gdn_batch(projected(j),scales(j),a.conv,a.decay,a.bias,a.norm,
                            r.history,r.state,tmp,kept,stream);
            ++j;
        }
    }
};
}
