#pragma once

#include "backends/cpu_experts.hpp"
#include "execution/qwen_workspace.hpp"
#include "planner/expert_quote.hpp"

namespace ae::qwen {

// Borrow the retired PLE upload slab for sparse host experts.
// Keep the device activation and the exact reduction order for all rows.
class PrefillExperts {
    static constexpr int max_visits=16;
    static constexpr int hidden=512;
    static constexpr int row_bytes=(width+2*hidden)*sizeof(float)+2*sizeof(int);
    static constexpr int capacity=(8<<20)/row_bytes;
    planner::ExpertQuote balance_;
    const int limit_;
    cuda::Stream activation_;
    float *input_,*output_;
    int* picks_;
    int order_[capacity],inputs_[capacity];
    std::array<cpu::ExpertJob,256> jobs_;
    int count_=0,selected_=0;

public:
    Completion::HostTraffic traffic;
    static constexpr int max_rows=4096;
    void calibrate(double gbps) { balance_.calibrate(gbps); }
    PrefillExperts(size_t slab,int slots,int workers)
        : balance_({unsigned(workers),3*expert_bytes,(2*width+3*hidden)*sizeof(float),row_bytes}),
          limit_(std::min({capacity,(slots<<21)/row_bytes,int(slab/row_bytes)}) & ~7) {}

    // Cheapest experts first. All visits share one Q6 unpack. Bound both
    // the number of rows and the fraction of work taken from the GPU.
    bool prepare(const Layer& layer,const Workspace& w,std::span<const cuda::Routes> rows,
                 std::array<bool,256>& bypass,const auto& resident,std::byte* slab,cudaStream_t main) {
        for (const auto& plane:layer.experts) if (!plane.data) return false;
        std::array<int,256> hits{};
        int routes[256][max_visits];
        int rank=0,misses=0;
        int ids[256];
        for (const auto& row:rows) for (int id:row.ids) {
            if (unsigned(id)>=256) throw std::runtime_error("invalid expert id");
            if (!hits[id] && !resident(id)) ids[misses++]=id;
            if (hits[id]<max_visits) routes[id][hits[id]]=rank;
            ++hits[id];
            ++rank;
        }
        if (!misses || (misses<12 && !balance_.enabled())) return false;
        const std::span cold{ids,size_t(misses)};
        // Keep the input indices, X, output indices and pairs
        // disjoint even when every pick needs a different token.
        auto* source=reinterpret_cast<int*>(slab);
        picks_=source+limit_;
        input_=reinterpret_cast<float*>(picks_+limit_);
        output_=input_+limit_*width;
        balance_.begin(misses,limit_);
        count_=selected_=0;
        for (int visits=1;visits<=max_visits;++visits) for (int id:cold) {
            if (hits[id]!=visits) continue;
            if (selected_+visits>limit_ || !balance_.take(visits)) break;
            const auto off=id*expert_bytes;
            jobs_[count_++]={layer.experts[0].data+off,layer.experts[1].data+off,layer.experts[2].data+off,
                             {order_+selected_,size_t(visits)}};
            bypass[id]=true;
            for (int j=0;j<visits;++j) {
                picks_[selected_]=routes[id][j];
                order_[selected_]=selected_;
                ++selected_;
            }
        }
        if (!count_) return false;
        // Multiple experts can share one token. Transfer its input once.
        std::array<int,max_rows> offsets{};
        int next=0;
        for (int i=0;i<selected_;++i) {
            const int row=picks_[i]/8;
            if (!offsets[row]) {
                source[next]=row;
                offsets[row]=++next;
            }
            inputs_[i]=offsets[row]-1;
        }
        codec::gather_gate_inputs(w.x,source,next,input_,main);
        // Logical tensor payload, both directions. Include gate/up read
        // and activation write in mapped RAM as well as X and routed output.
        traffic.experts+=count_;
        traffic.rows+=selected_;
        traffic.wire+=sizeof(float)*(next*width+selected_*(3*hidden+width));
        return true;
    }

    int picks() const { return selected_; }
    bool drain() noexcept { return cudaStreamSynchronize(activation_)==cudaSuccess; }

    void submit(cpu::ExpertPool& pool) {
        balance_.start();
        pool.submit_gates({jobs_.data(),size_t(count_)},{inputs_,size_t(selected_)},input_,output_);
    }

    // The gate/up pair lives in mapped RAM. While the copy engine streams
    // other experts, run the same activation kernel on these two planes.
    // Reuse the retired X buffer for the full-width output.
    void down(cpu::ExpertPool& pool) const {
        pool.wait();
        cuda::swiglu(output_,output_+selected_*hidden,selected_*hidden,activation_);
        activation_.wait();
        pool.submit_down({jobs_.data(),size_t(count_)},output_,input_);
    }
    void finish(cpu::ExpertPool& pool,float* routed,cudaStream_t main,cudaStream_t copy) {
        pool.wait();
        const auto status=cudaStreamQuery(copy);
        if (status!=cudaErrorNotReady) cuda::check(status);
        balance_.observe(status==cudaSuccess);
        codec::scatter_experts(input_,picks_,selected_,routed,main);
    }
};
}
