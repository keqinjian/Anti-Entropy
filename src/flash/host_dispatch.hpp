#pragma once

#include "matrix.hpp"
#include "kernels.cuh"
#include "codec/host_experts.hpp"
#include "codec/expert_pull.hpp"
#include "planner/expert_quote.hpp"

namespace ae::flash::detail {
// Both DMA slabs have the same upload limit. Lend their unused tails
// to the file readers and the activation rows for this layer.
// Down reuses the input buffer after every Gate/Up job has retired.
class HostDispatch {
    struct Job {
        const Byte* data; // Read-only [gate, up, down] hit, or null for a file read.
        Byte* fill;       // A new cache slot, if admission granted one.
        unsigned id,first,count;
    };
    static constexpr size_t row_bytes=2*sizeof(int)+(width+2*hidden)*sizeof(float);
    static constexpr unsigned row_tiles=8;
    static_assert(hidden%row_tiles==0 && width%row_tiles==0);
    static constexpr size_t wire_bytes=(2*width+3*hidden)*sizeof(float);
    planner::ExpertQuote balance_, decode_, warm_, resident_;
    unsigned parallel_=0;

    auto& price(bool single) {
        if (parallel_>threads) return single ? resident_ : warm_;
        return single ? decode_ : balance_;
    }

    // Each direct hit frees the reader that a RAM copy would occupy.
    // A file source can keep three readers busy, one per projection.
    static bool light_io(const codec::HostExperts<experts>& host,
                         const std::array<unsigned,experts>& cold,bool single) {
        unsigned direct=0,files=0;
        for (unsigned i=0;i<experts;++i) if (cold[i]) {
            const auto [p,pinned]=host.resident(i);
            direct+=pinned;
            files+=!p;
        }
        return single ? !files : direct>2*files;
    }
    size_t slice_=0;
    Byte* scratch_=nullptr;
    unsigned slots_,jobs_=0,rows_=0;
    std::array<Job,experts> work_;
    int *source_,*picks_;
    float *x_,*gate_,*up_;
    cuda::Stream activation_;
public:
    const unsigned threads;
    std::array<bool,experts> bypass;

    void calibrate(double gbps) {
        for (auto* q:{&balance_,&decode_,&warm_,&resident_}) q->calibrate(gbps);
    }

    HostDispatch(unsigned slots,unsigned workers)
        :balance_({workers,0,wire_bytes,row_bytes,true}),decode_({workers,0,wire_bytes,row_bytes,true}),
         warm_({workers+2,0,wire_bytes,row_bytes,true}),resident_({workers+2,0,wire_bytes,row_bytes,true}),
         slots_(slots),threads(workers) {}

    size_t prepare(const codec::HostExperts<experts>& host,const std::array<unsigned,experts>& cold,
                   std::span<const Pick> picks,std::span<int> next,const float* mixed,
                   Byte* end,size_t room,auto& traffic,size_t expert_bytes,unsigned available) {
        // Reserve at least one complete upload in both slabs. Align all
        // float4 rows even with a nonstandard user-supplied byte limit.
        const auto pad=reinterpret_cast<std::uintptr_t>(end)%16;
        if (room<pad+row_bytes*2) return 0;
        const bool single=picks.size()==active;
        const bool lend=balance_.enabled() && available>=threads+3 && light_io(host,cold,single);
        parallel_=threads+(lend ? 2 : 0);
        auto& quote=price(single);
        quote.weight(expert_bytes);
        // Single-token jobs need a host hit. Only a calibrated prefill can
        // lend each reader a tile for weights absent from both caches.
        slice_=quote.enabled() && !single ? expert_bytes/row_tiles : 0;
        if (room-pad<parallel_*slice_+2*row_bytes) slice_=0;
        const auto budget=room-pad-parallel_*slice_;
        const auto limit=quote.enabled() ? (single ? slots_+slots_%2 : slots_*(lend ? 192 : 128))
                                         : (single ? 2u : slots_*64);
        const auto cap=std::min(limit,unsigned(budget/row_bytes)&~1u);
        source_=reinterpret_cast<int*>(end-pad-2*cap*sizeof(int));
        picks_=source_+cap;
        std::array<int,experts> head;
        head.fill(-1);
        for (int i=int(picks.size())-1;i>=0;--i) {
            const auto e=picks[i].expert;
            next[i]=head[e];
            head[e]=i;
        }
        bypass.fill(false);
        jobs_=0;
        bool reading=false;
        const auto visits=single ? 1u : (quote.enabled() ? 16u : 8u);
        rows_=codec::assign_host(cold,quote,single ? std::min(slots_,cap) : cap,visits,
            [&](unsigned e) {
                const auto [ptr,direct]=host.resident(e);
                return std::pair{ptr || slice_,direct};
            },
            [&](unsigned e,bool,unsigned first,unsigned count) {
                const auto* data=host.resident(e).first;
                reading|=data==nullptr;
                work_[jobs_++]={data,nullptr,e,first,count};
                bypass[e]=true;
                for (int i=head[e];i>=0;i=next[i]) {
                    source_[first]=i/active;
                    picks_[first++]=i;
                }
            });
        if (!rows_) return 0;
        // Reserve only the rows assigned. A wide CPU batch can read each
        // projection in one pass instead of seeking once per row tile.
        const auto held=quote.enabled() ? rows_ : cap;
        const size_t used=pad+2*cap*sizeof(int)+held*(width+2*hidden)*sizeof(float);
        x_=reinterpret_cast<float*>(end-used);
        gate_=x_+rows_*width;
        up_=gate_+rows_*hidden;
        const bool separate=reading && jobs_>=4*parallel_;
        if (!reading) slice_=0;
        else if (separate) {
            // room excludes one complete upload. Keep three more available
            // when widening a reader's tile. No extra pinned allocation.
            const auto per_reader=(room>=3*expert_bytes ? room-3*expert_bytes : room)/parallel_;
            if (per_reader>=expert_bytes/2) slice_=expert_bytes/2;
            else if (per_reader>=expert_bytes/4) slice_=expert_bytes/4;
        }
        const auto scratch_bytes=parallel_*slice_;
        // The second slab ends at end. A heavy read borrows the first
        // slab's tail instead, leaving the same upload bound in both.
        scratch_=end-(separate ? room+expert_bytes : used)-scratch_bytes;
        codec::gather_gate_inputs(mixed,source_,rows_,x_,activation_,width);
        if (single) traffic.single+=rows_;
        else {
            traffic.experts+=jobs_;
            traffic.rows+=rows_;
        }
        traffic.wire+=rows_*wire_bytes;
        return separate ? std::max(used,scratch_bytes) : used+scratch_bytes;
    }

    void split(Workers& workers,Crew team,codec::HostExperts<experts>& host,auto&& io,auto&& run) {
        // Claim before the DMA crew starts touching the directory. Every
        // tile writes only its own rows, directly into the final host slot.
        auto batch=std::span(work_).first(jobs_);
        try {
            if (slice_) for (auto& job:batch) if (!job.data) {
                const auto src=host.acquire(job.id,nullptr,true);
                job.fill=src.direct ? src.dma : src.mirror;
            }
            workers.split(team,parallel_,io,run);
        } catch (...) {
            // Both crews have joined. Never publish a partially read cache entry.
            for (auto& job:batch) if (job.fill) host.admission.discard(job.id);
            throw;
        }
    }

    void compute(Workers& workers,Crew crew,const auto& bank,std::span<const Pick> picks,const auto& files) {
        auto& quote=price(picks.size()==active);
        quote.start();
        const auto& g=codec(bank.gate);
        const auto& u=codec(bank.up);
        const auto& d=codec(bank.down);
        const auto gate_bytes=bank.gate.bytes/experts;
        const auto down_offset=gate_bytes+bank.up.bytes/experts;
        const auto largest=std::max({gate_bytes,bank.up.bytes/experts,bank.down.bytes/experts});
        // Each projection has a whole number of rows per half and per eighth.
        const unsigned tiles=largest<=slice_ ? 1 : (largest<=2*slice_ ? 2 : row_tiles);
        auto source=[&](unsigned worker,const Job& job,const Tensor& t,size_t offset,unsigned tile)->const Byte* {
            const auto bytes=t.bytes/experts,chunk=bytes/tiles;
            const auto start=tile*chunk;
            if (job.data) return job.data+offset+start;
            // split() numbers compute workers [begin+1,mid+1). File handles
            // [begin,mid) are theirs, leaving [mid,end) to the upload crew.
            auto* tmp=job.fill ? job.fill+offset+start : scratch_+(worker-crew.begin)*slice_;
            files[worker-1]->read(t.offset+job.id*bytes+start,tmp,chunk);
            return tmp;
        };
        activation_.wait();
        workers.jobs(jobs_*2*tiles,[&](unsigned worker,unsigned index) {
            const auto j=jobs_*2-1-index/tiles,tile=index%tiles;
            const auto& job=work_[j/2];
            const bool up=j%2;
            const auto* w=source(worker,job,up ? bank.up : bank.gate,up ? gate_bytes : 0,tile);
            auto* dst=(up ? up_ : gate_)+job.first*hidden+tile*(hidden/tiles);
            Projection{up ? u : g,width,hidden,w}.rows(0,hidden/tiles,job.count,x_+job.first*width,dst);
        },crew);
        // Use the same device expf and multiplication order as staged GPU FFN.
        gpu::swiglu(activation_,gate_,up_,rows_*hidden);
        activation_.wait();
        workers.jobs(jobs_*tiles,[&](unsigned worker,unsigned index) {
            const auto tile=index%tiles;
            const auto& job=work_[jobs_-1-index/tiles];
            const auto* w=source(worker,job,bank.down,down_offset,tile);
            auto* dst=x_+job.first*width+tile*(width/tiles);
            Projection{d,hidden,width,w}.rows(0,width/tiles,job.count,gate_+job.first*hidden,dst);
            for (unsigned i=0;i<job.count;++i) {
                const auto gain=picks[picks_[job.first+i]].weight;
                for (unsigned k=0;k<width/tiles;++k) dst[i*width+k]*=gain;
            }
        },crew);
        quote.stop();
    }

    void finish(float* routed,cudaStream_t main,cudaStream_t copy,bool single) {
        const auto state=cudaStreamQuery(single ? main : copy);
        if (state!=cudaErrorNotReady) cuda::check(state);
        price(single).observe(state==cudaSuccess);
        codec::scatter_experts(x_,picks_,rows_,routed,main,width);
    }
};
}
