#pragma once

#include "execution/expert_panels.hpp"
#include "execution/prefill_experts.hpp"
#include "execution/sweep_space.hpp"
#include "execution/qwen_workspace.hpp"
#include "backends/cpu_experts.hpp"
#include <atomic>
#include <bit>
#include <chrono>
#include <thread>
#include <cstring>
#include <exception>

namespace ae::qwen {

// The submitter owns the GPU, one coordinator accepts raw gate/up jobs,
// and the remaining CPU workers process Q6 dot products. No CUDA calls on
// the host worker. Idle services park it until a new decode step arrives.
class GateWorker {
    const Weights& weights_;
    codec::GateTask& task_;
    cpu::ExpertPool pool_;
    std::atomic<unsigned> epoch_{};
    std::jthread thread_;

    void serve(std::stop_token stop) {
        using Task=codec::GateTask;
        using Clock=std::chrono::steady_clock;
        static_assert(std::atomic_ref<unsigned>::is_always_lock_free);
        std::atomic_ref<unsigned> status(task_.status);
        std::array<cpu::ExpertJob,Task::capacity> jobs;
        std::array<int,Task::capacity> order;
        unsigned seen=0;
        auto active=Clock::time_point::min();
        while (!stop.stop_requested()) {
            if (status.load(std::memory_order_acquire)!=Task::ready) {
                if (Clock::now()<active) {
                    std::this_thread::yield();
                    continue;
                }
                epoch_.wait(seen,std::memory_order_acquire);
                seen=epoch_.load(std::memory_order_relaxed);
                active=Clock::now()+std::chrono::milliseconds(12);
                continue;
            }
            const auto& p=weights_.layers[task_.layer].experts;
            for (int i=0;i<task_.count;++i) {
                const auto off=task_.ids[i]*expert_bytes;
                order[i]=i;
                jobs[i]={p[0].data+off,p[1].data+off,nullptr,{order.data()+i,1}};
            }
            try {
                pool_.run({jobs.data(),size_t(task_.count)},task_.x,task_.y);
            } catch (const std::bad_alloc&) {
                status.store(Task::disabled,std::memory_order_release);
                return;
            }
            status.store(Task::done,std::memory_order_release);
            active=Clock::now()+std::chrono::milliseconds(12);
        }
    }
public:
    GateWorker(const Weights& weights,cuda::Pinned& buffer,unsigned workers)
        : weights_(weights),task_(*std::construct_at(buffer.data<codec::GateTask>())),
          pool_(workers),thread_([this](std::stop_token stop){ serve(stop); }) {
        static_assert(sizeof(codec::GateTask)<=9*width*sizeof(float));
    }
    // No device offers during prefill. A late job from decode can still
    // own the pool until the coordinator publishes its result.
    cpu::ExpertPool* available() {
        const auto state=std::atomic_ref<unsigned>(task_.status).load(std::memory_order_acquire);
        return state==codec::GateTask::idle || state==codec::GateTask::done ? &pool_ : nullptr;
    }
    void wake() {
        epoch_.fetch_add(1,std::memory_order_release);
        epoch_.notify_one();
    }
    ~GateWorker() {
        thread_.request_stop();
        wake();
    }
};

class ExpertCache {
    static constexpr size_t residual_bytes=SweepSpace::row;
    SweepSpace space_{};
    const Weights& weights_;
    const size_t slot_bytes_;
    const bool mixed_,mixed_loans_;
    const int slots_,pitch_,stripe_,whole_end_,ahead_rows_;
    const bool parallel_reads_,elastic_,overlap_,recycle_single_;
    ExpertSlots directory_;
    const size_t map_bytes_;
    cuda::Buffer device_map_;
    cuda::Pinned host_map_;
    bool pulling_=false;
    cuda::Pinned info_,upload_;
    std::byte* host_slab_=nullptr;
    cuda::Stream copy_;
    cuda::Event routes_ready_,downloaded_,uploaded_,consumed_[6];
    std::unique_ptr<ExpertLoans> loans_;
    std::unique_ptr<ExpertPanels> panels_;
    bool rolling() const { return panels_ && panels_->active(); }
    unsigned turn_=0;
    unsigned borrowers_=0;
    int loan_=0,span_=0;
    bool ahead_=false,whole_=false;
    codec::PullMap::State moves_{};
    std::vector<int> spill_;
    float* reserve_=nullptr;
    std::byte* const work_;
    const codec::LoanLayout loan_layout_;
    const unsigned work_slots_;
    int missing_[256],count_=0,issued_=-1;
    cuda::Routes* host_top_;
    int* mapping_;
    int max_cpu_,jobs_=0;
    std::array<int,8> picks_{};
    std::array<cpu::ExpertJob,8> cpu_jobs_;
    cuda::Pinned activations_;
    float *cpu_input_=nullptr,*cpu_output_=nullptr;
    std::unique_ptr<cpu::ExpertPool> cpu_,stagers_;

    std::unique_ptr<GateWorker> gates_;
    std::unique_ptr<PrefillExperts> batch_;
    bool offer_gates_=true;
    codec::DecodeBalance decode_;
    cpu::ExpertPool* prefill_pool_=nullptr;
    int first_host_layer_=blocks;

    size_t payload(int layer) const {
        if (!mixed_) return 3*expert_bytes;
        const auto& l=weights_.layers[layer];
        return l.expert_stride(0)+l.expert_stride(1)+l.expert_stride(2);
    }

    void choose_cpu(int layer,int rows,std::array<bool,256>& bypass) {
        const auto& proj=weights_.layers[layer].experts;
        if (!proj[0].data || !proj[1].data || !proj[2].data) return;
        // Prioritize high-ranked picks across both rows. A shared expert
        // stays on the GPU, which already unpacks both visits together.
        for (int k=0;k<8 && jobs_<max_cpu_;++k) for (int i=0;i<rows && jobs_<max_cpu_;++i) {
            const int id=host_top_[i].ids[k];
            if (unsigned(id)>=256 || directory_.slot(layer,id)>=0) continue;
            if (rows==2) {
                const auto* peer=host_top_[1-i].ids;
                if (std::find(peer,peer+8,id)!=peer+8) continue;
            }
            bypass[id]=true;
            picks_[jobs_]=8*i+k;
            auto offset=expert_bytes*id;
            cpu_jobs_[jobs_]={proj[0].data+offset,proj[1].data+offset,proj[2].data+offset,
                              {picks_.data()+jobs_,1}};
            ++jobs_;
        }
        if (jobs_) {
            cpu_->submit({cpu_jobs_.data(),size_t(jobs_)},cpu_input_,cpu_output_);
            cpu_picks+=jobs_;
        }
    }

    void exchange(int layer,const int* evicted) {
        auto& s=moves_;
        for (int i=0;i<count_;++i) {
            s.pending[i]=missing_[i];
            s.exchange[i]=evicted[missing_[i]];
        }
        auto* shadow=spill_.data();
        const auto swaps=codec::exchanges(s,shadow,shadow+blocks*256,layer*256,count_);
        s.counters.swaps+=swaps;
        if (mixed_) s.counters.packed_reuse+=swaps*payload(layer);
        codec::SlotMoves moves{};
        int n=0,cold=0;
        for (int i=0;i<count_;++i) {
            const int id=missing_[i], x=s.exchange[i];
            if (x<0) missing_[cold++]=id;
            if (x<0 && evicted[id]<0) continue;
            moves.dst[n]=directory_.slot(layer,id);
            moves.exchange[n++]=x;
        }
        count_=cold;
        if (n) {
            codec::PullBank bank{projection(0),slots_,slot_bytes_,nullptr,nullptr,nullptr,reserve_,
                                 space_.bytes(),space_.planes,work_,work_slots_};
            codec::move_experts(bank,moves,n,copy_);
        }
    }

    void upload(int layer,int p,std::span<const int> ids) {
        auto turn=turn_++%(host_slab_?4u:std::size(consumed_));
        auto* src=upload_.data()+size_t(turn)*stripe_*slot_bytes_;
        consumed_[turn].wait();
        const auto* ram=weights_.layers[layer].experts[p].data;
        // Only the dedicated readers can pack while a CPU job owns its pool.
        auto* readers=stagers_ ? stagers_.get() : jobs_ || prefill_pool_ ? nullptr : cpu_.get();
        const bool bulk=readers && (ram || parallel_reads_) &&
                        (elastic_ ? ids.size()>=2 : count_>8 && ids.size()>=4);
        // Keep the host stripe packed. A pitched DMA preserves fixed slot
        // addresses without sending the padding between different codecs.
        const auto row=mixed_ ? weights_.layers[layer].expert_stride(p) : expert_bytes;
        if (bulk && ram) readers->gather(ids,ram,src,row);
        if (bulk && !ram) {
            readers->gather(ids,nullptr,src,row,[&](unsigned lane,int id,std::byte* dest) {
                weights_.read(layer,p,id,dest,lane);
            });
        }
        for (int i=0;i<int(ids.size());) {
            int slot=directory_.slot(layer,ids[i]);
            int end=i+1;
            while (end<int(ids.size()) && directory_.slot(layer,ids[end])==slot+end-i) ++end;
            auto* dst=projection(p)+slot*slot_bytes_;
            auto* first=src+i*row;
            const bool pitched=row!=slot_bytes_ && end>i+1;
            size_t sent=0;
            int j=i;
            // Launch the first gate transfer before packing its entire run.
            if (!bulk && ram && !pitched && p==0 && ids.data()==missing_ && i==0) {
                sent=(row/3)&~size_t(63);
                const auto* expert=ram+ids[0]*row;
                std::memcpy(src,expert,sent);
                cuda::check(cudaMemcpyAsync(dst,src,sent,cudaMemcpyHostToDevice,copy_));
                std::memcpy(src+sent,expert+sent,row-sent);
                ++j;
            }
            if (!bulk) for (;j<end;++j) {
                if (ram) std::memcpy(src+j*row,ram+ids[j]*row,row);
                else weights_.read(layer,p,ids[j],src+j*row);
            }
            if (pitched) cuda::check(cudaMemcpy2DAsync(dst,slot_bytes_,first,row,row,end-i,cudaMemcpyHostToDevice,copy_));
            else cuda::check(cudaMemcpyAsync(dst+sent,first+sent,(end-i)*row-sent,cudaMemcpyHostToDevice,copy_));
            i=end;
        }
        consumed_[turn].record(copy_);
    }

public:
    uint64_t bytes=0,missing_layers=0,layers=0,cpu_picks=0,prefetch_bytes=0;

    ExpertCache(const Layout& plan,const Weights& weights,const Request& req,int max_cpu,unsigned threads,std::byte* work)
        : weights_(weights),slot_bytes_(plan.slot_bytes()),mixed_(plan.mixed),mixed_loans_(plan.mixed_loans),
          slots_(plan.slots-plan.gate_slots),pitch_(plan.slots),
          stripe_(plan.upload_slots),
          whole_end_(std::min(plan.segment.end,blocks-1)),
          // Two arithmetic tiles can hide a complete in-memory layer
          // transfer. Keep file reads and sparse follow-ups demand-driven.
          ahead_rows_(plan.elastic && !plan.disk_weights && req.parallel==1 && req.window<=1024 &&
                      stream_boost(req.matmul) ? 2048 : 4096),
          parallel_reads_(plan.file_readers>1),elastic_(plan.elastic),overlap_(plan.overlap),
          // One tile visits each layer once. Protect the upcoming layers
          // before keeping already consumed ones, also for pageable RAM.
          recycle_single_(mixed_ || plan.map_bytes || (plan.elastic && !plan.disk_weights && !max_cpu &&
                                                      req.parallel==1 && stream_boost(req.matmul))),
          directory_(slots_,plan.resident,mixed_ || plan.elastic,plan.preload,plan.segment.end,plan.adaptive!=0),
          map_bytes_(plan.map_bytes),device_map_(map_bytes_),host_map_(map_bytes_),
          info_(req.window*sizeof(cuda::Routes)+256*sizeof(int)),
          upload_(2*stripe_*3*slot_bytes_),work_(work),loan_layout_(plan.loan_layout()),work_slots_(plan.work_slots),
          host_top_(info_.data<cuda::Routes>()),
          mapping_(reinterpret_cast<int*>(host_top_+req.window)),max_cpu_(plan.map_bytes?0:max_cpu),
          activations_(max_cpu_ || plan.gate_slots ? 9*width*sizeof(float) : 0) {
        if (map_bytes_) {
            auto& state=*host_map_.data<codec::PullMap::State>();
            state={};
            state.down_slots=int(plan.down_slots);
            if (!mixed_ || mixed_loans_)
                loans_=std::make_unique<ExpertLoans>(plan,weights,directory_,copy_,
                                                    codec::PullMap{host_map_.data(),blocks*256},slots_,work_);
        }
        if (plan.seed_per_layer)
            for (int i=plan.resident;i<plan.seed_end();++i)
                directory_.seed((i-plan.resident)*plan.seed_per_layer,i,plan.seed_per_layer);
        if (plan.adaptive)
            panels_=std::make_unique<ExpertPanels>(plan,weights,directory_,copy_,host_top_,*loans_);
        if (plan.gate_slots)
            gates_=std::make_unique<GateWorker>(weights_,activations_,threads-1);
        else if (max_cpu || (threads>1 && stripe_>=4 && (plan.host_weights || parallel_reads_))) {
            // Split the existing worker budget. Leave at least three for
            // Q6 dot products and price batches at the reduced crew size.
            if (plan.staging_workers) {
                stagers_=std::make_unique<cpu::ExpertPool>(plan.staging_workers);
                threads-=plan.staging_workers;
            }
            const auto helpers=std::min(threads,parallel_reads_ ? plan.file_readers-1 : 3u);
            cpu_=std::make_unique<cpu::ExpertPool>(max_cpu?threads:helpers);
        }
        if (max_cpu && elastic_ && plan.row_slab && (gates_ || (threads>=3 && cpu_->uses_avx2()))) {
            auto slab=plan.row_slab;
            if (plan.host_slots && !map_bytes_) {
                // Parked prompts may still need the shared PLE rows. Keep
                // four upload stripes in flight and use the last two for
                // CPU inputs and outputs. The next route read fences reuse.
                slab=2*stripe_*expert_bytes;
                host_slab_=upload_.data()+2*slab;
            }
            batch_=std::make_unique<PrefillExperts>(slab,max_cpu,gates_?threads-1:threads);
            batch_->calibrate(weights.upload_gbps);
        }
    }

    // The copy stream can still read the pinned stripe after a failed
    // submission. Join host work before its activation/weight owners die.
    // The caller retires the main and side streams first.
    bool drain() noexcept {
        bool ok=cudaStreamSynchronize(copy_)==cudaSuccess;
        if (batch_ && !batch_->drain()) ok=false;
        auto wait=[](cpu::ExpertPool* pool) {
            // Failed preparation may leave partially built batches with
            // stale tile counters. Join only workers actually launched.
            if (pool) pool->drain();
        };
        wait(prefill_pool_);
        prefill_pool_=nullptr;
        wait(cpu_.get());
        wait(stagers_.get());
        // GateWorker joins its coordinator and private pool while the
        // mapped task, activation slab and immutable weights are alive.
        gates_.reset();
        return ok;
    }

    ~ExpertCache() { (void)drain(); }

    int slot_bytes() const { return mixed_ ? int(slot_bytes_) : 0; }
    std::byte* projection(int p) const { return weights_.expert_bank.data()+p*pitch_*slot_bytes_; }

    Completion::PanelTraffic traffic() const { return panels_?panels_->traffic:Completion::PanelTraffic{}; }
    Completion::HostTraffic host_traffic() const {
        auto t=batch_?batch_->traffic:Completion::HostTraffic{};
        t.demand=directory_.demand;
        return t;
    }
    void capture_gates(bool on) { offer_gates_=on; }
    bool device_only() const { return gates_ && decode_.paused(); }
    const auto* panel(int layer,cudaStream_t main) { return panels_?panels_->panel(layer,main):nullptr; }

    bool pullable(int rows) const {
        return map_bytes_ && rows<=codec::PullMap::max_rows && !sweeping();
    }

    unsigned retained_slots(size_t scratch_bytes) const {
        const auto used=(scratch_bytes+loan_layout_.bytes-1)/loan_layout_.bytes;
        return used<work_slots_ ? work_slots_-unsigned(used) : 0;
    }

    // Only one side owns the map. Phase changes happen outside graph
    // capture and before a sweep may lend the end of the expert banks.
    void phase(bool device,cudaStream_t stream,unsigned end=0,const Context* ctx=nullptr,unsigned pool=0) {
        const auto capacity=pool?pool:space_.capacity;
        int slots=0;
        if (device && mixed_loans_)
            slots=SweepSpace::loan_count(SweepSpace::free_bytes(ctx->physical,end,ctx->kv_pitch()),
                                         SweepSpace::plane_count(ctx->segment),work_slots_,loan_layout_.bytes);
        else if (device && capacity && !mixed_)
            slots=SweepSpace::loans(capacity,end,work_slots_,space_.planes,space_.pitch);
        if (!map_bytes_) {
            if (spill_.empty()) return;
            if (slots && !moves_.limit) {
                std::fill_n(spill_.data()+blocks*256,slots,-1);
                moves_.hand=0;
            }
            moves_.limit=moves_.limit?std::min(moves_.limit,slots):slots;
            reserve_=slots?ctx->keys:nullptr;
            return;
        }
        auto& state=*host_map_.data<codec::PullMap::State>();
        if (device==pulling_) {
            // Private drafts can only shrink a loan. A released pool page
            // can rejoin after invalidating its old tags on the consumer stream.
            const bool grow=pool && slots>state.limit;
            if (grow) {
                codec::PullMap map{device_map_.data(),blocks*256};
                auto* first=map.keys+slots_+state.down_slots+state.limit;
                cuda::check(cudaMemsetAsync(first,0xff,(slots-state.limit)*sizeof(int),stream));
            }
            if (device && (grow || slots<state.limit)) {
                state.limit=slots;
                auto* limit=&device_map_.data<codec::PullMap::State>()->limit;
                cuda::check(cudaMemcpyAsync(limit,&state.limit,sizeof(int),cudaMemcpyHostToDevice,stream));
            }
            return;
        }
        auto* cpu=host_map_.data();
        auto* gpu=device_map_.data();
        if (device) {
            state.limit=slots;
            state.hand=state.down_hand=0;
            if (loans_ && ctx) loans_->publish(ctx->keys);
            else directory_.export_rows({cpu,blocks*256});
            cuda::check(cudaMemcpyAsync(gpu,cpu,map_bytes_,cudaMemcpyHostToDevice,stream));
        } else {
            cuda::check(cudaMemcpyAsync(cpu,gpu,map_bytes_,cudaMemcpyDeviceToHost,stream));
            cuda::check(cudaStreamSynchronize(stream));
            directory_.import_rows({cpu,blocks*256});
        }
        pulling_=device;
    }

    void fetch(int layer,const Workspace& w,int rows,cudaStream_t stream,const Context& ctx) {
        codec::PullMap map{device_map_.data(),blocks*256};
        const auto& e=weights_.layers[layer].experts;
        codec::PullBank bank{projection(0),pitch_,slot_bytes_,e[0].data,e[1].data,e[2].data,
                             ctx.keys,ctx.kv_bank_words()*sizeof(float),
                             SweepSpace::plane_count(ctx.segment),work_,work_slots_,pitch_-slots_};
        bank.loan=loan_layout_;
        if (mixed_)
            for (int p=0;p<3;++p) bank.packed[p]=unsigned(weights_.layers[layer].expert_stride(p));
        constexpr int stride=sizeof(cuda::Routes)/sizeof(int);
        const bool last=layer+1==ctx.segment.end;
        if (gates_ && offer_gates_ && rows==1)
            codec::pull_gates(map,bank,layer,w.top->ids,w.slots,last,
                              activations_.data<codec::GateTask>(),w.x,stream);
        else codec::pull_experts(map,bank,layer,256,w.top->ids,stride,rows,w.slots,last,stream);
        if (last)
            cuda::check(cudaMemcpyAsync(host_map_.data(),&map.state->counters,sizeof(map.state->counters),
                                        cudaMemcpyDeviceToHost,stream));
    }
    void finish_gates(const Workspace& w,cudaStream_t stream) {
        if (gates_ && offer_gates_)
            codec::finish_gates({device_map_.data(),blocks*256},activations_.data<codec::GateTask>(),
                                w.slots,w.hidden,w.up,stream);
    }
    codec::PullMap::Counters meter() const {
        return map_bytes_?host_map_.data<codec::PullMap::State>()->counters:moves_.counters;
    }

    bool sweeping() const { return borrowers_!=0; }
    void enter(int layer) { directory_.enter(layer); }
    void leave(int layer) { directory_.leave(layer); }

    // Mixed IQ keeps a resident prefix. Its single reader can borrow every
    // transient slot above one layer, then return them before decode.
    // Other layouts keep half for recent experts. Concurrent lanes
    // park disjoint residuals in the three projection tails, even when
    // their arithmetic tiles differ. No allocations on a context switch.
    unsigned plan_sweep(unsigned tile,int lanes,const Context& state) {
        const int context=state.capacity;
        if ((elastic_ || mixed_loans_) && lanes==1) {
            space_={unsigned(context),unsigned(slots_),SweepSpace::plane_count(state.segment),state.kv_pitch(),
                    state.kv_bank_words()-state.physical*state.kv_pitch(),slot_bytes_,loan_layout_.bytes};
            const auto loans=space_.lend(0,work_slots_);
            if (!map_bytes_ && !max_cpu_ && loans) spill_.assign(blocks*256+loans,-1);
            return tile;
        }
        if (slots_<=256) return 0;
        size_t per_bank=(slots_-256)*slot_bytes_;
        if (!mixed_) per_bank/=2;
        if (lanes==1) return unsigned(1+3*(per_bank/(tile*residual_bytes)))*tile;
        // The two parked readers occupy distinct projections. The larger
        // request sets the common slot loan. Leave two layers live when the
        // bank permits and keep the existing half-spare rule on small cards.
        if (map_bytes_ && lanes==2 && slots_>2*256)
            per_bank=std::max<size_t>(per_bank,(slots_-2*256)*slot_bytes_);
        const int groups=(lanes+2)/3;
        span_=std::min(context,int(per_bank/(groups*tile*residual_bytes))*int(tile));
        return span_;
    }

    unsigned sweep_limit(unsigned start,unsigned remaining,unsigned tile,unsigned fallback) const {
        return space_.capacity?space_.limit(start,remaining,tile,mixed_loans_):fallback;
    }

    // A single lane can keep the last tile in the normal workspace.
    // Resumable sweeps release that workspace to peers between layers.
    class Sweep {
        ExpertCache& cache_;
        float*& row_;
        float* original_;
        float* keys_;
        const int tile_,plane_,last_,in_kv_,rows_;
        const size_t stride_;
        const unsigned stripes_;
        cudaStream_t stream_;
        const int exceptions_=std::uncaught_exceptions();

        // Both directions run on the consumer stream. The host directory
        // has already invalidated every decode loan before the first write.
        void transfer(int i,bool save) const {
            const auto& space=cache_.space_;
            auto* tail=keys_+space.stripe_offset(i,tile_,stripes_);
            const auto width=stride_/stripes_;
            if (save) cuda::check(cudaMemcpy2DAsync(tail,space.bytes(),original_,width,
                                                    width,stripes_,cudaMemcpyDeviceToDevice,stream_));
            else cuda::check(cudaMemcpy2DAsync(original_,width,tail,space.bytes(),
                                               width,stripes_,cudaMemcpyDeviceToDevice,stream_));
        }
    public:
        Sweep(ExpertCache& cache,Workspace& w,int n,int tile,float* keys,unsigned end,cudaStream_t stream,
              bool parkable=true,unsigned retained=0)
            : cache_(cache),row_(w.residual),original_(row_),keys_(keys),tile_(tile),
              plane_(std::countr_one(cache.borrowers_)),last_(cache.span_ && parkable?-1:(n-1)/tile),
              in_kv_(cache.space_.capacity?std::min(last_,int(cache.space_.tail(end,tile))):0),
              rows_(last_<0?plane_/3*cache.span_+n:(last_-in_kv_+2)/3*tile),stride_(tile*residual_bytes),
              stripes_(cache.mixed_loans_ ? cache.space_.stripes(end,tile,last_+1) : 0),stream_(stream) {
            // Address from the bank end. A new peer can grow the loan by
            // rebuilding only the host directory, without moving live rows.
            const int loan=stripes_ ? 0 : int((rows_*residual_bytes+cache_.slot_bytes_-1)/cache_.slot_bytes_);
            if (!cache_.borrowers_ || loan>cache_.loan_) {
                if (cache_.borrowers_) cache_.directory_.end_sweep(cache_.loan_);
                cache_.loan_=loan;
                cache_.ahead_=cache_.overlap_ && !cache_.span_ && n>=cache_.ahead_rows_ && n%tile!=1 && cache_.slots_-loan>=512;
                // A striped residual may touch all planes. Retire that directory.
                if (cache_.loans_)
                    cache_.loans_->resume(cache_.space_,keys,stripes_?cache_.space_.capacity:end,in_kv_,stride_,retained);
                if (!cache_.panels_ || !cache_.panels_->begin(n,loan,stream))
                    cache_.directory_.begin_sweep(loan,cache_.ahead_,cache_.recycle_single_ && last_==0);
            }
            cache_.borrowers_|=1u<<plane_;
            // For multiple tiles layer 1 still needs the shared input slab.
            // Only an independent CPU slab can be used by parked readers.
            cache_.first_host_layer_=last_<0 && !cache_.host_slab_ ? blocks : last_>0 ? 2 : 1;
        }
        Sweep(const Sweep&)=delete;
        ~Sweep() {
            park();
            cache_.borrowers_&=~(1u<<plane_);
            // Unwinding retires the streamed runtime. Do not restore
            // directory links or panel identities from a failed sweep.
            if (std::uncaught_exceptions()>exceptions_) return;
            if (!cache_.borrowers_) {
                cache_.first_host_layer_=blocks;
                cache_.whole_=cache_.ahead_=false;
                if (cache_.rolling()) {
                    cache_.bytes+=cache_.panels_->uploaded;
                    cache_.prefetch_bytes+=cache_.panels_->uploaded;
                    cache_.panels_->finish();
                } else cache_.directory_.end_sweep(cache_.loan_);
            }
        }
        void park() { row_=original_; }
        void save(int i) const { if (stripes_) transfer(i,true); }
        void select(int i,bool fresh=false) {
            if (stripes_) {
                if (!fresh) transfer(i,false);
                return;
            }
            if (i==last_) { park(); return; }
            if (i<in_kv_) {
                row_=keys_+cache_.space_.offset(i,tile_);
                return;
            }
            i-=in_kv_;
            int bank=(last_<0?plane_:i)%3;
            auto* end=cache_.projection(bank)+cache_.slots_*cache_.slot_bytes_;
            row_=reinterpret_cast<float*>(end-rows_*residual_bytes+(last_<0?i:i/3)*stride_);
        }
    };

    void step(bool device,cudaStream_t stream,unsigned end,const Context& ctx,unsigned pool_end) {
        if (panels_) panels_->release(stream);
        if (device && gates_) {
            // Read only a completed counter snapshot. Never wait for a
            // queued pipeline stage merely to update the scheduling policy.
            if (decode_.sample()) {
                const auto ready=cudaStreamQuery(stream);
                if (ready==cudaSuccess) {
                    const auto c=meter();
                    decode_.observe(c.host_gates,c.late_gates);
                } else if (ready!=cudaErrorNotReady) cuda::check(ready);
            }
            if (!device_only()) gates_->wake();
        }
        phase(device,stream,pool_end?pool_end:end,&ctx,pool_end?unsigned(ctx.physical):0);
        // A single tile on a multi-GPU pipeline bypasses Sweep.
        if (!device && loans_ && !sweeping()) loans_->resume(space_,ctx.keys,end);
    }
    bool local(int layer,int resident) const { return layer<resident || rolling(); }

    // In a single-lane sweep, all tiles of layer i use the same map.
    // Preparing i+1 touches only the other 256 slots. The D2H fence at
    // retirement is also the last consumer of i before i+2 can reuse it.
    void issue(int layer,int end,int rows) {
        if (issued_<0) {
            count_=directory_.fill(layer,mapping_,missing_);
            if (loans_) count_=loans_->reclaim(layer,{missing_,size_t(count_)},payload(layer));
            missing_layers+=count_!=0;
            const auto sent=count_*payload(layer);
            bytes+=sent;
            prefetch_bytes+=sent;
            issued_=0;
        }
        // Distribute the next layer over the current tiles. One long queue
        // of compute followed by all its transfers can serialize on WDDM.
        const int target=int((3LL*count_*end+rows-1)/rows);
        while (issued_<target) {
            const int p=issued_/count_, first=issued_%count_;
            const int batch=std::min(count_-first,stripe_?stripe_:target-issued_);
            send(layer,p,{missing_+first,size_t(batch)});
            issued_+=batch;
        }
        if (end==rows) {
            uploaded_.record(copy_);
            issued_=-1;
        }
    }

    void advance(int layer,int end,int rows) {
        if (!whole_ || layer+1>=whole_end_) return;
        if (issued_<0) routes_ready_.wait();
        issue(layer+1,end,rows);
    }

    void cancel_layer(int layer,cudaStream_t main) {
        if (rolling()) return panels_->cancel(main);
        // Finish the advertised slots before another request inherits them.
        if (issued_>=0) {
            issue(layer+1,1,1);
            uploaded_.after(main);
        }
        leave(layer);
    }

    void begin_layer(int layer,int resident,const Workspace& w,cudaStream_t main) {
        if (rolling()) return panels_->enter(layer,main);
        const int first=std::max(2,resident);
        whole_=ahead_ && layer>=first && layer<whole_end_;
        if (!whole_) { enter(layer); return; }
        if (layer==first) {
            uploaded_.wait();
            routes_ready_.record(main);
            routes_ready_.after(copy_);
            issue(layer,1,1);
        }
        uploaded_.after(main);
        cuda::check(cudaMemcpyAsync(w.slots,mapping_,256*sizeof(int),cudaMemcpyHostToDevice,main));
        routes_ready_.record(main);
    }

    void sample(const cuda::Routes* routes,int rows,cudaStream_t main) { panels_->sample(routes,rows,main); }

    void end_layer(int layer,const Workspace& w,int last,cudaStream_t main) {
        if (rolling()) return panels_->retire(layer,main);
        if (!whole_) { leave(layer); return; }
        // Sample the real final tile for the transition back to generation.
        cuda::check(cudaMemcpyAsync(host_top_,w.top,last*sizeof(cuda::Routes),cudaMemcpyDeviceToHost,main));
        downloaded_.record(main);
        downloaded_.wait();
        directory_.finish(layer,{host_top_,size_t(last)});
        whole_=false;
    }

    // This dependency protects prior consumers of any slot on the main stream.
    // While the CPU inspects the route, the GPU can compute the shared expert.
    void start(const Workspace& w,int n,cudaStream_t main) {
        if (whole_) return;
        routes_ready_.record(main);
        routes_ready_.after(copy_);
        cuda::check(cudaMemcpyAsync(host_top_,w.top,n*sizeof(cuda::Routes),cudaMemcpyDeviceToHost,copy_));
        cpu_input_=max_cpu_ && n==1 ? activations_.data<float>() :
                   n==2 && host_slab_ && !sweeping() ? reinterpret_cast<float*>(host_slab_) : nullptr;
        if (cpu_input_) {
            cpu_output_=cpu_input_+n*width;
            cuda::check(cudaMemcpyAsync(cpu_input_,w.x,n*width*sizeof(float),cudaMemcpyDeviceToHost,copy_));
        }
        downloaded_.record(copy_);
    }

    void resolve(int layer,const Workspace& w,int n,std::byte* ple,cudaStream_t main) {
        if (whole_) { ++layers; return; }
        downloaded_.wait();
        std::array<bool,256> bypass{};
        jobs_=0;
        if (cpu_input_) choose_cpu(layer,n,bypass);
        // A CPU-owned expert needs no slot. Filter resident and recoverable
        // experts before binding, so a bypass never evicts useful GPU data.
        if (batch_ && layer>=first_host_layer_ && n>=17) {
            auto* pool=gates_?gates_->available():cpu_.get();
            auto resident=[&](int id) { return directory_.slot(layer,id)>=0 || (loans_ && loans_->loan_slot(layer,id)>=0); };
            if (pool && batch_->prepare(weights_.layers[layer],w,{host_top_,size_t(n)},
                                        bypass,resident,host_slab_?host_slab_:ple,main)) {
                downloaded_.record(main);
                prefill_pool_=pool;
                cpu_picks+=batch_->picks();
            }
        }
        int evicted[256];
        const auto size=payload(layer);
        count_=directory_.bind(layer,{host_top_,size_t(n)},mapping_,missing_,bypass,moves_.limit?evicted:nullptr,size);
        if (count_ && moves_.limit) exchange(layer,evicted);
        if (loans_ && count_)
            count_=loans_->reclaim(layer,{missing_,size_t(count_)},size);
        ++layers;
        missing_layers+=count_+jobs_>0 || prefill_pool_;
        bytes+=count_*size;
        if (prefill_pool_) {
            if (map_bytes_) send(layer,0,{missing_,size_t(count_)});
            downloaded_.wait();
            batch_->submit(*prefill_pool_);
            if (!map_bytes_) send(layer,0,{missing_,size_t(count_)});
        }
        cuda::check(cudaMemcpyAsync(w.slots,mapping_,(n==1?8:256)*sizeof(int),cudaMemcpyHostToDevice,copy_));
    }

    void send(int layer,int p,std::span<const int> ids) {
        const int count=int(ids.size());
        if (map_bytes_) {
            const auto* source=weights_.layers[layer].experts[p].data;
            auto* dest=projection(p);
            const auto row=mixed_ ? weights_.layers[layer].expert_stride(p) : slot_bytes_;
            for (int i=0;i<count;) {
                const int id=ids[i], slot=directory_.slot(layer,id);
                int n=1;
                while (i+n<count && ids[i+n]==id+n && directory_.slot(layer,id+n)==slot+n) ++n;
                if (row!=slot_bytes_ && n>1)
                    cuda::check(cudaMemcpy2DAsync(dest+slot*slot_bytes_,slot_bytes_,source+id*row,row,
                                                 row,n,cudaMemcpyHostToDevice,copy_));
                else
                    cuda::check(cudaMemcpyAsync(dest+slot*slot_bytes_,source+id*row,n*row,
                                               cudaMemcpyHostToDevice,copy_));
                i+=n;
            }
            return;
        }
        for (int i=0;i<count;i+=stripe_)
            upload(layer,p,ids.subspan(i,std::min(stripe_,count-i)));
    }

    // All remaining uploads can overlap both phases of host work.
    void finish_prefill(int layer) {
        if (!prefill_pool_) return;
        std::span<const int> pending{missing_,size_t(count_)};
        if (!stagers_) {
            send(layer,2,pending);
            return batch_->down(*prefill_pool_);
        }
        // Keep the copy queue fed while the CPU finishes Gate/Up. Start
        // Down at the first ready stripe and overlap all remaining uploads.
        while (!pending.empty() && !prefill_pool_->ready()) {
            const auto part=pending.first(std::min(pending.size(),size_t(stripe_)));
            upload(layer,2,part);
            pending=pending.subspan(part.size());
        }
        batch_->down(*prefill_pool_);
        send(layer,2,pending);
    }

    // Gate, up, down each wait only for their own projection. The next
    // DMA can then overlap the previous projection on the compute stream.
    void stage(int layer,int p,cudaStream_t main) {
        if (whole_ || (p && !count_)) return;
        const std::span<const int> all{missing_,size_t(count_)};
        if (!prefill_pool_ || p==1) send(layer,p,all);
        uploaded_.record(copy_);
        uploaded_.after(main);
    }

    void join(const Workspace& w,cudaStream_t main) {
        if (prefill_pool_) {
            batch_->finish(*prefill_pool_,w.routed,main,copy_);
            prefill_pool_=nullptr;
        }
        if (!jobs_) return;
        cpu_->wait();
        for (int i=0;i<jobs_;++i) {
            int pos=width*picks_[i];
            cuda::check(cudaMemcpyAsync(w.routed+pos,cpu_output_+pos,
                                       width*sizeof(float),cudaMemcpyHostToDevice,main));
        }
    }
};
}
