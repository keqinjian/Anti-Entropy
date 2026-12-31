#pragma once
#include "backends/memory.hpp"
#include "experts.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

namespace ae::flash::detail {

struct TimingEvent {
    cudaEvent_t event{};
    TimingEvent() { cuda::check(cudaEventCreate(&event)); }
    ~TimingEvent() { cudaEventDestroy(event); }
    TimingEvent(const TimingEvent&)=delete;
};

// Diagnostic prefill only. A pair always belongs to a single queue.
// Only copy_wait, gpu and cpu_join are disjoint parts of routed on main.
class StageTiming {
public:
    enum Kind { dma,copy_wait,gpu,cpu_join,count };
#ifdef AE_LAYER_TIMING
private:
    using Clock=std::chrono::steady_clock;
    struct Pair {
        TimingEvent first,last;
        unsigned layer=0;
        Kind kind{};
    };
    struct Sample {
        std::uint64_t bytes=0,cpu_bytes=0,experts=0,rows=0,wire=0;
        double route=0,slab=0,read=0,cpu=0,routed=0;
        std::array<double,count> time{};
        bool active=false,complete=true;
    };
    std::array<Sample,layers> samples_{};
    std::vector<Pair> pairs_;
    Pair* pending_=nullptr;
    Sample* current_=nullptr;
    unsigned used_=0,layer_=0,position_=0,window_=0;
    bool active_=false;
    Clock::time_point host_,compute_;
    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    }
public:
    explicit StageTiming(bool enabled):pairs_(enabled ? 512 : 0) {}
    void begin(bool enabled,unsigned position) {
        pending_=nullptr;
        current_=nullptr;
        active_=enabled && !pairs_.empty();
        if (!active_) return;
        ++window_;
        position_=position;
        used_=0;
        samples_={};
    }
    void enter(unsigned layer,const auto& traffic) {
        if (!active_) return;
        layer_=layer;
        current_=&samples_[layer];
        current_->active=true;
        // Rotate three or four full layers per window. Otherwise the
        // first cold layer waves can consume the entire event budget.
        current_->complete=layer%13==window_%13;
        current_->experts=traffic.experts;
        current_->rows=traffic.rows;
        current_->wire=traffic.wire;
        host_=Clock::now();
    }
    void routed() { if (current_) current_->route=elapsed(host_); }
    void prepare() { if (current_) host_=Clock::now(); }
    void available() {
        if (!current_) return;
        current_->slab+=elapsed(host_);
        host_=Clock::now();
    }
    void prepared() { if (current_) current_->read+=elapsed(host_); }
    // The helper writes only these two fields. Workers::split joins before leave.
    void compute() { if (current_) compute_=Clock::now(); }
    void computed() { if (current_) current_->cpu=elapsed(compute_); }
    void open(Kind kind,cudaStream_t stream) {
        if (!current_) return;
        // There is at most one CPU join per layer. Reserve it even when
        // the DMA queue is too fragmented to time every transfer.
        if (kind!=cpu_join && (!current_->complete || used_>=pairs_.size()-layers)) {
            current_->complete=false;
            return;
        }
        pending_=&pairs_[used_++];
        pending_->kind=kind;
        pending_->layer=layer_;
        cuda::check(cudaEventRecord(pending_->first.event,stream));
    }
    void close(cudaStream_t stream) {
        if (!pending_) return;
        cuda::check(cudaEventRecord(pending_->last.event,stream));
        pending_=nullptr;
    }
    void leave(const auto& traffic,unsigned uploads,std::uint64_t bytes) {
        if (!current_) return;
        auto& s=*current_;
        s.experts=traffic.experts-s.experts;
        s.rows=traffic.rows-s.rows;
        s.wire=traffic.wire-s.wire;
        s.cpu_bytes=s.experts*bytes;
        s.bytes=uploads*bytes;
        current_=nullptr;
    }
    void segment(unsigned layer,double us) {
        if (active_) samples_.at(layer).routed=us;
    }
    void finish(int device,unsigned rows) {
        if (!active_) return;
        active_=false;
        for (unsigned i=0;i<used_;++i) {
            const auto& p=pairs_[i];
            float ms;
            cuda::check(cudaEventElapsedTime(&ms,p.first.event,p.last.event));
            samples_[p.layer].time[p.kind]+=1000.*ms;
        }
        for (unsigned i=0;i<layers;++i) {
            const auto& s=samples_[i];
            if (!s.active) continue;
            std::fprintf(stderr,"ae.flash.stream.us,%d,%u,%u,%u,%u,%llu,%llu,%llu,%llu,%llu,"
                         "%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                         device,window_,position_,rows,i,s.bytes,s.cpu_bytes,s.experts,s.rows,s.wire,
                         s.route,s.slab,s.read,s.cpu,s.routed,s.complete?s.time[dma]:-1.,
                         s.complete?s.time[copy_wait]:-1.,s.complete?s.time[gpu]:-1.,s.time[cpu_join]);
        }
    }
#else
    void begin(bool,unsigned) {}
    void enter(unsigned,const auto&) {}
    void routed() {}
    void prepare() {}
    void available() {}
    void prepared() {}
    void compute() {}
    void computed() {}
    void open(Kind,cudaStream_t) {}
    void close(cudaStream_t) {}
    void leave(const auto&,unsigned,std::uint64_t) {}
    void segment(unsigned,double) {}
    void finish(int,unsigned) {}
#endif
};

// Stream intervals include exposed host stalls. The two host clocks overlap
// them and must not be added to them. Read events only at existing fences.
class DecodeTiming {
    using Clock=std::chrono::steady_clock;
    struct Stamp : TimingEvent {
        unsigned kind=0;
    };
    std::vector<Stamp> events_;
    unsigned used_=0;
    Clock::time_point start_;
    double wait_us_=0;
public:
    bool capturing=false;
    enum Section { h2d,hc,projection,gdn,index,attention,router,shared,routed,merge,
                   d2h,head,graph,ple,count };
    static bool enabled() {
        static const bool on=[] {
            const auto* flag=std::getenv("AE_FLASH_TIMING");
            return flag && *flag=='1';
        }();
        return on;
    }
    static bool wall() {
        static const bool on=[] {
            const auto* flag=std::getenv("AE_FLASH_TIMING");
            return flag && *flag=='w';
        }();
        return enabled() || on;
    }
    struct Interval {
        Clock::time_point last;
        explicit Interval(bool active=true):last(active && wall() ? Clock::now() : Clock::time_point{}) {}
        explicit operator bool() const { return last!=Clock::time_point{}; }
        double us() {
            if (!*this) return 0;
            const auto now=Clock::now();
            const auto elapsed=std::chrono::duration<double,std::micro>(now-last).count();
            last=now;
            return elapsed;
        }
    };
    static bool prefill() {
        static const bool enabled=[] {
            const auto* flag=std::getenv("AE_FLASH_PREFILL_TIMING");
            return flag && *flag=='1';
        }();
        return enabled;
    }
    unsigned rows=0;
#ifdef AE_LAYER_TIMING
    StageTiming stage{prefill()};
#else
    inline static StageTiming stage;
#endif
    DecodeTiming():events_(enabled() || prefill() ? 14*layers+8 : 0) {}
    void begin(cudaStream_t s,unsigned n,bool verifying=false,unsigned position=0) {
        used_=0;
        stage.begin(n>=32 && !verifying,position);
        if (events_.empty() || ((n==1 || verifying) ? !enabled() : n<32 || !prefill())) return;
        rows=n;
        start_=Clock::now();
        wait_us_=0;
        cuda::check(cudaEventRecord(events_[used_++].event,s));
    }
    void mark(cudaStream_t s,Section section) {
        if (!used_ || capturing) return;
        auto& point=events_.at(used_++);
        point.kind=section;
        cuda::check(cudaEventRecord(point.event,s));
    }
    template<class Fence> void wait(const Fence& fence) {
        if (!used_) return fence.wait();
        const auto t=Clock::now();
        fence.wait();
        wait_us_+=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
    }
    void finish(int device,unsigned first,unsigned end) {
        if (!used_) return;
        const auto wall=std::chrono::duration<double,std::micro>(Clock::now()-start_).count();
        std::array<double,count> us{};
        unsigned layer=first;
        for (unsigned i=1;i<used_;++i) {
            float ms;
            cuda::check(cudaEventElapsedTime(&ms,events_[i-1].event,events_[i].event));
            us[events_[i].kind]+=1000*ms;
            if (events_[i].kind==routed) stage.segment(layer++,1000.*ms);
        }
        std::fprintf(stderr,"%s,%d,%u,%u,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,"
                     "%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                     rows==1 ? "ae.flash.us" : rows==2 ? "ae.flash.verify.us" :
                     rows==3 ? "ae.flash.verify3.us" : "ae.flash.prefill.us",
                     device,first,end,wall,wait_us_,us[h2d],us[hc],us[projection],us[gdn],
                     us[index],us[attention],us[router],us[shared],us[routed],us[merge],
                     us[d2h],us[head],us[graph]);
        if (rows>=32) std::fprintf(stderr,"ae.flash.tile.us,%d,%u,%u,%u,%.2f\n",device,first,end,rows,us[ple]);
        stage.finish(device,rows);
        used_=0;
    }
};
} // namespace ae::flash::detail
