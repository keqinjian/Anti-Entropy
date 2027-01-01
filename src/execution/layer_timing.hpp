#pragma once
#include "backends/memory.hpp"
#include "codec/matrix_path.cuh"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace ae::qwen::detail {

// Reuse one tile of events per stage. Drain at existing stream fences.
// A queued tile must never block its successor just to recycle markers.
class LayerTiming {
#ifdef AE_LAYER_TIMING
    using Clock=std::chrono::steady_clock;
    struct Stamp {
        cudaEvent_t event{};
        Stamp() { cuda::check(cudaEventCreate(&event)); }
        ~Stamp() { cudaEventDestroy(event); }
        Stamp(const Stamp&)=delete;
    };
    struct Projection {
        int n=0,m=0;
        bool packed=false,cached=false;
        cuda::MatrixPath path{},output{};
        cuda::RoutedMath expert{};
    };
    static constexpr int cuts=11;
    std::array<Projection,40> paths_;
    std::array<Stamp,40*cuts> events_;
    std::array<cudaEvent_t,40*cuts> stamps_;
    int used_=0,device_=0,first_=0,start_=0,rows_=0,verify_=0;
    bool enabled_=false;
    Clock::time_point started_;

    static double elapsed(cudaEvent_t a,cudaEvent_t b) {
        float ms;
        cuda::check(cudaEventElapsedTime(&ms,a,b));
        return 1000.*ms;
    }
    void drain(double wait_us) {
        const auto wall=std::chrono::duration<double,std::micro>(Clock::now()-started_).count();
        const auto span=elapsed(stamps_[0],stamps_[used_-1]);
        std::fprintf(stderr,"ae.layer.tile.us,%d,%d,%d,%d,%d,%.2f,%.2f,%.2f\n",
                     device_,start_,rows_,first_,first_+used_/cuts,span,wall,wait_us);
        for (int i=0;i<used_;i+=cuts) {
            auto* t=stamps_.data()+i;
            char line[384];
            int pos=std::snprintf(line,sizeof line,"ae.layer.us,%d,%d,%d,%d",device_,start_,rows_,first_+i/cuts);
            for (int j=1;j<cuts;++j)
                pos+=std::snprintf(line+pos,sizeof line-pos,",%.2f",elapsed(t[j-1],t[j]));
            const auto& p=paths_[i/cuts];
            if (!p.n) {
                std::fprintf(stderr,"%s\n",line);
                continue;
            }
            static constexpr const char* layout[]={"original","rows","columns","half","pair","q8_digits"};
            static constexpr const char* expert[]={"fp32","f16","i8","i8x2","i8x3","i8x4"};
            const auto out=p.output.layout==cuda::Layout::q8_digits ? cuda::q8_name(p.output.q8) :
                                                                     layout[int(p.output.layout)];
            std::fprintf(stderr,"%s\nae.layer.path,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%s,%s,%s,%d\n",
                         line,device_,start_,rows_,first_+i/cuts,p.n,p.m,p.packed,p.cached,p.path.retained,
                         layout[int(p.path.layout)],p.path.layout==cuda::Layout::q8_digits ? cuda::q8_name(p.path.q8) : "-",
                         expert[int(p.expert)],out,p.output.retained);
        }
        used_=0;
    }
public:
    static bool trace_short(int n) {
        static const bool sample=std::getenv("AE_SHORT_SAMPLE")!=nullptr;
        return sample && (n==2 || n==3);
    }
    void begin(int rows,bool eager=false) {
        enabled_=rows>=32 || (eager && trace_short(rows));
        if (!enabled_) return;
        if (used_) {
            const auto status=cudaEventQuery(stamps_[used_-1]);
            if (status==cudaErrorNotReady) {
                std::fprintf(stderr,"ae.layer.skip,%d,%d\n",device_,rows);
                enabled_=false;
                return;
            }
            cuda::check(status);
            drain(-1);
        }
        paths_.fill({});
        started_=Clock::now();
    }
    // Read the actual Q or QKVZ dispatch before the next dense projection.
    template<class Matrix> void projection(const Matrix& m,int n) {
        if (!enabled_) return;
        auto& p=paths_[used_/cuts];
        p={n,m.rows,m.format==cuda::Encoding::Q8x4,m.expanded!=nullptr};
        if (m.dense && m.dense->enabled()) p.path=cuda::last_projection;
    }
    template<class Matrix> void output(const Matrix& m,const void* half) {
        if (!enabled_ || !m.dense || !m.dense->enabled()) return;
        // GDN may emit FP16 directly and bypass Dense::multiply.
        paths_[used_/cuts].output=half ? cuda::MatrixPath{cuda::Layout::half,m.expanded!=nullptr}
                                       : cuda::last_projection;
    }
    void experts(cuda::RoutedMath math) {
        if (enabled_) paths_[used_/cuts].expert=math;
    }
    // Reuse a timestamp for omitted work, without launching empty events.
    void mark(cudaStream_t stream,int skipped=0) {
        if (!enabled_) return;
        const auto stamp=events_.at(used_).event;
        cuda::check(cudaEventRecord(stamp,stream));
        do stamps_.at(used_++)=stamp; while (skipped--);
    }
    void finish(int device,int first,int last,int start,int rows) {
        if (!enabled_) return;
        enabled_=false;
        if (used_!=(last-first)*cuts) throw std::logic_error("prefill timing markers out of sync");
        device_=device;
        first_=first;
        start_=start;
        rows_=rows;
    }
    // Time actual single-stage replays, leaving the captured graph intact.
    // A pending prefill owns the stamps until its normal fence.
    void launch(const cuda::Graph& graph,cudaStream_t s,int start,int rows) {
        if (!rows || used_) return graph.launch(s);
        start_=start;
        verify_=rows;
        cuda::check(cudaEventRecord(events_[0].event,s));
        graph.launch(s);
        cuda::check(cudaEventRecord(events_[1].event,s));
    }
    void head(cudaStream_t s) {
        if (verify_) cuda::check(cudaEventRecord(events_[2].event,s));
    }
    void wait(const cuda::Stream& stream) {
        if (verify_) {
            cuda::check(cudaEventRecord(events_[3].event,stream));
            stream.wait();
            auto span=[&](int i) { return elapsed(events_[i].event,events_[i+1].event); };
            std::fprintf(stderr,"ae.verify.us,%d,%d,%.2f,%.2f,%.2f\n",start_,verify_,span(0),span(1),span(2));
            verify_=0;
            return;
        }
        if (!used_) return stream.wait();
        const auto before=Clock::now();
        stream.wait();
        drain(std::chrono::duration<double,std::micro>(Clock::now()-before).count());
    }
#else
public:
    void wait(const cuda::Stream& stream) { stream.wait(); }
    static constexpr bool trace_short(int) { return false; }
    void begin(int,bool=false) {}
    template<class Matrix> void projection(const Matrix&,int) {}
    template<class Matrix> void output(const Matrix&,const void*) {}
    void experts(cuda::RoutedMath) {}
    void launch(const cuda::Graph& graph,cudaStream_t s,int,int) { graph.launch(s); }
    void head(cudaStream_t) {}
    void mark(cudaStream_t,int=0) {}
    void finish(int,int,int,int,int) {}
#endif
};

} // namespace ae::qwen::detail
