#pragma once

#include <charconv>
#include <cstdio>
#include <string_view>
#include <vector>

namespace ae::load_progress {
// Only ae serve opts in, before starting any loader threads. Each message is
// one stdio operation so independent devices can report to the same pipe.
inline bool enabled=false;

inline void prepare() {
    if (enabled) std::fputs("{\"ae_load\":\"prepare\"}\n",stderr);
}
inline void ready() {
    if (enabled) std::fputs("{\"ae_load\":\"ready\"}\n",stderr);
}
inline void layers(int gpu,int begin,int end,int done=0) {
    if (!enabled || (done%2 && done!=end-begin)) return;
    std::fprintf(stderr,"{\"ae_load\":\"layers\",\"gpu\":%d,\"begin\":%d,\"end\":%d,\"done\":%d}\n",
                 gpu,begin,end,done);
}

// Shard order need not match layer order. Count a block only after its last
// required tensor is submitted, including any file-backed expert descriptors.
class Tensors {
    int gpu_,begin_,end_,done_=0;
    unsigned long long bytes_=0,total_=0,tick_=0;
    std::vector<unsigned> pending_;
    unsigned* block(std::string_view name) {
        if (pending_.empty() || !name.starts_with("blk.")) return nullptr;
        int i=-1;
        std::from_chars(name.data()+4,name.data()+name.size(),i);
        return i>=begin_ && i<end_ ? &pending_[i-begin_] : nullptr;
    }
public:
    Tensors(int gpu,int begin,int end)
        :gpu_(gpu),begin_(begin),end_(end),pending_(enabled ? end-begin : 0) {}
    void expect(const auto& tensor) {
        total_+=tensor.bytes;
        if (auto* n=block(tensor.name)) ++*n;
    }
    void submit(const auto& tensor) {
        if (!total_) return;
        if (auto* n=block(tensor.name); n && --(*n)==0) layers(gpu_,begin_,end_,++done_);
        // Logical GGUF size, including file views. A large tensor can cross
        // several thresholds but only its actual submission is reported.
        bytes_+=tensor.bytes;
        const auto tick=40*bytes_/total_;
        if (tick==tick_) return;
        tick_=tick;
        std::fprintf(stderr,"{\"ae_load\":\"bytes\",\"gpu\":%d,\"begin\":%d,\"end\":%d,"
                            "\"bytes\":%llu,\"total\":%llu}\n",gpu_,begin_,end_,bytes_,total_);
    }
};
}
