#pragma once

#include "backends/memory.hpp"
#include <algorithm>
#include <array>
#include <cstdio>

namespace ae::cuda {

// Sample existing pinned uploads. The loader already waits for every
// transfer before exposing the weights, so finish() needs no new fence.
class UploadTiming {
    struct Sample {
        cudaEvent_t begin{},end{};
        std::size_t bytes=0;
    };
    std::array<Sample,3> samples_{};
    unsigned count_=0;

    bool supported(cudaError_t status) {
        if (status==cudaErrorNotSupported || status==cudaErrorNotReady) {
            enabled=false;
            return false;
        }
        check(status);
        return true;
    }

    void release() {
        while (count_) {
            auto& s=samples_[--count_];
            cudaEventDestroy(s.begin);
            if (s.end) cudaEventDestroy(s.end);
        }
    }

public:
    bool enabled;
    explicit UploadTiming(bool active=false):enabled(active) {}
    UploadTiming(const UploadTiming&)=delete;
    ~UploadTiming() { release(); }

    void measure(std::size_t bytes,cudaStream_t stream,auto copy) {
        if (!enabled || count_==samples_.size() || bytes<(4u<<20)) return copy();
        auto& s=samples_[count_];
        if (!supported(cudaEventCreate(&s.begin))) return copy();
        ++count_;
        if (!supported(cudaEventCreate(&s.end)) || !supported(cudaEventRecord(s.begin,stream))) return copy();
        s.bytes=bytes;
        copy();
        supported(cudaEventRecord(s.end,stream));
    }

    double finish() {
        // Avoid treating one cold transfer as a stable link measurement.
        std::array<double,3> rates{};
        if (enabled && count_==samples_.size()) for (unsigned i=0;i<count_;++i) {
            const auto& s=samples_[i];
            float ms;
            if (!supported(cudaEventElapsedTime(&ms,s.begin,s.end)) || !(ms>0)) {
                rates={};
                break;
            }
            rates[i]=s.bytes/(ms*1e6);
        }
        release();
        std::sort(rates.begin(),rates.end());
#ifdef AE_LAYER_TIMING
        if (enabled) {
            int device;
            check(cudaGetDevice(&device));
            std::fprintf(stderr,"ae.expert.link.gbps,%d,%.3f,%.3f,%.3f\n",device,rates[0],rates[1],rates[2]);
        }
#endif
        return rates[1];
    }
};

} // namespace ae::cuda
