#pragma once
#include "backends/memory.hpp"
#include <chrono>
#include <functional>
#include <string>
#include <vector>

namespace ae::bench {
using cuda::check;

struct Clock {
    cudaEvent_t e;
    Clock() { check(cudaEventCreate(&e)); }
    ~Clock() { cudaEventDestroy(e); }
    Clock(const Clock&)=delete;
    void record(cudaStream_t stream) { check(cudaEventRecord(e,stream)); }
    double since(const Clock& begin) const {
        float ms;
        check(cudaEventElapsedTime(&ms,begin.e,e));
        return ms*1000;
    }
};

struct Trial {
    std::string name;
    std::function<void(float*)> run;
    std::vector<double> us,restore_us;
};

template<class T>
std::vector<T> read(const T* src,size_t count,cudaStream_t s) {
    std::vector<T> host(count);
    if (!count) return host;
    check(cudaMemcpyAsync(host.data(),src,count*sizeof(T),cudaMemcpyDeviceToHost,s));
    check(cudaStreamSynchronize(s));
    return host;
}

// Rotate the starting implementation. Stateful kernels get fresh copies
// immediately before each sample, measuring that work on a separate span.
inline void measure_trials(std::vector<Trial>& trials,float* dst,int rounds,cudaStream_t s,
                           const std::function<void()>& restore={}) {
    std::vector<Clock> events(rounds*trials.size()*(restore?2:1)+1);
    // D2H validation on the preceding operator can drop GPU clocks.
    const auto until=std::chrono::steady_clock::now()+std::chrono::milliseconds(20);
    do {
        for (int i=0;i<2;++i) for (auto& t:trials) {
            if (restore) restore();
            t.run(dst);
        }
        check(cudaStreamSynchronize(s));
    } while (std::chrono::steady_clock::now()<until);

    size_t tick=0;
    for (int i=0;i<rounds;++i) for (size_t j=0;j<trials.size();++j) {
        if (restore) {
            events[tick++].record(s);
            restore();
        }
        events[tick++].record(s);
        trials[(j+i)%trials.size()].run(dst);
    }
    events.back().record(s);
    check(cudaStreamSynchronize(s));
    tick=0;
    for (int i=0;i<rounds;++i) for (size_t j=0;j<trials.size();++j,++tick) {
        auto& t=trials[(j+i)%trials.size()];
        if (restore) {
            t.restore_us.push_back(events[tick+1].since(events[tick]));
            ++tick;
        }
        t.us.push_back(events[tick+1].since(events[tick]));
    }
}

} // namespace ae::bench
