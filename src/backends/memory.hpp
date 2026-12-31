#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <stdexcept>

namespace ae::cuda {
inline void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

struct Stream {
    cudaStream_t handle{};
    Stream() { check(cudaStreamCreateWithFlags(&handle,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
    Stream(const Stream&) = delete;
    operator cudaStream_t() const { return handle; }
    void wait() const { check(cudaStreamSynchronize(handle)); }
};

class Event {
    cudaEvent_t event_{};
public:
    Event() { check(cudaEventCreateWithFlags(&event_,cudaEventDisableTiming)); }
    Event(const Event&)=delete;
    ~Event() { cudaEventDestroy(event_); }
    void record(cudaStream_t s) { check(cudaEventRecord(event_,s)); }
    void after(cudaStream_t s) const { check(cudaStreamWaitEvent(s,event_,0)); }
    void wait() const { check(cudaEventSynchronize(event_)); }
};

class Graph {
    cudaGraphExec_t exec_{};
public:
    Graph() = default;
    Graph(const Graph&) = delete;
    ~Graph() { if (exec_) cudaGraphExecDestroy(exec_); }

    template<class F>
    void record(cudaStream_t s,F&& body) {
        cudaGraph_t graph{};
        check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        try {
            body();
        } catch (...) {
            cudaStreamEndCapture(s,&graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        check(cudaStreamEndCapture(s,&graph));
        auto result=cudaGraphInstantiateWithFlags(&exec_,graph,0);
        cudaGraphDestroy(graph);
        check(result);
    }

    explicit operator bool() const { return exec_!=nullptr; }
    void launch(cudaStream_t s) const { check(cudaGraphLaunch(exec_,s)); }
};

template<bool Pinned>
class Allocation {
    void* ptr_ = nullptr;
public:
    explicit Allocation(size_t bytes) {
        if (bytes) check(Pinned ? cudaMallocHost(&ptr_,bytes) : cudaMalloc(&ptr_,bytes));
    }
    ~Allocation() {
        if (ptr_) Pinned ? cudaFreeHost(ptr_) : cudaFree(ptr_);
    }
    Allocation(const Allocation&) = delete;
    template<class T=std::byte> T* data() const { return static_cast<T*>(ptr_); }
};
using Buffer = Allocation<false>;
using Pinned = Allocation<true>;
}
