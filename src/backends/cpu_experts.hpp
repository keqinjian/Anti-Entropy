#pragma once
#include <cstddef>
#include <functional>
#include <memory>
#include <span>

namespace ae::cpu {
// One Qwen4 expert in native Q6_K format. order indexes the output picks
// owned by this expert, with one writer per pick.
struct ExpertJob {
    const void *gate, *up, *down;
    std::span<const int> order;
};

class ExpertPool {
public:
    explicit ExpertPool(unsigned workers);
    ~ExpertPool();
    ExpertPool(const ExpertPool&) = delete;

    // Keep weights and buffers alive until wait(). For routed jobs, pick
    // i reads x[i/8,2048] and writes y[i,2048]. A null Down projection
    // returns raw gate and up in the first 1024 elements of that row.
    void submit(std::span<const ExpertJob> jobs,const float* x,float* y);
    // Gate/up only. Pick i reads x[inputs[i],2048] and writes two [picks,512] planes.
    void submit_gates(std::span<const ExpertJob> jobs,std::span<const int> inputs,const float* x,float* y);
    // Down only. Pick i reads mid[i,512] and writes y[i,2048].
    void submit_down(std::span<const ExpertJob> jobs,const float* mid,float* y);
    bool ready() const;
    // The caller helps process any unclaimed single-phase tiles.
    void wait();
    // Retire launched workers without claiming tiles. Safe even if job
    // preparation failed before start(). Used during error/teardown only.
    void drain() noexcept;
    void run(std::span<const ExpertJob> jobs,const float* x,float* y) {
        submit(jobs,x,y);
        wait();
    }
    // Fill one upload stripe from RAM or one file handle per lane. The caller joins
    // the workers and returns only when the whole stripe is ready.
    using Read=std::function<void(unsigned lane,int id,std::byte* dst)>;
    void gather(std::span<const int> ids,const std::byte* src,std::byte* dst,std::size_t bytes,const Read& read={});
    bool uses_avx2() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
