#pragma once

#include <algorithm>
#include <atomic>
#ifdef AE_QWEN_OBSERVE
#include "core/worker_timing.hpp"
#include <chrono>
#endif
#include <exception>
#include <functional>
#include <memory>
#include <semaphore>
#include <thread>
#include <vector>

namespace ae {

struct Crew { unsigned begin=0,end=0; };

// The caller participates as the first worker. A dispatch does not return while a
// helper can still access its input spans, even when the backing read failed.
class Workers {
    using Task=std::function<void(unsigned)>;
    struct Helper {
        const Task* task=nullptr;
        std::exception_ptr error;
        std::binary_semaphore start{0}, done{0};
        std::thread thread;

        explicit Helper(unsigned id):thread([this,id] {
            for (;;) {
                start.acquire();
                if (!task) return;
                try { (*task)(id); }
                catch (...) { error=std::current_exception(); }
                done.release();
            }
        }) {}
        ~Helper() {
            task=nullptr;
            start.release();
            thread.join();
        }
    };
    std::vector<std::unique_ptr<Helper>> helpers_;
public:
    explicit Workers(unsigned count) {
        for (unsigned i=1; i<count; ++i) helpers_.push_back(std::make_unique<Helper>(i));
    }
    unsigned size() const { return 1+unsigned(helpers_.size()); }

    void run(const Task& task,Crew team={}) {
        const auto end=team.end?team.end:size();
#ifdef AE_QWEN_OBSERVE
        using Clock=std::chrono::steady_clock;
        const bool parallel=team.begin+1<end;
        const auto started=parallel && worker_timing::dispatch?Clock::now():Clock::time_point{};
#endif
        for (auto i=team.begin+1;i<end;++i) {
            auto& h=*helpers_[i-1];
            h.error=nullptr;
            h.task=&task;
            h.start.release();
        }
#ifdef AE_QWEN_OBSERVE
        if (parallel && worker_timing::dispatch)
            *worker_timing::dispatch+=std::chrono::duration<double,std::milli>(Clock::now()-started).count();
#endif
        std::exception_ptr error;
        try { task(team.begin); }
        catch (...) { error=std::current_exception(); }
#ifdef AE_QWEN_OBSERVE
        const auto joining=parallel && worker_timing::join?Clock::now():Clock::time_point{};
#endif
        for (auto i=team.begin+1;i<end;++i) {
            auto& h=*helpers_[i-1];
            h.done.acquire();
            if (h.error) error=h.error;
        }
#ifdef AE_QWEN_OBSERVE
        if (parallel && worker_timing::join)
            *worker_timing::join+=std::chrono::duration<double,std::milli>(Clock::now()-joining).count();
#endif
        if (error) std::rethrow_exception(error);
    }

    // Give each live stage one submitting thread and split the remaining
    // file readers into disjoint ranges, all within the same CPU budget.
    template<class F>
    void partition(unsigned count,F&& f) {
        const auto extra=size()-count;
        run([&](unsigned i) {
            f(i,Crew{count-1+extra*i/count,count+extra*(i+1)/count});
        },{0,count});
    }

    // The secondary loader owns helper 1 and the high-numbered readers.
    // Only after consuming its completion can the primary dispatch another
    // task to that same helper. No additional thread is needed.
    template<class F>
    void load_pair(F&& load) {
        const unsigned middle=(size()+1)/2;
        auto& helper=*helpers_.front();
        Task tail=[&](unsigned) { load(1,Crew{middle,size()}); };
        helper.error=nullptr;
        helper.task=&tail;
        helper.start.release();
        bool joined=false;
        auto reclaim=[&] {
            if (!joined && helper.done.try_acquire()) {
                joined=true;
                if (helper.error) std::rethrow_exception(helper.error);
            }
            return joined;
        };
        try {
            load(0,Crew{1,middle+1},reclaim);
        } catch (...) {
            if (!joined) helper.done.acquire();
            throw;
        }
        if (!joined) {
            helper.done.acquire();
            if (helper.error) std::rethrow_exception(helper.error);
        }
    }

    // Lend helpers to a second submitting thread. Each branch
    // can still distribute its own jobs over its disjoint part of the crew.
    void split(Crew team,unsigned helpers,auto&& main,auto&& other) {
        const auto end=team.end?team.end:size();
        // run() assigns consecutive helpers. The second leader takes the
        // first group, the caller takes the remaining helper indices.
        const auto mid=team.begin+helpers;
        run([&](unsigned i) {
            if (i==team.begin) main(Crew{mid,end});
            else other(Crew{i,mid+1});
        },{team.begin,team.begin+2});
    }

    template<class F>
    void chunks(unsigned count,F&& f,Crew team={}) {
        // A range with fewer items than workers cannot use the whole crew.
        // Keep the caller as leader and leave unused helpers asleep.
        const auto n=std::min(count,(team.end?team.end:size())-team.begin);
        if (!n) return;
        if (n==1) { f(0,count); return; }
        run([&](unsigned i) {
            const auto j=i-team.begin;
            f(count*j/n,count*(j+1)/n);
        },{team.begin,team.begin+n});
    }

    template<class F>
    void jobs(unsigned n, F&& f,Crew team={}) {
        const auto active=std::min(n,(team.end?team.end:size())-team.begin);
        if (!active) return;
        if (active==1) {
            for (unsigned i=0;i<n;++i) f(team.begin,i);
            return;
        }
        std::atomic<unsigned> next{0};
        run([&](unsigned id){
            for (;;) {
                auto i=next.fetch_add(1,std::memory_order_relaxed);
                if (i>=n) return;
                f(id,i);
            }
        },{team.begin,team.begin+active});
    }
};

} // namespace ae
