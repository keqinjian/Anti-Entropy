#pragma once
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace ae::transport {

// Each link owns two slots. Tile i needs the preceding stage to finish i
// and the next stage to release i-2. A checkpoint fences only the head,
// so an exact prefix can be copied while every intermediate state agrees.
template<class Produce,class Receive>
bool tile_chain(unsigned workers,int count,Produce produce,Receive receive) {
    std::mutex mutex;
    std::condition_variable changed;
    std::vector<int> done(workers+1);
    std::exception_ptr failure;
    bool stopped=false;
    int fence=-1;

    auto run=[&](unsigned stage) {
        const bool last=stage==workers;
        std::unique_lock lock(mutex);
        for (int i=0;i<count;++i) {
            changed.wait(lock,[&] {
                const bool ready=stage ? done[stage-1]>i : fence!=i-1 || done.back()>=i;
                return stopped || (ready && (last || done[stage+1]>=i-1));
            });
            if (stopped) return;
            const bool checkpoint=fence==i;
            lock.unlock();
            bool pause=false, proceed=true;
            try {
                if (last) proceed=receive(i,checkpoint);
                else pause=produce(stage,i);
            } catch (...) {
                lock.lock();
                if (!failure) failure=std::current_exception();
                stopped=true;
                changed.notify_all();
                return;
            }
            lock.lock();
            if (!proceed) stopped=true;
            if (pause) fence=i;
            done[stage]=i+1;
            changed.notify_all();
            if (stopped) return;
        }
    };

    std::vector<std::jthread> threads;
    threads.reserve(workers);
    try {
        for (unsigned s=0;s<workers;++s) threads.emplace_back(run,s);
    } catch (...) {
        std::lock_guard lock(mutex);
        stopped=true;
        changed.notify_all();
        throw;
    }
    run(workers);
    threads.clear();
    if (failure) std::rethrow_exception(failure);
    return !stopped;
}

template<class Send,class Receive>
bool double_buffer(int count,Send send,Receive receive) {
    return tile_chain(1,count,[&](unsigned,int i) { send(i,i&1); return false; },
                     [&](int i,bool) { return receive(i,i&1); });
}
} // namespace ae::transport
