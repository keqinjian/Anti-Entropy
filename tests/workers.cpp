#include "core/workers.hpp"

#include <array>
#include <atomic>
#include <iostream>
#include <stdexcept>

namespace {
bool check(ae::Workers& workers,ae::Crew crew,unsigned count) {
    std::array<std::atomic<unsigned>,65> hits{};
    std::atomic<unsigned> calls{},invalid{};
    const auto available=crew.end?crew.end:workers.size();
    workers.chunks(count,[&](unsigned lo,unsigned hi) {
        ++calls;
        if (lo>=hi || hi>count) { ++invalid; return; }
        for (auto i=lo;i<hi;++i) ++hits[i];
    },crew);
    if (invalid || calls!=std::min(count,available-crew.begin)) return false;
    for (unsigned i=0;i<hits.size();++i)
        if (hits[i].exchange(0)!=(i<count ? 1u : 0u)) return false;
    calls=0;
    workers.jobs(count,[&](unsigned id,unsigned i) {
        ++calls;
        if (id<crew.begin || id>=crew.begin+std::min(count,available-crew.begin) || i>=count) {
            ++invalid;
            return;
        }
        // Work must stay on the logical lane that owns its scratch space.
        ++hits[i];
    },crew);
    if (invalid || calls!=count) return false;
    for (unsigned i=0;i<hits.size();++i)
        if (hits[i]!=(i<count ? 1u : 0u)) return false;
    return true;
}
}

int main() {
    for (unsigned count:{1u,2u,4u,8u}) {
        ae::Workers workers(count);
        for (unsigned repeat=0;repeat<8;++repeat) {
            for (unsigned items:{0u,1u,2u,3u,7u,8u,17u,64u})
                if (!check(workers,{},items)) return 1;
        }
        if (count>1) {
            // Subcrews can be active concurrently and have a nonzero leader.
            std::atomic<bool> ok{true};
            workers.partition(2,[&](unsigned,ae::Crew team) {
                for (unsigned items:{0u,1u,2u,7u,64u})
                    if (!check(workers,team,items)) ok=false;
                const auto width=team.end-team.begin;
                if (width>1) {
                    // The stage leader can lend its spare crew to a second
                    // submitter. Cover both branches while other stages run.
                    workers.split(team,width-1,[&](ae::Crew submit) {
                        if (!check(workers,submit,1)) ok=false;
                    },[&](ae::Crew readers) {
                        if (!check(workers,readers,17)) ok=false;
                    });
                    bool threw=false;
                    try {
                        workers.split(team,width-1,[&](ae::Crew submit) {
                            workers.jobs(1,[](unsigned,unsigned) {
                                throw std::runtime_error("nested worker failure");
                            },submit);
                        },[&](ae::Crew readers) {
                            if (!check(workers,readers,17)) ok=false;
                        });
                    } catch (const std::runtime_error&) { threw=true; }
                    if (!threw || !check(workers,team,7)) ok=false;
                }
            });
            if (!ok) return 2;

            // A partition's caller may fail while the borrowed closure is
            // still used by another stage. Both must retire before unwinding.
            for (unsigned failing:{0u,1u}) {
                std::atomic<bool> retired{false};
                bool threw=false;
                try {
                    workers.partition(2,[&](unsigned i,ae::Crew team) {
                        if (i==failing) throw std::runtime_error("stage failed");
                        if (check(workers,team,17)) retired=true;
                    });
                } catch (const std::runtime_error&) { threw=true; }
                if (!threw || !retired || !check(workers,{},17)) return 5;
            }
        }
        for (unsigned jobs:{1u,3u,8u}) {
            bool threw=false;
            try {
                workers.jobs(jobs,[](unsigned,unsigned i) {
                    if (!i) throw std::runtime_error("test worker failure");
                });
            } catch (const std::runtime_error&) { threw=true; }
            if (!threw || !check(workers,{},17)) return 3;
        }
        for (unsigned items:{1u,3u,8u}) {
            bool threw=false;
            try {
                workers.chunks(items,[](unsigned lo,unsigned) {
                    if (!lo) throw std::runtime_error("test worker failure");
                });
            } catch (const std::runtime_error&) { threw=true; }
            if (!threw || !check(workers,{},17)) return 4;
        }
    }
    std::cout << "worker coverage, subcrews and exception retirement passed\n";
}
