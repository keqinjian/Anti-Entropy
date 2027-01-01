#include "execution/stream_health.hpp"
#include "execution/lanes.hpp"
#include "backends/cpu_experts.hpp"

#include <algorithm>
#include <array>
#include <vector>

#include <atomic>
#include <chrono>
#include <iostream>
#include <latch>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {
using ae::qwen::detail::Lanes;
using ae::qwen::detail::StreamHealth;
using ae::qwen::detail::StreamUnavailable;

struct Original {};
void require(bool value,const char* message) {
    if (!value) throw std::runtime_error(message);
}

bool invalid(StreamHealth& health,std::string_view message) {
    try { health.require(); }
    catch (const StreamUnavailable& e) {
        return std::string_view(e.what()).find(message)!=std::string_view::npos;
    }
    return false;
}

void pool_drain() {
    using ae::cpu::ExpertJob;
    using ae::cpu::ExpertPool;
    constexpr int width=2048,hidden=512;
    // Native Q6_K zero-scale projections: the expected dot is exactly zero.
    std::vector<std::byte> weights(width*hidden/256*210);
    std::array<float,width> x{},y;
    constexpr int order[]{0};
    const ExpertJob job{weights.data(),weights.data(),nullptr,order};
    ExpertPool pool(2);
    pool.drain();
    for (int i=0;i<2;++i) {
        y.fill(1);
        pool.submit({&job,1},x.data(),y.data());
        pool.drain();
        require(pool.ready(), "drain left workers active");
        require(std::all_of(y.begin(),y.begin()+2*hidden,[](float v){return v==0;}),
                "drain returned before the submitted projection completed");
        require(std::all_of(y.begin()+2*hidden,y.end(),[](float v){return v==1;}),
                "projection wrote beyond its output");
        pool.drain();
        pool.submit({},x.data(),y.data());
        pool.drain();
    }
}

void completion() {
    StreamHealth streamed(true);
    int output=0,drains=0;
    auto drain=[&]() noexcept { ++drains; return true; };
    auto& result=streamed.execute([&]() -> int& { output=7; return output; },drain);
    require(&result==&output && output==7 && !drains,"healthy execution changed");
    streamed.execute([&] { ++output; },drain);
    require(output==8 && !drains,"void execution drained");
    streamed.require();

    StreamHealth resident(false);
    try { resident.execute([] { throw Original{}; },drain); }
    catch (const Original&) {}
    resident.require();
    require(resident.execute([] { return 9; },drain)==9 && !drains,
            "resident runtime was retired");
}

void failed_drain() {
    StreamHealth health(true);
    int drains=0;
    bool original=false;
    try {
        health.execute([] { throw Original{}; },[&]() noexcept { ++drains; return false; });
    } catch (const Original&) { original=true; }
    require(original && drains==1 && invalid(health,"Restart"),"drain failure masked original error");
    bool ran=false;
    try {
        health.execute([&] { ran=true; },[&]() noexcept { ++drains; return true; });
    } catch (const StreamUnavailable&) {}
    require(!ran && drains==1,"failed runtime reused");
}

void waiting_turn() {
    StreamHealth health(true);
    Lanes lanes(2);
    Lanes::Lease first(lanes,{},"first"),second(lanes,{},"second");
    std::latch draining(1),release(1);
    std::atomic<bool> original=false,rejected=false,ran=false,drained=false;
    std::atomic<unsigned> drains=0;
    std::jthread failing([&] {
        try {
            Lanes::Turn turn(lanes,first.slot,false);
            health.execute([] { throw Original{}; },[&]() noexcept {
                ++drains;
                draining.count_down();
                release.wait();
                drained=true;
                return true;
            });
        } catch (const Original&) { original=true; }
    });
    std::jthread queued([&] {
        draining.wait();
        try {
            Lanes::Turn turn(lanes,second.slot,false);
            health.execute([&] { ran=true; },[&]() noexcept { ++drains; return true; });
        } catch (const StreamUnavailable&) { rejected=drained.load(); }
    });
    draining.wait();
    // Failure is visible while the failing turn is still draining. The
    // scheduler cannot grant a new turn until the drain completes.
    const bool visible=invalid(health,"Unload and reload");
    release.count_down();
    failing.join();
    queued.join();
    require(visible && original && rejected && !ran && drains==1,
            "queued turn reused failed runtime or drained twice");
}

void parked_turn() {
    StreamHealth health(true);
    Lanes lanes(2);
    Lanes::Lease first(lanes,{},"first"),second(lanes,{},"second");
    std::latch parked(1);
    std::atomic<bool> original=false,rejected=false,resumed=false,waiter=false;
    std::atomic<unsigned> drains=0;
    std::jthread reader([&] {
        try {
            Lanes::Turn turn(lanes,first.slot,false);
            health.execute([&] {
                parked.count_down();
                const auto end=std::chrono::steady_clock::now()+std::chrono::seconds(2);
                while (!turn.waiting() && std::chrono::steady_clock::now()<end)
                    std::this_thread::yield();
                waiter=turn.waiting();
                if (!waiter) return;
                // The other request begins at layer zero and wins this grant.
                turn.requeue(1,false);
                health.require();
                resumed=true;
            },[&]() noexcept { ++drains; return true; });
        } catch (const StreamUnavailable&) { rejected=true; }
    });
    std::jthread failing([&] {
        parked.wait();
        try {
            Lanes::Turn turn(lanes,second.slot,false);
            health.execute([] { throw Original{}; },[&]() noexcept { ++drains; return true; });
        } catch (const Original&) { original=true; }
    });
    reader.join();
    failing.join();
    require(waiter && original && rejected && !resumed && drains==1,
            "parked turn resumed after a peer failed");
}
}

int main() try {
    completion();
    pool_drain();
    failed_drain();
    waiting_turn();
    parked_turn();
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
