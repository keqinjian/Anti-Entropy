#pragma once

#include "codec/expert_balance.hpp"
#include "planner/execution_cost.hpp"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string_view>

namespace ae::planner {

struct ExpertShape {
    unsigned workers;
    std::uint64_t weight,wire,row; // Packed expert, activation traffic/visit, slab bytes/visit.
    bool paired=false;
};

struct ExpertRates {
    double link=0;

    static bool automatic() {
        const auto* text=std::getenv("AE_EXPERT_QUOTE");
        return !text || std::string_view{text}!="0";
    }

    static ExpertRates read(double measured=0) {
        return {measured>0 && std::isfinite(measured) && automatic() ? measured : 0};
    }
};

// Cold experts with an eligible CPU source reach take(), cheap groups first.
// A host job trades one packed upload for all visits' activations. Keep
// the better side of the CPU/DMA crossover, including zero host jobs.
class ExpertQuote {
    using Clock=std::chrono::steady_clock;
    ExpertShape shape_;
    codec::ExpertBalance legacy_;
    ExecutionCost cost_;
    std::uint64_t room_=0;
    double peak_,link_,unit_us_=0,elapsed_=0;
    bool sampled_=false;
    Clock::time_point start_;

    double since_start() const {
        return std::chrono::duration<double,std::micro>(Clock::now()-start_).count();
    }

public:
    explicit ExpertQuote(ExpertShape shape,ExpertRates rates={})
        :shape_(shape),legacy_(std::max(1u,shape.workers)),peak_(rates.link),link_(peak_) {}

    bool enabled() const { return peak_>0 && shape_.workers; }
    void calibrate(double gbps) { peak_=link_=ExpertRates::read(gbps).link; }
    void weight(std::uint64_t bytes) { shape_.weight=bytes; }
    const ExecutionCost& cost() const { return cost_; }

    void begin(unsigned cold,unsigned limit) {
        if (!enabled()) return legacy_.begin(cold);
        // An empty batch cannot update the estimate. Let an old slowdown
        // decay towards the initial price so an eligible batch can retry.
        const double prior=shape_.weight/(1000.*shape_.workers);
        if (!sampled_) unit_us_=prior;
        else if (!cost_.cpu_us) {
            unit_us_+=0.25*(prior-unit_us_);
            link_+=0.25*(peak_-link_);
        }
        room_=limit*shape_.row;
        cost_={0,cold*shape_.weight};
        elapsed_=0;
    }

    bool take(unsigned visits) {
        if (!shape_.workers || !visits) return false;
        const unsigned groups=shape_.paired ? (visits+1)/2 : visits;
        if (!enabled()) return legacy_.take(groups);
        if (cost_.transfer<shape_.weight) return false;
        // One unpack plus the measured relative cost of each dot group.
        // The paired decoder reuses more work across visits. Packed length
        // determines DMA time, not the cost of the CPU dot products.
        const double work=shape_.paired ? 0.5+0.3*groups : 0.3+0.5*groups;
        auto next=cost_;
        next.bytes+=visits*shape_.row;
        next.transfer=next.transfer-shape_.weight+visits*shape_.wire;
        next.cpu_us+=unit_us_*work;
        if (!compare_execution(cost_,next,room_,link_).take()) return false;
        cost_=next;
        return true;
    }

    // Stop on the CPU worker before its join where possible. Never wait
    // for the device to measure it. The activation is part of both lanes.
    void start() {
        if (enabled()) start_=Clock::now();
    }
    void stop() {
        if (enabled()) elapsed_=since_start();
    }
    void observe(bool transfer_finished) {
        if (!enabled()) return legacy_.observe(transfer_finished);
        if (!cost_.cpu_us) return;
        const double joined=since_start();
        if (!(joined>0)) return;
        // If the CPU starts after DMA and finishes last, its short clock
        // understates the critical path. Keep the upload price as a floor.
        double cpu=elapsed_ ? elapsed_ : joined;
        if (!elapsed_ && transfer_finished) cpu=std::max(cpu,cost_.transfer/(1000*peak_));
        const double ratio=cpu/cost_.cpu_us;
        // Bootstrap from a real batch before smoothing subsequent changes.
        if (!sampled_) unit_us_*=std::clamp(ratio,0.25,4.);
        else unit_us_*=1+(std::clamp(ratio,0.5,2.)-1)*0.25;
        sampled_=true;
        // When copies are still pending at the join, even the elapsed
        // time so far can expose a slower staging path.
        const double limit=transfer_finished ? peak_ : cost_.transfer/(1000*joined);
        link_+=0.25*(std::min(peak_,limit)-link_);
    }
};

} // namespace ae::planner
