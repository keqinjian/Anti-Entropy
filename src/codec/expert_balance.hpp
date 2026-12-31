#pragma once
#include <algorithm>
#include <cstdint>

namespace ae::codec {
// Express the cost of one host microbatch in complete expert uploads.
// Both branches start together. Stop assigning host work when it would
// outlast the transfers left for the device. No GPU type or link table.
class ExpertBalance {
    float price_, work_=0;
    int remaining_=0;
    bool searching_=true;
public:
    explicit ExpertBalance(unsigned workers) : price_(6.f/workers) {}

    void begin(int cold) { remaining_=cold; work_=0; }
    bool take(int visits) {
        // One unpack per projection row, then a dot for each visit.
        // The final unpaired input cannot share its load with a peer.
        const float cost=0.5f+0.3f*visits+0.1f*(visits%2);
        if ((work_+cost)*price_ > remaining_-1) return false;
        --remaining_;
        work_+=cost;
        return true;
    }

    // Observe completion order at the existing join. Back off faster
    // than we grow. A capacity-limited sample only gives an upper bound.
    void observe(bool transfer_finished) {
        if (!work_) return;
        const float ratio=remaining_/work_;
        if (transfer_finished) {
            searching_=false;
            price_=std::min(64.f,std::max(price_*1.15f,ratio));
        } else if (ratio<price_*1.2f) {
            // Locate the crossover quickly, then track small changes.
            price_=std::max(0.125f,price_*(searching_?0.75f:0.94f));
        }
    }
};

// A link that beats the CPU on one row can still benefit from paired
// prefill. Measure actual deadline misses, then try again after a cooldown.
class DecodeBalance {
    uint64_t observed_=0,late_=0;
    unsigned skip_=0,cooldown_=16;
public:
    bool paused() const { return skip_!=0; }
    bool sample() {
        if (!skip_) return true;
        --skip_;
        return false;
    }
    void observe(uint64_t hits,uint64_t late) {
        const auto n=hits+late-observed_;
        if (n<128) return;
        if (2*(late-late_)>n) {
            skip_=cooldown_;
            cooldown_=std::min(512u,4*cooldown_);
        } else cooldown_=16;
        observed_=hits+late;
        late_=late;
    }
};
}
