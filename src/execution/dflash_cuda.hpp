#pragma once
#include <array>
#include <cuda_runtime_api.h>

namespace ae::stq { class Container; }
namespace ae::draft {
namespace df { struct Source; }
class DFlashCuda {
    struct State;
    State* state_;
    static State* create(const df::Source&,int,bool);
public:
    DFlashCuda(const stq::Container& file,int ordinal,bool screen_head=false,bool host_tables=false);
    ~DFlashCuda();
    DFlashCuda(const DFlashCuda&)=delete;
    DFlashCuda& operator=(const DFlashCuda&)=delete;
    void reset();
    bool pipeline() const;
    // Once per proposal, enqueue the complete trial as soon as its taps exist.
    // Report the committed prefix before any intervening target-only steps.
    void prefetch(const float* taps,int rows,int pos,cudaStream_t stream);
    void accept(int kept);
    // Commit a contiguous suffix of target features and propose seven IDs.
    std::array<int,7> propose(const float* taps,int rows,int first,int anchor,cudaStream_t stream);
    // Top-two score gaps after pair correction in the last proposal's shortlist.
    std::array<float,7> margins() const;
};
}
