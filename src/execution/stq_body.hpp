#pragma once

#include <cuda_runtime_api.h>
#include <memory>
#include <span>

namespace ae::draft { class DFlashCuda; }
namespace ae::stq {
class Container;

// One Qwen4 sequence on the current device. Call reset before the first
// window and keep all operations on the same stream.
class Body {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    Body(const Container& file,int context,int max_rows);
    ~Body();
    void reset(cudaStream_t stream);
    void checkpoint(cudaStream_t stream);
    void restore(cudaStream_t stream);
    // A trial evaluates 2 to 8 inputs, including the anchor. Commit
    // a nonempty prefix before another forward, even on full acceptance.
    void settle(int pos,std::span<const int> kept,cudaStream_t stream);

    // Host input. Optional device taps [n,5,2048] capture every trial row.
    // The last logits_rows rows (0..16) are valid until the next forward.
    const float* forward(std::span<const int> ids,int pos,int logits_rows,
                         cudaStream_t stream,float* taps=nullptr,bool trial=false,
                         draft::DFlashCuda* pipeline=nullptr);
};
}
