#pragma once

#include <cuda_runtime_api.h>
#include <memory>

namespace ae::stq {
class Weights;

// One sequence. HC supplies [rows,2048] and consumes the projected update.
class Attention {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    Attention(Weights& weights,int context,int max_rows);
    ~Attention();
    // A graph recorded without selection is valid only inside the dense prefix.
    bool dense_trial(int pos,int rows) const;
    // On graph replay, device_pos supplies the live offset of the first row.
    void forward(int layer,int pos,int rows,const float* in,float* out,cudaStream_t stream,
                 const int* device_pos=nullptr,bool trial=false);
    // A trial commits row zero. Settle once per window, even on full acceptance.
    void settle(int pos,int kept,cudaStream_t stream,int rows=8);
    // A prompt chunk without logits needs only the last layer's KV and index.
    void append_last(int pos,int rows,const float* x,cudaStream_t stream);
    void clear(cudaStream_t stream);
    void checkpoint(cudaStream_t stream);
    void restore(cudaStream_t stream);
};
}
