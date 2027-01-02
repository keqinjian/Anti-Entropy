#pragma once

#include "backends/memory.hpp"
#include "model/qwen_text.hpp"

namespace ae::stq {
class Container;
class Weights;

qwen::Tokenizer tokenizer(const Container& file);

// The convolution ring and the two preceding token IDs advance or roll
// back together across speculative trials.
class Input {
    const Weights& weights_;
    qwen::PleIndex index_;
    std::array<int,2> tail_{-1,-1}, saved_;
    int previous_=-1, capacity_;
    std::unique_ptr<std::byte[]> host_;
    cuda::Pinned packet_;
    cuda::Event uploaded_;
    cuda::Buffer tables_, picks_, features_, keys_, values_, factors_, ring_, backup_, undo_;
public:
    static constexpr int trial_rows=8;
    Input(const Container& file, const Weights& weights, int max_rows);
    void embed(std::span<const int> ids, int pos, float* residual, cudaStream_t stream);
    const int* position() const { return picks_.data<int>(); }
    void ple(float* residual,int pos,int rows,cudaStream_t stream,const int* device_pos,bool trial);
    void settle(int pos,std::span<const int> kept,cudaStream_t stream,int steps);
    void clear(cudaStream_t stream);
    void checkpoint(cudaStream_t stream);
    void restore(cudaStream_t stream);
};

} // namespace ae::stq
