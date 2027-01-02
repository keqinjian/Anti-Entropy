#pragma once
#include <cuda_runtime_api.h>
#include <memory>
#include <string_view>

namespace ae::stq {
class Container;
namespace projection { struct Matrix; }

// Row-major weights and activations. A Weights instance owns one stream's scratch.
class Weights {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    explicit Weights(const Container& file, int max_rows=4096);
    ~Weights();
    Weights(const Weights&)=delete;
    Weights& operator=(const Weights&)=delete;

    bool contains(std::string_view name) const;
    int rows(std::string_view name) const;
    int cols(std::string_view name) const;
    const void* raw(std::string_view name) const;
    const projection::Matrix& matrix(std::string_view name) const;
    const float* get(std::string_view name) const; // Device view of dense FP32 tensors.
    // y = x * W^T. Output pitch is in floats, zero selects rows(name).
    void mul(std::string_view name, const float* x, float* y, int n,
             cudaStream_t stream, int pitch=0) const;
    void pair(std::string_view a,std::string_view b,const float* x,float* y,float* z,
              int n,cudaStream_t stream,int pitch=0) const;
    // Packed prefill projections can consume a previous kernel's FP16 output.
    void mul_half(std::string_view name, const void* x, float* y, int n, cudaStream_t stream) const;
};
} // namespace ae::stq
