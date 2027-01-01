#pragma once

#include "runtime.hpp"
#include "shape.hpp"
#include "codec/ternary.cuh"

namespace ae::bonsai {

struct Matrix {
    const void* data{};
    ternary::Packing pack{};
    int cols{}, rows{};
    cuda::TernaryLayout layout{};
    bool decode = false;

    void operator()(const float* x, float* y, int n, cudaStream_t stream) const {
        cuda::ternary_project(pack, data, x, y, cols, rows, stream, n, layout, decode);
    }
};

struct Layer {
    const float *norm{}, *post_norm{};
    Matrix gate_up, down, output;
    struct {
        Matrix qkvz;
        const float *beta_alpha{}, *conv{}, *decay{}, *bias{}, *norm{};
    } gdn;
    struct {
        Matrix qkv;
        const float *qnorm{}, *knorm{};
    } attn;
};

// The optional Q4_0 decoder block is outside the rotated backbone.
struct NextN {
    const float *enorm{}, *hnorm{}, *shared_norm{}, *norm{}, *post_norm{}, *qnorm{}, *knorm{};
    const void *eh_proj{}, *qkv{}, *attn_output{}, *gate_up{}, *down{};
};

struct Weights {
    using Cancelled = qwen::LoadCancelled;
    static constexpr std::uint64_t staging_bytes = 8 * MiB;

    const Shape shape;
    Matrix embedding, output;
    const float* norm;
    const std::int32_t *narrow, *middle, *wide;
    std::vector<Layer> blocks;
    NextN nextn;

    static std::uint64_t bytes(const Model&, bool draft, bool expanded = false, bool decode = false);
    // A null destination validates the same shapes and transforms without allocating VRAM.
    Weights(const Model&, bool draft, void* destination, const qwen::Callbacks&,
            std::byte* staging = nullptr, cuda::TernaryLayout = cuda::TernaryLayout::native,
            bool decode = false, int gpu = -1);
};

} // namespace ae::bonsai
