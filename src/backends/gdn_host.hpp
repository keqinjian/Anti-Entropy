#pragma once

#include "core/workers.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>

namespace ae::cpu {

// Shared sigmoid GDN host reference for 32- and 48-value-head geometries.
// Uses a Qwen-style FP32 scalar FMA contract, not an enabled inference
// backend or a replacement for Flash Next's existing CPU reduction order.
// The CUDA warp reductions likewise differ; compare numerically.
// Compile callers and the reference/ISA steps without implicit FMA
// contraction or fast-math to preserve this arithmetic contract.
template<unsigned Heads>
struct GdnShape {
    static_assert(Heads == 32 || Heads == 48);
    static constexpr unsigned groups = 16, width = 128, heads = Heads;
    static constexpr unsigned qk = groups * width, values = heads * width;
    static constexpr unsigned channels = 2 * qk + values;
    static constexpr unsigned fused_columns = channels + values, fused_gates = 2 * heads;
    static constexpr std::size_t history_floats = 3 * channels;
    static constexpr std::size_t matrix_floats = std::size_t(values) * width;
    static constexpr std::size_t state_bytes = (history_floats + matrix_floats) * sizeof(float);
};

// Strides let the same recurrence consume Qwen4's fused QKV|Z and beta|alpha
// projections or separate 48-head planes without packing another copy.
// This is layout equivalence only, not an equivalence of arithmetic paths.
struct GdnPlane {
    std::span<const float> data;
    std::size_t stride;
    bool covers(std::size_t n, std::size_t columns) const {
        return !n || (stride >= columns && data.size() >= columns && n-1 <= (data.size()-columns)/stride);
    }
    const float* row(std::size_t i) const { return data.data() + i*stride; }
};
struct GdnInput {
    std::size_t rows;
    GdnPlane qkv, z, beta, alpha;
};
struct GdnWeights {
    std::span<const float> conv, decay, bias, norm;
};
struct GdnState {
    // Raw convolution input, oldest to newest; matrix [head, value, key].
    std::span<float> history, matrix;
};

// One complete 128x128 head, with raw dot outputs before scale and norm.
// The default reference step fixes each value row's key-channel FMA order.
using GdnStep = void(*)(float* matrix, const float* q, const float* k, const float* v,
                        float decay, float beta, float* output);
namespace detail {
void gdn_step_reference(float*, const float*, const float*, const float*, float, float, float*);
void gdn_step_avx2(float*, const float*, const float*, const float*, float, float, float*);
inline constexpr float gdn_epsilon = 1e-6f;
inline float gdn_sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float gdn_dot(const float* a, const float* b, unsigned n) {
    float sum = 0;
    for (unsigned i=0; i<n; ++i) sum = std::fma(a[i], b[i], sum);
    return sum;
}
} // namespace detail

// Explicitly opt into the equivalent ISA candidate; otherwise use the
// scalar step. No AVX2/FMA instruction is entered on unsupported hosts.
GdnStep gdn_host_step(bool allow_simd = true);

// Output is [rows, values], scratch needs rows*channels floats. Keep all
// input planes, weights, scratch, output and mutable state disjoint except
// for the interleaved read-only input planes. The caller owns a *private*
// sequence state: shape errors are rejected before writes, but cancellation
// or failures after dispatch still require discarding/restoring that state.
// As in the device kernels, finite numeric inputs/weights/state are assumed.
template<unsigned Heads>
void gdn_host(const GdnInput& input, const GdnWeights& w, const GdnState& state,
              std::span<float> out, std::span<float> scratch, Workers& workers, Crew crew={},
              GdnStep step=detail::gdn_step_reference) {
    using S = GdnShape<Heads>;
    using namespace detail;
    const auto n = input.rows;
    const unsigned end = crew.end ? crew.end : workers.size();
    if (!input.qkv.covers(n, S::channels) || !input.z.covers(n, S::values) ||
        !input.beta.covers(n, Heads) || !input.alpha.covers(n, Heads) ||
        w.conv.size() != 4u*S::channels || w.decay.size() != Heads ||
        w.bias.size() != Heads || w.norm.size() != S::width ||
        state.history.size() != S::history_floats || state.matrix.size() != S::matrix_floats ||
        out.size()%S::values || out.size()/S::values != n || scratch.size()/S::channels < n ||
        crew.begin >= end || end > workers.size() || !step)
        throw std::invalid_argument("inconsistent host GDN spans or CPU crew");
    if (!n) return;

    // A complete Q, K or V head is one independent convolution group. Each
    // worker owns its raw history channels, and only Q/K are L2 normalized.
    // The physical ring is re-ordered once at the end to the CUDA state layout.
    constexpr unsigned vectors = 2*S::groups + Heads;
    workers.chunks(vectors, [&](unsigned lo, unsigned hi) {
        auto* history = state.history.data();
        for (unsigned h=lo; h<hi; ++h) {
            const unsigned base = h*S::width;
            for (std::size_t r=0; r<n; ++r) {
                const auto start = r%3;
                auto* oldest = history + start*S::channels + base;
                const auto* middle = history + (start+1)%3*S::channels + base;
                const auto* newest = history + (start+2)%3*S::channels + base;
                const auto* raw = input.qkv.row(r) + base;
                auto* filtered = scratch.data() + r*S::channels + base;
                for (unsigned j=0; j<S::width; ++j) {
                    const auto* tap = w.conv.data() + 4*(base+j);
                    float y = oldest[j]*tap[0];
                    y = std::fma(middle[j], tap[1], y);
                    y = std::fma(newest[j], tap[2], y);
                    y = std::fma(raw[j], tap[3], y);
                    oldest[j] = raw[j];
                    filtered[j] = y/(1.f + std::exp(-y));
                }
                if (h < 2*S::groups) {
                    const float inv = 1.f/std::sqrt(gdn_dot(filtered, filtered, S::width) + gdn_epsilon);
                    for (unsigned j=0; j<S::width; ++j) filtered[j] *= inv;
                }
            }
            const auto start = n%3;
            if (start) for (unsigned j=0; j<S::width; ++j) {
                const auto c = base+j;
                const float a = history[start*S::channels+c], b = history[(start+1)%3*S::channels+c],
                            d = history[(start+2)%3*S::channels+c];
                history[c] = a;
                history[S::channels+c] = b;
                history[2*S::channels+c] = d;
            }
        }
    }, crew);

    // Keep one head's matrix local while consuming the entire tile in
    // causal order. No thread shares a state row or output reduction.
    const float qscale = 1.f/std::sqrt(float(S::width));
    workers.chunks(Heads, [&](unsigned lo, unsigned hi) {
        for (unsigned h=lo; h<hi; ++h) for (std::size_t r=0; r<n; ++r) {
            const auto* row = scratch.data() + r*S::channels;
            const auto* q = row + (h%S::groups)*S::width;
            const auto* k = q + S::qk;
            const auto* v = row + 2*S::qk + h*S::width;
            const float a = input.alpha.row(r)[h] + w.bias[h];
            const float decay = std::exp(w.decay[h] * (a > 20.f ? a : std::log1p(std::exp(a))));
            const float beta = gdn_sigmoid(input.beta.row(r)[h]);
            auto* y = out.data() + r*S::values + h*S::width;
            step(state.matrix.data()+h*S::width*S::width, q, k, v, decay, beta, y);
            for (unsigned j=0; j<S::width; ++j) y[j] *= qscale;
            const float inv = 1.f/std::sqrt(gdn_dot(y, y, S::width)/S::width + gdn_epsilon);
            const auto* z = input.z.row(r) + h*S::width;
            for (unsigned j=0; j<S::width; ++j)
                y[j] = (y[j]*inv*w.norm[j])/(1.f + std::exp(-z[j]));
        }
    }, crew);
}

template<unsigned Heads>
void gdn_host_fused(std::span<const float> qkvz, std::span<const float> beta_alpha,
                    const GdnWeights& w, const GdnState& state, std::span<float> out,
                    std::span<float> scratch, Workers& workers, Crew crew={},
                    GdnStep step=detail::gdn_step_reference) {
    using S = GdnShape<Heads>;
    if (qkvz.size()%S::fused_columns || beta_alpha.size()%S::fused_gates ||
        qkvz.size()/S::fused_columns != beta_alpha.size()/S::fused_gates)
        throw std::invalid_argument("inconsistent fused host GDN rows");
    const auto n = qkvz.size()/S::fused_columns;
    const GdnInput input{n, {qkvz, S::fused_columns},
        {n ? qkvz.subspan(S::channels) : qkvz, S::fused_columns},
        {beta_alpha, S::fused_gates}, {n ? beta_alpha.subspan(Heads) : beta_alpha, S::fused_gates}};
    gdn_host<Heads>(input, w, state, out, scratch, workers, crew, step);
}

} // namespace ae::cpu
