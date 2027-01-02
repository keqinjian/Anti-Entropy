#pragma once

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>

namespace ae::cpu {

// Qwen4's non-projection hyper-connection reference. The down/up matrix
// products belong to the existing matrix backend, not to these operations.
// The scalar FP32 FMA contract preserves the model formula, not CUDA's
// parallel reduction tree or Flash Next's existing CPU arithmetic (different
// width and low rank). Compile without fast-math or implicit contraction.
// All buffers are caller-owned. Disjoint spans are an unchecked precondition,
// except that norm may overwrite its residual exactly. Finite model
// inputs/weights are likewise assumed.
struct HcShape {
    static constexpr std::size_t streams=4, width=2048, residual=streams*width;
    static constexpr std::size_t rank=256, block_low=rank+streams;
};

namespace detail {
inline float hc_sigmoid(float x) { return 1.f/(1.f+std::exp(-x)); }

inline std::size_t hc_rows(std::size_t length,std::size_t width) {
    if (length%width) throw std::invalid_argument("incomplete host HC row");
    return length/width;
}
} // namespace detail

// [rows,8192] x [8192]; one RMS scale per residual stream, not per
// concatenated row. Optional exact in-place operation has the same order.
inline void hc_norm(std::span<const float> residual,std::span<const float> gamma,
                    std::span<float> normalized) {
    using S=HcShape;
    if (gamma.size()!=S::residual || normalized.size()!=residual.size())
        throw std::invalid_argument("inconsistent host HC normalization spans");
    const auto rows=detail::hc_rows(residual.size(),S::residual);
    for (std::size_t r=0;r<rows;++r) for (std::size_t s=0;s<S::streams;++s) {
        const auto base=r*S::residual+s*S::width;
        float ss=0.f;
        for (std::size_t i=0;i<S::width;++i)
            ss=std::fma(residual[base+i],residual[base+i],ss);
        const float inv=1.f/std::sqrt(ss/float(S::width)+1e-6f);
        for (std::size_t i=0;i<S::width;++i)
            normalized[base+i]=residual[base+i]*inv*gamma[s*S::width+i];
    }
}

// Activate the low-rank projection: [rows,256] at final readout,
// [rows,260] (rank followed by four injection logits) in each block.
// An empty packed span means in-place rank activation. A nonempty packed
// span must be disjoint from low and exactly [rows,256] for the next dense
// projection; then low's first 256 values stay raw as in activate_hc on CUDA.
// The last four values in every block row become the injection gains.
inline void hc_activate(std::span<float> low,std::size_t pitch,
                        std::span<float> packed={}) {
    using S=HcShape;
    if (pitch!=S::rank && pitch!=S::block_low)
        throw std::invalid_argument("host HC pitch must be 256 or 260");
    const auto rows=detail::hc_rows(low.size(),pitch);
    if (!packed.empty() && detail::hc_rows(packed.size(),S::rank)!=rows)
        throw std::invalid_argument("inconsistent host HC packed span");
    for (std::size_t r=0;r<rows;++r) {
        auto* src=low.data()+r*pitch;
        auto* dst=packed.empty() ? src : packed.data()+r*S::rank;
        for (std::size_t i=0;i<S::rank;++i) {
            const float val=src[i]*0.25f;
            dst[i]=val*detail::hc_sigmoid(val);
        }
        if (pitch==S::block_low) for (std::size_t s=0;s<S::streams;++s)
            src[S::rank+s]=2.f*detail::hc_sigmoid(src[S::rank+s]*0.25f);
    }
}

// Mix four normalized streams with their independent per-channel gate
// logits from the up projection. Accumulate in stream order and divide
// by four (not by the sum of the gates).
inline void hc_combine(std::span<const float> normalized,std::span<const float> gate,
                       std::span<float> out) {
    using S=HcShape;
    const auto rows=detail::hc_rows(normalized.size(),S::residual);
    if (gate.size()!=normalized.size() || detail::hc_rows(out.size(),S::width)!=rows)
        throw std::invalid_argument("inconsistent host HC mix spans");
    for (std::size_t r=0;r<rows;++r) for (std::size_t i=0;i<S::width;++i) {
        const auto base=r*S::residual+i;
        float acc=0.f;
        for (std::size_t s=0;s<S::streams;++s) {
            const auto j=base+s*S::width;
            acc=std::fma(normalized[j],detail::hc_sigmoid(gate[j]),acc);
        }
        out[r*S::width+i]=acc*0.25f;
    }
}

// Add, do not replace, the projected block update to each original stream.
// low is from hc_activate(...,260) and its last four entries are already
// gains. When computing the following block's RMS, inject first, then norm.
inline void hc_inject(std::span<float> residual,std::span<const float> update,
                      std::span<const float> low) {
    using S=HcShape;
    const auto rows=detail::hc_rows(residual.size(),S::residual);
    if (detail::hc_rows(update.size(),S::width)!=rows ||
        detail::hc_rows(low.size(),S::block_low)!=rows)
        throw std::invalid_argument("inconsistent host HC injection spans");
    for (std::size_t r=0;r<rows;++r) for (std::size_t s=0;s<S::streams;++s) {
        const float gain=low[r*S::block_low+S::rank+s];
        for (std::size_t i=0;i<S::width;++i) {
            auto& dst=residual[r*S::residual+s*S::width+i];
            dst=std::fma(update[r*S::width+i],gain,dst);
        }
    }
}

} // namespace ae::cpu
