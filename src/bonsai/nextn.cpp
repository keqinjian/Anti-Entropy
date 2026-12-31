#include "nextn.hpp"
#include "kernels.cuh"
#include "weights.hpp"

namespace ae::bonsai::nextn {

void forward(const Weights& weights, Workspace w, const float* prior, const int* ids,
             const int* position, float* keys, float* values, int parts,
             int n, bool predict, cudaStream_t stream) {
    constexpr int h = large.hidden, ff = large.intermediate;
    constexpr int width = large.width(), kv = large.kv_width();
    const auto& d = weights.nextn;
    const auto& table = weights.embedding;

    // Only the shared embedding and vocabulary matrices are in the
    // Hadamard basis. Use update until pair_norm has consumed prior.
    cuda::ternary_rows(table.pack, table.data, ids, w.update, h, n, stream);
    cuda::ternary_rotate(w.update, weights.narrow, w.update, h, large.rotation, true, stream, n);
    detail::pair_norm(w.update, prior, d.enorm, d.hnorm, w.a, n, stream);
    detail::project(d.eh_proj, w.a, w.residual, 2 * h, h, n, stream);
    kernels::residual_norm(large, w.residual, nullptr, d.norm, w.x, n, stream);

    if (!predict) {
        // Prompt and accepted rows only need the K|V suffix of Q|K|V.
        constexpr int q_bytes = 2 * width * (h / 32) * 18;
        const auto* kv_matrix = static_cast<const std::byte*>(d.qkv) + q_bytes;
        detail::project(kv_matrix, w.x, w.a, h, 2 * kv, n, stream);
        kernels::append_kv(large, w.a, d.knorm, keys, values, position, n, stream);
        return;
    }

    detail::project(d.qkv, w.x, w.a, h, 2 * (width + kv), 1, stream);
    kernels::attention(large, w.a, d.qnorm, d.knorm, keys, values,
                       {position, nullptr, 0}, w.partial, w.x, parts, 1, stream);
    detail::project(d.attn_output, w.x, w.update, width, h, 1, stream);
    kernels::residual_norm(large, w.residual, w.update, d.post_norm, w.x, 1, stream);
    detail::project(d.gate_up, w.x, w.a, h, 2 * ff, 1, stream);
    detail::swiglu(w.a, w.x, stream);
    detail::project(d.down, w.x, w.update, ff, h, 1, stream);
    kernels::residual_norm(large, w.residual, w.update, d.shared_norm, w.residual, 1, stream);
    cuda::ternary_rotate(w.residual, weights.narrow, w.x, h, large.rotation, false, stream);
    const auto& head = weights.output;
    if (w.guide) cuda::ternary_draft(head.pack, head.data, w.x, w.logits, w.guide, stream);
    else head(w.x, w.logits, 1, stream);
}

} // namespace ae::bonsai::nextn
