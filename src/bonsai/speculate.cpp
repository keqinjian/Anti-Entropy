#include "engine.hpp"
#include "kernels.cuh"
#include "nextn.hpp"
#include "backends/greedy.cuh"
#include <algorithm>
#include <bit>
#include <numeric>

namespace ae::bonsai {
using cuda::check;

// Proposals only write row zero. Reuse the second row for the most
// recently committed target scores until the next verification pass.
void Engine::guide(int row) {
    if (w_.guide && row != 1)
        check(cudaMemcpyAsync(w_.guide, w_.logits + row * vocab, vocab * sizeof(float),
                              cudaMemcpyDeviceToDevice, stream_));
}

// KV slot t pairs token[t] with the normalized target output at t-1.
// At t=0 the previous row is zero. A later guess in this same chain uses
// the normalized output of the preceding draft instead.
void Engine::propose(int count) {
    auto& w = w_;
    const auto extent = std::size_t(capacity_) * large.kv_width();
    auto* keys = lanes_[0]->keys + 2 * large.full() * extent;
    // Progressive graphs each advance one step, reusing the preceding
    // graph's normalized residual and token. Fixed depths use one graph.
    for (int i = progressive_ ? count - 1 : 0; i < count; ++i) {
        nextn::forward(weights_, {w.residual, w.x, w.update, w.a, w.partial, w.logits, w.guide},
                       i ? w.residual : w.hidden, w.ids + i, w.position + i,
                       keys, keys + extent, parts_, 1, true, stream_);
        cuda::greedy(w.logits, w.ids + i + 1, vocab, 1, stream_, w.a,
                     progressive_ ? w.update : nullptr);
    }
}

// Rebuild only accepted pairs that used draft states. The first proposal
// already used the correct target state. Rejected suffix KV is overwritten.
void Engine::consume(int count, bool drafted) {
    auto& w = w_;
    const int first = int(drafted);
    if (count > first) {
        const auto extent = std::size_t(capacity_) * large.kv_width();
        auto* keys = lanes_[0]->keys + 2 * large.full() * extent;
        nextn::forward(weights_, {w.residual, w.x, w.update, w.a, w.partial, w.logits},
                       w.hidden + first * large.hidden, w.ids + first, w.position + first,
                       keys, keys + extent, parts_, count - first, false, stream_);
    }
    check(cudaMemcpyAsync(w.hidden, w.hidden + count * large.hidden,
                          large.hidden * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
}

void Engine::record_speculation(const qwen::Plan& p) {
    for (unsigned i = 1; i <= p.mtp; ++i)
        drafts_[i].record(stream_, [&] { propose(int(i)); });
    // Single-lane verification and independent multi-lane batching are
    // mutually exclusive, so the same graph table covers both.
    const auto rows = std::max(p.mtp, p.lookup) + 1;
    for (unsigned i = 2; i <= rows; ++i) {
        // Capture frequent widths. Irregular tails run eagerly.
        if (i > 8 && i != rows && !std::has_single_bit(i)) continue;
        cohorts_[i].record(stream_, [&] { forward({*lanes_[0], int(i), parts_, false, {}, true}, true); });
    }
}

int Engine::verify(int position, std::span<int> path, bool drafted, cuda::Draw draw,
                   const Sampler& sampler, std::vector<float>* scores, int* ids,
                   draft::PrefixConfidence& confidence, draft::DraftCost* cost) {
    auto& w = w_;
    const int requested = int(path.size()), inputs = drafted ? 1 : requested;
    std::iota(packet_.begin(), packet_.begin() + requested, position);
    std::copy_n(path.begin(), inputs, packet_.begin() + 2 * packet_width_);
    check(cudaMemcpyAsync(w.position, packet_.data(), (2 * packet_width_ + inputs) * sizeof(int),
                          cudaMemcpyHostToDevice, stream_));
    if (drafted) {
        const int guesses = requested - 1;
        for (int i = progressive_ ? 1 : guesses; i <= guesses; ++i) {
            if (drafts_[i]) drafts_[i].launch(stream_);
            else propose(i);
            if (i == guesses) break;

            // Use the draft probability bounds only to decide whether
            // to spend another step. Target sampling always uses all logits.
            float upper;
            check(cudaMemcpyAsync(&upper, w.update, sizeof(float), cudaMemcpyDeviceToHost, stream_));
            stream_.wait();
            // Crossing five verification rows also widens the down projection.
            if (!confidence.append(upper, 0.f, i == 4 ? 0.92f : 0.65f).extend ||
                (cost && !cost->extend(unsigned(i), confidence))) {
                path = path.first(i + 1);
                break;
            }
        }
        check(cudaMemcpyAsync(path.data() + 1, w.ids + 1, (path.size() - 1) * sizeof(int),
                              cudaMemcpyDeviceToHost, stream_));
    }
    const int n = int(path.size());
    if (cohorts_[n]) cohorts_[n].launch(stream_);
    else forward({*lanes_[0], n, kernels::partitions(position + n), false, {}, true}, true);
    if (scores) {
        read_scores(*scores, 0, n);
    } else {
        if (draw.greedy()) cuda::greedy(w.logits, w.choice, vocab, n, stream_, w.residual);
        else {
            auto rng = sampler.preview();
            for (int i = 0; i < n; ++i) {
                draw.uniform = Sampler::uniform(rng);
                cuda::sample_logits(w.logits + i * vocab, w.choice + i, vocab, draw, w.residual, stream_);
            }
        }
        check(cudaMemcpyAsync(ids, w.choice, n * sizeof(int), cudaMemcpyDeviceToHost, stream_));
    }
    stream_.wait();
    if (drafted && std::ranges::any_of(path, [](int id) { return unsigned(id) >= vocab; }))
        throw std::domain_error("invalid Bonsai draft token");
    return n;
}

void Engine::accept(int rows, int kept, bool drafted) {
    if (kept > 1) {
        const cuda::GdnPrefix prefix{{lanes_[0]->state}, {kept - 1}};
        cuda::gdn_commit(prefix, w_.updates, large.delta(), 1, rows, stream_);
    }
    if (w_.hidden) consume(kept, drafted);
    guide(kept - 1);
}

} // namespace ae::bonsai
