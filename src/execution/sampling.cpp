#include "sampling.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ae {

Sampler::Sampler(Sampling config, TokenFilter* filter) : config_(config), filter_(filter), random_(config.seed) {
    if (config.format != OutputFormat::text && !filter)
        throw std::invalid_argument("JSON sampling requires a token filter");
    if (!std::isfinite(config.temperature) || config.temperature < 0)
        throw std::invalid_argument("temperature must be finite and nonnegative");
    if (!(config.top_p > 0 && config.top_p <= 1))
        throw std::invalid_argument("top_p must be in (0, 1]");
}

int Sampler::sample(std::span<const float> logits) {
    const bool greedy = config_.temperature == 0 || config_.top_k == 1;
    pool_.clear();
    const std::size_t k = !greedy && filter_ ? config_.top_k : 0;
    if (!greedy) pool_.reserve(k ? std::min(k, logits.size()) : logits.size());
    auto higher = [](const Candidate& a, const Candidate& b) {
        return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
    };
    bool heap = false;

    float peak = -std::numeric_limits<float>::infinity();
    int best = -1;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float x = logits[i];
        if (x == -std::numeric_limits<float>::infinity()) continue;
        if (!std::isfinite(x)) throw std::domain_error("invalid logit");
        // IDs arrive in ascending order. A tie cannot displace a retained token.
        if (heap && x <= pool_.front().logit) continue;
        if (filter_ && (!greedy || x > peak) && !filter_->allows(int(i))) continue;
        if (k && pool_.size() == k) {
            // Keep ID order until a (k+1)-st legal candidate proves truncation.
            if (!heap) {
                std::make_heap(pool_.begin(), pool_.end(), higher);
                heap = true;
                if (x <= pool_.front().logit) continue;
            }
            std::pop_heap(pool_.begin(), pool_.end(), higher);
            pool_.back() = {int(i), x, 0};
            std::push_heap(pool_.begin(), pool_.end(), higher);
            peak = std::max(peak, x);
            continue;
        }
        if (x > peak) {
            peak = x;
            best = int(i);
        }
        if (!greedy) pool_.push_back({int(i), x, 0});
    }
    if (best < 0) throw std::domain_error("no unmasked tokens");
    if (greedy) {
        if (filter_) filter_->commit(best);
        return best;
    }

    // The heap contains the exact filtered top-k in arbitrary order.
    const bool truncate = config_.top_k && config_.top_k < pool_.size();
    if (truncate) {
        std::nth_element(pool_.begin(), pool_.begin() + config_.top_k, pool_.end(), higher);
        pool_.resize(config_.top_k);
    }
    if (heap || truncate || config_.top_p < 1)
        std::sort(pool_.begin(), pool_.end(), higher);
    return draw(peak);
}

std::optional<int> Sampler::try_ranked(std::span<const RankedToken> prefix) {
    const auto k = config_.top_k;
    if (!config_.temperature || k < 2 || k > rank_limit) return {};
    pool_.clear();
    for (auto [x, id] : prefix) {
        if (x == -std::numeric_limits<float>::infinity()) {
            if (pool_.empty()) throw std::domain_error("no unmasked tokens");
            // No truncation. Pure temperature uses vocabulary order.
            const float peak = pool_.front().logit;
            if (config_.top_p == 1) std::ranges::sort(pool_, {}, &Candidate::id);
            return draw(peak);
        }
        if (!std::isfinite(x)) throw std::domain_error("invalid logit");
        if (filter_ && !filter_->allows(id)) continue;
        // A further legal token proves truncation even for top_p == 1.
        if (pool_.size() == k) return draw(pool_.front().logit);
        pool_.push_back({id, x, 0});
        if (pool_.size() == k && config_.top_p < 1) return draw(pool_.front().logit);
    }
    return {};
}

int Sampler::draw(float peak) {
    double sum = 0;
    for (auto& c : pool_) {
        sum += std::exp((double(c.logit) - peak) / config_.temperature);
        c.cumulative = sum;
    }
    if (config_.top_p < 1)
        sum = std::ranges::lower_bound(pool_, sum * config_.top_p, {}, &Candidate::cumulative)->cumulative;

    // Fixed conversion to [0, 1) avoids library-specific RNG distributions.
    const double draw = uniform(random_) * sum;
    const auto id = std::ranges::upper_bound(pool_, draw, {}, &Candidate::cumulative)->id;
    if (filter_) filter_->commit(id);
    return id;
}

} // namespace ae
