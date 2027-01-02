#include "sampling.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ae {

Sampler::Sampler(Sampling config, TokenFilter* filter) : config_(config), filter_(filter), random_(config.seed) {
    if (config.format != OutputFormat::text && !filter)
        throw std::invalid_argument("JSON sampling requires a token filter");
    config.validate();
}

void Sampling::validate() const {
    if (!std::isfinite(temperature) || temperature < 0)
        throw std::invalid_argument("temperature must be finite and nonnegative");
    if (!(top_p > 0 && top_p <= 1))
        throw std::invalid_argument("top_p must be in (0, 1]");
    if (!(min_p >= 0 && min_p <= 1))
        throw std::invalid_argument("min_p must be in [0, 1]");
    if (!(std::abs(presence_penalty) <= 2 && std::abs(frequency_penalty) <= 2))
        throw std::invalid_argument("presence_penalty and frequency_penalty must be in [-2, 2]");
    if (!(repetition_penalty > 0 && std::isfinite(repetition_penalty)))
        throw std::invalid_argument("repetition_penalty must be finite and positive");
    if (penalty_last_n < -1)
        throw std::invalid_argument("penalty_last_n must be -1 or nonnegative");
}

float Sampler::adjust(float logit, unsigned id) const {
    if (id >= counts_.size() || !counts_[id]) return logit;
    const auto factor = config_.repetition_penalty;
    const float scaled = logit > 0 ? logit / factor : logit * factor;
    return scaled - config_.presence_penalty - config_.frequency_penalty * counts_[id];
}

// Only accepted target draws reach this point. Neither the prompt nor any
// unverified speculative suffix contributes to the repetition history.
int Sampler::commit(int id) {
    if (filter_) filter_->commit(id);
    if (!config_.penalizes()) return id;
    const auto token = unsigned(id);
    if (token >= counts_.size()) counts_.resize(token + 1);
    ++counts_[token];
    if (config_.penalty_last_n > 0) {
        if (window_.size() < unsigned(config_.penalty_last_n)) window_.push_back(token);
        else {
            --counts_[window_[oldest_]];
            window_[oldest_] = token;
            if (++oldest_ == window_.size()) oldest_ = 0;
        }
    }
    return id;
}

int Sampler::sample(std::span<const float> logits) {
    const bool greedy = config_.temperature == 0 || config_.top_k == 1;
    pool_.clear();
    if (!filter_ && !config_.host_selection()) {
        if (greedy) {
            // Plain greedy has no history or filter callbacks. A single
            // comparison rejects both NaN and +inf; -inf remains masked.
            float peak = -std::numeric_limits<float>::infinity();
            int best = -1;
            for (std::size_t i = 0; i < logits.size(); ++i) {
                const float x = logits[i];
                if (!(x <= std::numeric_limits<float>::max())) throw std::domain_error("invalid logit");
                if (x > peak) { peak = x; best = int(i); }
            }
            if (best < 0) throw std::domain_error("no unmasked tokens");
            return commit(best);
        }
        // The bounded-rank case needs only k retained candidates. Batch
        // selection amortizes the cost on ascending as well as scattered
        // rows, while keeping scratch bounded (about 64 KiB of candidates).
        constexpr std::size_t batch = 4096;
        const auto k = config_.top_k;
        if (k && k <= rank_limit && logits.size() > k + batch) {
            pool_.reserve(k + batch);
            Candidate floor{0, -std::numeric_limits<float>::infinity(), 0};
            float peak = floor.logit;
            bool truncated = false;
            const auto scan = [&](std::size_t begin, std::size_t end) {
                for (auto i = begin; i < end; ++i) {
                    float x = logits[i];
                    // Use the library's random-access scan for long runs of
                    // masked entries. Still examine every non-masked score.
                    if (x == -std::numeric_limits<float>::infinity()) {
                        const auto finish = logits.begin() + end;
                        const auto next = std::find_if(logits.begin() + i + 1, finish, [](float v) {
                            return v != -std::numeric_limits<float>::infinity();
                        });
                        if (next == finish) break;
                        i = std::size_t(next - logits.begin());
                        x = *next;
                    }
                    if (!(x <= std::numeric_limits<float>::max())) throw std::domain_error("invalid logit");
                    if (x < floor.logit || (x == floor.logit && i >= std::size_t(floor.id))) continue;
                    peak = std::max(peak, x);
                    pool_.push_back({int(i), x, 0});
                    if (pool_.size() == k + batch) {
                        const auto last = pool_.begin() + k - 1;
                        std::nth_element(pool_.begin(), last, pool_.end(), higher);
                        floor = *last;
                        pool_.resize(k);
                        truncated = true;
                    }
                }
            };
            // Seed with a disjoint suffix batch before the forward scan. A
            // rank-ordered row would otherwise keep replacing the shortlist
            // until its end. Compare equal scores by ID, since this changes
            // visitation order but not the retained set.
            scan(logits.size() - batch, logits.size());
            scan(0, logits.size() - batch);
            if (pool_.empty()) throw std::domain_error("no unmasked tokens");
            if (pool_.size() > k) {
                std::nth_element(pool_.begin(), pool_.begin() + k, pool_.end(), higher);
                pool_.resize(k);
                truncated = true;
            }
            // With at most k legal tokens, restore ID-order draws.
            if (!truncated && config_.top_p == 1) std::ranges::sort(pool_, {}, &Candidate::id);
            return draw(peak, truncated || config_.top_p < 1);
        }
    }
    const std::size_t k = !greedy && (filter_ || config_.host_selection()) ? config_.top_k : 0;
    if (!greedy) pool_.reserve(k ? std::min(k, logits.size()) : logits.size());
    bool heap = false;

    float peak = -std::numeric_limits<float>::infinity();
    int best = -1;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (logits[i] == -std::numeric_limits<float>::infinity()) continue;
        const float x = adjust(logits[i], unsigned(i));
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
    if (greedy) return commit(best);

    // The heap contains the exact filtered top-k in arbitrary order.
    const bool truncate = config_.top_k && config_.top_k < pool_.size();
    if (truncate) {
        std::nth_element(pool_.begin(), pool_.begin() + config_.top_k, pool_.end(), higher);
        pool_.resize(config_.top_k);
    }
    return draw(peak, heap || truncate || config_.top_p < 1);
}

std::optional<int> Sampler::try_ranked(std::span<const RankedToken> prefix) {
    const auto k = config_.top_k;
    if (config_.host_selection()) {
        if (!config_.can_rank() || prefix.empty()) return {};
        // All adjustments are nonpositive. The last unadjusted score
        // bounds every omitted candidate, even after a draft rejection.
        pool_.clear();
        const auto tail = prefix.back().logit;
        for (auto [x, id] : prefix) {
            if (x == -std::numeric_limits<float>::infinity()) break;
            if (!std::isfinite(x)) throw std::domain_error("invalid logit");
            if (!filter_ || filter_->allows(id)) pool_.push_back({id, adjust(x, id), 0});
        }
        if (pool_.empty()) return {};
        std::sort(pool_.begin(), pool_.end(), higher);
        const auto peak = pool_.front().logit;
        if (!config_.temperature || k == 1) {
            if (peak <= tail) return {};
            return commit(pool_.front().id);
        }
        const bool truncate = k && pool_.size() > k;
        if (truncate) {
            if (pool_[k-1].logit <= tail) return {};
            pool_.resize(k);
        } else {
            // Without a proved truncation, ID-order draws must account for
            // all legal tokens. A min-p cutoff can prove completeness at k=0.
            if (std::isfinite(tail) && (k || !config_.min_p || tail >= min_logit(peak))) return {};
            if (config_.top_p == 1) std::ranges::sort(pool_, {}, &Candidate::id);
        }
        return draw(peak);
    }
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

double Sampler::min_logit(float peak) const {
    // p(token) >= min_p * p(best), evaluated in log space before top-p.
    return peak + std::log(double(config_.min_p)) * config_.temperature;
}

int Sampler::draw(float peak, bool sort) {
    if (config_.min_p) {
        const auto floor = min_logit(peak);
        std::erase_if(pool_, [floor](const Candidate& c) { return c.logit < floor; });
    }
    if (sort) std::sort(pool_.begin(), pool_.end(), higher);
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
    return commit(id);
}

} // namespace ae
