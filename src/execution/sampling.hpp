#pragma once

#include "ranked.hpp"
#include <optional>
#include <random>
#include <span>
#include <vector>

namespace ae {

enum class OutputFormat { text, json_object, json_array };

struct Sampling {
    float temperature = 0, top_p = 1;
    unsigned top_k = 0, seed = 42;
    OutputFormat format = OutputFormat::text;
    float presence_penalty = 0, frequency_penalty = 0, repetition_penalty = 1, min_p = 0;
    // -1 counts the entire completion, 0 disables history penalties.
    int penalty_last_n = -1;

    bool penalizes() const {
        return penalty_last_n && (presence_penalty || frequency_penalty || repetition_penalty != 1);
    }
    bool host_selection() const {
        return penalizes() || (min_p && temperature && top_k != 1);
    }
    bool can_rank() const {
        return (!temperature || top_k <= rank_limit) && (top_k || !temperature || min_p) &&
               (!penalizes() || (presence_penalty >= 0 && frequency_penalty >= 0 && repetition_penalty >= 1));
    }
    void validate() const;
};

// A filter belongs to a single sequence. Probe as many tokens as needed,
// then advance only for an actual target draw (never for a proposal).
struct TokenFilter {
    virtual bool allows(int id) const = 0;
    virtual void commit(int id) = 0;
protected:
    ~TokenFilter() = default;
};

// One sampler per sequence. Negative infinity masks a token.
class Sampler {
public:
    explicit Sampler(Sampling, TokenFilter* = nullptr);
    int sample(std::span<const float> logits);
    // A score-descending, ID-ascending prefix. When it cannot prove the
    // filtered distribution, retry with the full row. No draw is consumed.
    std::optional<int> try_ranked(std::span<const RankedToken> prefix);

    // Speculation may inspect draws that do not ultimately get committed.
    auto preview() const { return random_; }
    void commit_draw() { if (config_.temperature && config_.top_k != 1) (void)random_(); }
    static double uniform(std::mt19937_64& state) { return double(state() >> 11) * 0x1p-53; }

private:
    float adjust(float logit, unsigned id) const;
    int commit(int id);
    int draw(float peak, bool sort = false);
    double min_logit(float peak) const;
    struct Candidate { int id; float logit; double cumulative; };
    static bool higher(const Candidate& a, const Candidate& b) {
        return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
    }
    Sampling config_;
    TokenFilter* filter_;
    std::mt19937_64 random_;
    std::vector<Candidate> pool_;
    std::vector<unsigned> counts_, window_;
    unsigned oldest_ = 0;
};

} // namespace ae
