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
    int draw(float peak);
    struct Candidate { int id; float logit; double cumulative; };
    Sampling config_;
    TokenFilter* filter_;
    std::mt19937_64 random_;
    std::vector<Candidate> pool_;
};

} // namespace ae
