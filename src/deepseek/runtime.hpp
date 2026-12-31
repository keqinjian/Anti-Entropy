#pragma once
#include "model.hpp"
#include "text.hpp"
#include <functional>

namespace ae::ds {
inline constexpr int vocabulary = 129280;

struct Work {
    double attention_ms = 0, mix_route_ms = 0, shared_ms = 0, head_ms = 0;
    size_t kv_upload_bytes = 0, kv_full_bytes = 0;
    size_t proposals = 0, accepted = 0, batches = 0;
};

// A single in-flight text stream. Matrix and expert storage survive resets.
class Runtime {
    Model model;
    Engram engram;
    Experts experts;
    std::unique_ptr<Attention> attention;
    std::vector<int> history;
    std::vector<float> logits;
    size_t reused = 0;
    Work elapsed;
    std::vector<float> verification;
    bool capture;
    std::vector<std::array<Row, 3>> targets;
    std::vector<Row> projected;
    void project_committed(size_t count);
    int extend(std::span<const int> tokens, const std::function<bool()>& closed = {},
               size_t window = Experts::window, std::vector<int>* decisions = nullptr);
public:
    Runtime(const std::filesystem::path& root, const std::filesystem::path& tables, int slots, int readers = 3,
            ExpertDevice helper = {}, bool draft_input = false);
    const Text& text() const { return model.text(); }
    Experts::Traffic traffic() const { return experts.traffic; }
    void reset();
    int begin(std::span<const int> prompt, const std::function<bool()>& closed = {},
               size_t window = Experts::window);
    size_t cached_tokens() const { return reused; }
    int next(int token);
    // First ID is committed. Following IDs are speculative. Return the
    // accepted suffix and the next exact greedy decision (not yet applied).
    std::vector<int> verify(std::span<const int> ids);
    // Normalized DSpark input for the last committed span, in position order.
    std::span<const Row> draft_features() const { return projected; }
    Work work() const {
        auto w = elapsed;
        if (attention) {
            w.kv_upload_bytes = attention->kv_upload_bytes;
            w.kv_full_bytes = attention->kv_full_bytes;
        }
        return w;
    }
    std::span<const float> scores() const { return logits; }
};

// Per-turn lookup state. A future learned drafter can call the same verifier.
class Decoder {
    std::span<const int> source;
    std::vector<int> emitted, ready;
    size_t cursor = 0;
    unsigned depth;
public:
    Decoder(std::span<const int> prompt, unsigned limit) : source(prompt), depth(limit) {}
    int next(Runtime& engine, int token, int remaining);
};
}
