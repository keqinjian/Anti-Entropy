#pragma once
#include "backends/distribution.cuh"
#include "backends/gdn.cuh"
#include "backends/memory.hpp"
#include "weights.hpp"
#include <chrono>

namespace ae::bonsai {

qwen::Plan plan(const Model&, const Host&, const Limits&, const qwen::Request&);

struct Row {
    unsigned slot;
    int position;
    std::span<const int> input;
    cuda::Draw draw;
    std::vector<float>* logits;
    qwen::Completion& stats;
    std::chrono::steady_clock::time_point queued;
    bool restore;
    int id = -1;
    unsigned count = 1;
    unsigned checkpoint = 0;
    bool complete() const { return count == input.size(); }
};

class Engine {
    // The same layout constructor measures and binds the shared workspace.
    struct Workspace {
        std::uint64_t bytes = 0;
        int *position, *slots, *ids, *choice;
        float *residual, *x, *update, *a, *beta_alpha, *partial, *logits;
        float *hidden{}, *saved_hidden{}, *guide{};
        cuda::GdnUpdate35* updates{};
        Workspace(Shape, const qwen::Plan&, void* base = nullptr);
    };
    struct Lane {
        float *state, *keys, *snapshot;
        cuda::Graph decode;
        Lane(Shape, float* base, bool cache);
    };

    struct Step {
        Lane& base;
        int rows, parts;
        bool batch = false;
        std::span<Row*> prompts{};
        bool verify = false;
    };

    int device_, capacity_, parts_, packet_width_;
    bool progressive_;
    std::size_t lane_stride_;
    cuda::Stream stream_;
    cuda::Buffer allocation_;
    Weights weights_;
    Workspace w_;
    std::vector<std::unique_ptr<Lane>> lanes_;
    std::vector<int> packet_;
    std::array<cuda::Graph, max_lookup + 2> cohorts_;
    std::array<cuda::Graph, 8> drafts_;

    void forward(Step, bool output);
    void block(const Layer&, int index, Step);
    void read_scores(std::vector<float>& dst, int row, int count = 1);
    void propose(int count);
    void consume(int count, bool drafted);
    void guide(int row);
    void record_speculation(const qwen::Plan&);

public:
    Engine(const Model&, const qwen::Plan&, const qwen::Callbacks&);
    ~Engine();
    void bind() const;
    void reset(unsigned slot);
    void snapshot(unsigned slot, bool restore, std::span<const float> scores = {});
    void batch(std::span<Row*>, bool prompt);

    // Returns the actual number of verified rows, including the pending
    // token. Commit only the prefix that matches the target samples.
    int verify(int position, std::span<int> path, bool drafted, cuda::Draw draw,
               const Sampler&, std::vector<float>* scores, int* ids,
               draft::PrefixConfidence&, draft::DraftCost* cost);
    void accept(int rows, int kept, bool drafted);

    // Feed a nonempty contiguous span. For a head row, either return a
    // device-selected token or supply its complete logits to the caller.
    int step(unsigned slot, int position, std::span<const int> ids, bool output,
             std::vector<float>* logits, cuda::Draw draw);

    friend qwen::Plan plan(const Model&, const Host&, const Limits&, const qwen::Request&);
};

} // namespace ae::bonsai
