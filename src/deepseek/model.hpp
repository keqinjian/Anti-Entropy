#pragma once
#include "model/container.hpp"
#include <array>
#include <memory>
#include <functional>

namespace ae::ds {
inline constexpr int context = 2048;
using Row = std::array<float, 5120>;
using Streams = std::array<Row, 4>;

class Text;
class Model {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Model(const std::filesystem::path& root, const std::filesystem::path& tables, bool draft_input = false);
    ~Model();
    const Text& text() const;
    const std::vector<std::string>& vocab() const;
    const Tensor& tensor(std::string_view name) const;
    void raw(std::string_view name, size_t offset, void* dst, size_t bytes, unsigned reader = 0);
    std::span<const float> values(std::string_view name, size_t count);
    std::span<const float> mix_columns(std::string_view name);
    void read(std::string_view name, std::span<float> dst);
    void project(std::string_view prefix, std::span<const float> x, std::span<float> y, int groups = 1);
    void project_batch(std::string_view prefix, std::span<const float> x, std::span<float> y, int rows, int groups = 1);
    void shared_batch(const std::string& prefix, std::span<const Row> input, std::span<Row> output);
    void norm(std::string_view prefix, std::span<float> x);
};

struct Attention {
    struct Impl;
    std::unique_ptr<Impl> impl;
    Attention();
    ~Attention();
    void batch(Model& model, int layer, int position, std::span<const Row> input, std::span<Row> output);
    size_t kv_upload_bytes = 0, kv_full_bytes = 0;
    void checkpoint(int start, int count);
    void commit(int count);
};

struct Engram {
    struct Impl;
    std::unique_ptr<Impl> impl;
    explicit Engram(Model& model);
    ~Engram();
    void apply(Model& model, int layer, std::span<const int> history, Streams& h);
};

struct ExpertDevice {
    int gpu = -1, slots = 0;
    size_t ram_bytes = 0;
};

struct Experts {
    struct Impl;
    std::unique_ptr<Impl> impl;
    static constexpr int window = 32;
    struct Selection {
        std::array<int, 6> ids;
        std::array<float, 6> weights;
    };
    struct Traffic {
        size_t loaded = 0, hits = 0, tiles = 0;
        size_t ram_hits = 0, file_bytes = 0;
        size_t upload_bytes = 0, return_bytes = 0;
        size_t helper_picks = 0, helper_loads = 0, early_loads = 0;
        double elapsed_ms = 0, wait_ms = 0;
    } traffic;
    Experts(int slots, int readers, ExpertDevice helper);
    ~Experts();
    void run(Model& model, int layer, std::span<const Row> x,
             std::span<const Selection> routes, std::span<Row> output,
             const std::function<void(int)>& route, const std::function<void()>& shared);
};
}
