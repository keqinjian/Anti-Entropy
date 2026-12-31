#include "model.hpp"
#include "text.hpp"
#include "gemv.cuh"
#include "core/binary_file.hpp"
#include "backends/memory.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace ae::ds {
namespace {
using Byte = std::uint8_t;

// Each reader owns a cursor. Open auxiliary handles only on shards
// supplying routed experts. No second mapping or host weight cache.
struct Shard {
    std::filesystem::path path;
    std::array<std::unique_ptr<BinaryFile>, 7> handles; // Backbone plus three per expert bank.
    explicit Shard(const std::filesystem::path& p) : path(p) {}
    BinaryFile& cursor(unsigned i = 0) {
        auto& file = handles[i];
        if (!file) file = std::make_unique<BinaryFile>(path);
        return *file;
    }
};

struct Entry {
    Tensor tensor;
    Shard* file;
};

// The very first projection must wait for its own weights, even on
// non-blocking streams. Stage in the same stream as GEMV and wait only
// before reusing a host page. Two 16 MiB pages also cover the 1.23 GiB head.
struct Upload {
    static constexpr size_t chunk = 16 << 20;
    cuda::Pinned pages{2 * chunk};
    cuda::Event sent[2];
    unsigned next = 0;
    void copy(const Entry& src, Byte* dst, cudaStream_t stream) {
        for (size_t i = 0; i < src.tensor.bytes; i += chunk) {
            const size_t size = std::min<size_t>(chunk, src.tensor.bytes - i);
            auto page = pages.data<Byte>() + next * chunk;
            sent[next].wait();
            src.file->cursor().read(src.tensor.offset + i, page, size);
            cuda::check(cudaMemcpyAsync(dst + i, page, size, cudaMemcpyHostToDevice, stream));
            sent[next].record(stream);
            next ^= 1;
        }
    }
};

struct Matrix {
    cuda::Buffer data;
    size_t plane;
    int rows, cols;
    Matrix(const Entry& w, const Entry* s, Upload& upload, cudaStream_t stream)
        : data(w.tensor.bytes + (s ? s->tensor.bytes : 0)), plane(s ? w.tensor.bytes : 0),
          rows(int(w.tensor.dims[1])), cols(int(w.tensor.dims[0])) {
        upload.copy(w, data.data<Byte>(), stream);
        if (s) upload.copy(*s, data.data<Byte>() + plane, stream);
    }
};
}

struct Model::Impl {
    Text tokenizer;
    std::vector<std::unique_ptr<Shard>> files;
    std::unordered_map<std::string, Entry> entries;
    std::unordered_map<std::string, Matrix> matrices;
    std::unordered_map<std::string, std::vector<float>> vectors, mixers;
    static constexpr int hidden = 2304;
    static constexpr int workspace = 32768 * Experts::window;
    cuda::Buffer input{workspace * sizeof(float)}, output{workspace * sizeof(float)};
    cuda::Pinned activation{2 * hidden * Experts::window * sizeof(float)};
    Upload upload;
    cuda::Stream stream;

    Impl(const std::filesystem::path& root, const std::filesystem::path& tables, bool draft_input)
        : tokenizer(root) {
        // The text target has no dependency on the vision tower or draft layers.
        for (int i = 2; i <= 48; ++i) {
            if (i >= 44 && i <= 46 && !(i == 44 && draft_input)) continue;
            const auto file = (i >= 47 ? tables : root) /
                ("model-" + std::to_string(100000 + i).substr(1) + "-of-00048.safetensors");
            auto header = inspect(file);
            auto* bytes = files.emplace_back(std::make_unique<Shard>(file)).get();
            for (auto& t : header.tensors) {
                if (i == 44 && !t.name.starts_with("mtp.0.main_")) continue;
                auto name = t.name;
                if (!entries.emplace(name, Entry{std::move(t), bytes}).second)
                    throw std::runtime_error("duplicate tensor " + name);
            }
        }
    }
    const Entry& at(const std::string& name) const {
        auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("missing tensor " + name);
        return it->second;
    }
    Projection matrix(const std::string& name);
    void run(Projection m, const float* x, float* y, int rows, int groups = 1, Projection second = {});
};

Model::Model(const std::filesystem::path& root, const std::filesystem::path& tables, bool draft_input)
    : impl(std::make_unique<Impl>(root, tables, draft_input)) {}
Model::~Model() = default;
const Text& Model::text() const { return impl->tokenizer; }

const std::vector<std::string>& Model::vocab() const { return text().vocab(); }
const Tensor& Model::tensor(std::string_view name) const { return impl->at(std::string(name)).tensor; }

void Model::raw(std::string_view name, size_t offset, void* dst, size_t bytes, unsigned reader) {
    const auto& e = impl->at(std::string(name));
    if (offset > e.tensor.bytes || bytes > e.tensor.bytes - offset)
        throw std::out_of_range(e.tensor.name);
    e.file->cursor(reader).read(e.tensor.offset + offset, dst, bytes);
}

std::span<const float> Model::values(std::string_view name, size_t count) {
    const auto& t = tensor(name);
    auto& values = impl->vectors[t.name];
    if (values.empty()) {
        if (t.type == "F32" && count * sizeof(float) == t.bytes) {
            values.resize(count);
            raw(name, 0, values.data(), t.bytes);
        } else if (t.type == "BF16" && 2 * count == t.bytes) {
            std::vector<std::uint16_t> bits(count);
            raw(name, 0, bits.data(), t.bytes);
            values.resize(bits.size());
            std::ranges::transform(bits, values.begin(), [](auto b) { return std::bit_cast<float>(unsigned(b) << 16); });
        } else throw std::runtime_error("invalid vector " + t.name);
    }
    if (values.size() != count) throw std::invalid_argument(t.name);
    return values;
}

// The 24 HC outputs can be accumulated in parallel, with each output
// still visiting input channels in exactly the order stored in the model.
std::span<const float> Model::mix_columns(std::string_view name) {
    constexpr size_t inputs = 4 * 5120, outputs = 24;
    const auto& key = tensor(name).name;
    auto& packed = impl->mixers[key];
    if (packed.empty()) {
        auto rows = values(key, inputs * outputs);
        packed.resize(rows.size());
        for (size_t i = 0; i < inputs; ++i)
            for (size_t j = 0; j < outputs; ++j)
                packed[i*outputs+j] = rows[j*inputs+i];
        impl->vectors.erase(key);
    }
    return packed;
}

void Model::read(std::string_view name, std::span<float> dst) {
    std::ranges::copy(values(name, dst.size()), dst.begin());
}

void Model::norm(std::string_view prefix, std::span<float> x) {
    auto gain = values(std::string(prefix) + ".weight", x.size());
    double energy = 0;
    for (float v : x) energy += double(v) * v;
    const double scale = 1. / std::sqrt(energy / x.size() + 1e-20);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(x[i] * scale * gain[i]);
}

Projection Model::Impl::matrix(const std::string& key) {
    auto it = matrices.find(key);
    if (it == matrices.end()) {
        const auto& w = at(key + ".weight");
        auto s = w.tensor.type == "F8_E4M3" ? &at(key + ".scale") : nullptr;
        const auto& shape = w.tensor.dims;
        if (shape.size() != 2 || !shape[0] || !shape[1] || shape[0] % 4 ||
            shape[0] > 32768 || shape[1] > 129280 ||
            (s ? (s->tensor.type != "F8_E8M0" || shape[0] % 32 || shape[1] % 32 ||
                  s->tensor.dims != std::vector<uint64_t>{shape[0]/32,shape[1]/32})
               : w.tensor.type != "BF16"))
            throw std::runtime_error("invalid projection " + key);
        it = matrices.try_emplace(key, w, s, upload, stream).first;
    }
    const auto& m = it->second;
    auto plane = m.data.data<Byte>();
    return {plane, m.plane ? plane + m.plane : nullptr, m.rows, m.cols};
}

void Model::Impl::run(Projection m, const float* x, float* y, int rows, int groups, Projection second) {
    const int n = m.rows * (second.data ? 2 : 1);
    auto in = input.data<float>(), out = output.data<float>();
    cuda::check(cudaMemcpyAsync(in, x, rows * groups * m.cols * sizeof(float), cudaMemcpyHostToDevice, stream));
    gemv(m, in, out, rows, groups, stream, second);
    cuda::check(cudaGetLastError());
    cuda::check(cudaMemcpyAsync(y, out, rows * n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    stream.wait();
}

void Model::project(std::string_view prefix, std::span<const float> x, std::span<float> y, int groups) {
    project_batch(prefix, x, y, 1, groups);
}

void Model::project_batch(std::string_view prefix, std::span<const float> x, std::span<float> y,
                          int rows, int groups) {
    const auto m = impl->matrix(std::string(prefix));
    if (rows < 1 || rows > Experts::window || groups < 1 || m.rows % groups ||
        size_t(m.cols) * groups > 32768 || x.size() != size_t(rows) * m.cols * groups ||
        y.size() != size_t(rows) * m.rows)
        throw std::invalid_argument("projection shape mismatch " + std::string(prefix));
    // Only vocabulary-sized projections can exceed a window of attention scratch.
    const int chunk = Impl::workspace / m.rows;
    for (int i = 0; i < rows; i += chunk)
        impl->run(m, x.data() + i * groups * m.cols, y.data() + i * m.rows,
                  std::min(rows - i, chunk), groups);
}

void Model::shared_batch(const std::string& prefix, std::span<const Row> input, std::span<Row> output) {
    const auto key = prefix + "shared_experts.";
    const auto gate = impl->matrix(key + "w1");
    const auto up = impl->matrix(key + "w3");
    const auto down = impl->matrix(key + "w2");
    constexpr int width = std::tuple_size_v<Row>;
    static_assert(sizeof(Row) == width * sizeof(float));
    if (input.empty() || input.size() > Experts::window || output.size() != input.size() ||
        gate.cols != width || gate.rows != Impl::hidden || up.cols != width || up.rows != Impl::hidden ||
        bool(gate.scale) != bool(up.scale) || down.cols != Impl::hidden || down.rows != width)
        throw std::invalid_argument("shared expert shape mismatch " + key);

    // Gate and up share an upload, a kernel and one D2H. Keep the host
    // exponential and clamping order identical to single-token inference.
    const int rows = int(input.size());
    auto values = impl->activation.data<float>();
    impl->run(gate, input.front().data(), values, rows, 1, up);
    const int size = rows * Impl::hidden;
    for (int i = 0; i < size; ++i) {
        const float g = std::min(values[i], 10.f);
        values[i] = (g / (1 + std::exp(-g))) * std::clamp(values[size + i], -10.f, 10.f);
    }
    impl->run(down, values, output.front().data(), rows);
}
} // namespace ae::ds
