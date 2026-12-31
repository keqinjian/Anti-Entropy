// Opt-in replay of a single routed DeepSeek 4.1 FFN on a captured FP32 row.
#include "core/resources.hpp"
#include "backends/memory.hpp"
#include "codec/ds_expert.cuh"
#include "core/binary_file.hpp"
#include "model/container.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {
using namespace ae;
using namespace ae::cuda;
using namespace ae::cuda::ds;
using Byte = std::uint8_t;
using Clock = std::chrono::steady_clock;
using Row = std::array<float, width>;

struct Layer {
    Container shard;
    BinaryFile file;
    std::string prefix;

    Layer(const std::filesystem::path& path, int layer)
        : shard(inspect(path)), file(path), prefix("layers." + std::to_string(layer) + ".ffn.") {}

    void read(const std::string& key, std::string_view type, std::vector<uint64_t> dims, void* dst) {
        const auto& t = shard.at(prefix + key);
        if (t.type != type || t.dims != dims) throw std::runtime_error("invalid tensor " + t.name);
        file.read(t.offset, dst, t.bytes);
    }
};

struct Top {
    std::array<int,picks> id;
    std::array<float,picks> weight;
};

// Text gate. Bias influences the selection, not the normalized coefficients.
Top route(Layer& layer, const Row& x) {
    constexpr int count = 384;
    std::vector<uint16_t> gate(count * width);
    std::array<float,count> bias, score;
    layer.read("gate.weight", "BF16", {width, count}, gate.data());
    layer.read("gate.bias", "F32", {count}, bias.data());
    for (int i = 0; i < count; ++i) {
        double dot = 0;
        for (int j = 0; j < width; ++j)
            dot += double(x[j]) * std::bit_cast<float>(unsigned(gate[i * width + j]) << 16);
        score[i] = float(std::sqrt(dot > 20 ? dot : std::log1p(std::exp(dot))));
    }
    std::array<int,count> order;
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return score[a] + bias[a] > score[b] + bias[b];
    });
    Top top;
    float sum = 0;
    for (int i = 0; i < picks; ++i) {
        top.id[i] = order[i];
        sum += score[order[i]];
    }
    for (int i = 0; i < picks; ++i)
        top.weight[i] = 1.5f * score[top.id[i]] / (sum + 1e-20f);
    return top;
}

Layout load(Layer& layer, const Top& top, Byte* dst) {
    const auto& meta = layer.shard.meta;
    const bool packed = meta.contains("layout") && meta.at("layout").starts_with("Maya MXFP4:");
    for (int e : top.id) {
        for (int p : {1,3,2}) {
            const auto name = "experts." + std::to_string(e) + ".w" + std::to_string(p);
            if (packed) {
                layer.read(name + ".weight", "U8", {17, matrix_bytes/17}, dst);
            } else {
                const uint64_t k = p == 2 ? hidden : width, n = p == 2 ? width : hidden;
                layer.read(name + ".weight", "I8", {k/2, n}, dst);
                layer.read(name + ".scale", "F8_E8M0", {k/32, n}, dst + k*n/2);
            }
            dst += matrix_bytes;
        }
    }
    return packed ? Layout::interleaved : Layout::official;
}

// Scalar CPU oracle in logical feature order, with FP64 accumulation.
float dot(const Byte* w, Layout layout, const float* x, int n, int row) {
    constexpr float e2m1[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    const bool packed = layout == Layout::interleaved;
    double result = 0;
    for (int i = 0; i < n; i += 32) {
        const int group = (row * n + i) / 32;
        const auto block = w + (packed ? group * 17 + 1 : group * 16);
        const int exponent = packed ? block[-1] : w[width * hidden / 2 + group];
        const double scale = std::ldexp(1., exponent - 127);
        for (int j = 0; j < 32; ++j) {
            const int b = packed ? block[j % 16] : block[j / 2];
            const int c = (packed ? j >= 16 : j % 2) ? b >> 4 : b & 15;
            const double v = scale * e2m1[c & 7];
            result += x[i + j] * (c & 8 ? -v : v);
        }
    }
    return float(result);
}

Row reference(Route r, Layout layout, const Row& x) {
    std::array<float,hidden> mid;
    Row y{};
    for (int e = 0; e < picks; ++e) {
        const auto w = r.expert[e];
        for (int i = 0; i < hidden; ++i) {
            const float g = std::min(10.f, dot(w, layout, x.data(), width, i));
            const float u = std::clamp(dot(w + matrix_bytes, layout, x.data(), width, i), -10.f, 10.f);
            mid[i] = g / (1.f + std::exp(-g)) * u;
        }
        for (int i = 0; i < width; ++i)
            y[i] += r.weight[e] * dot(w + 2 * matrix_bytes, layout, mid.data(), hidden, i);
    }
    return y;
}

double since(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now() - start).count();
}

Row bench(const char* name, const Row& ref, Stream& s, Buffer& output, auto run,
          const Row* exact = nullptr) {
    run();
    s.wait();
    Row y;
    check(cudaMemcpy(y.data(),output.data(),sizeof(y),cudaMemcpyDeviceToHost));
    if (exact && std::memcmp(y.data(), exact->data(), sizeof(y)) != 0)
        throw std::runtime_error(std::string(name) + " differs from resident result");
    double delta = 0, energy = 0, max_abs = 0;
    for (int i = 0; i < width; ++i) {
        const double d = double(y[i]) - ref[i];
        delta += d * d;
        energy += double(ref[i]) * ref[i];
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double relative = std::sqrt(delta / energy);
    if (!(relative < 1e-4)) throw std::runtime_error(std::string(name) + " exceeds reference tolerance");
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    constexpr int count = 16;
    check(cudaEventRecord(a,s));
    for (int i=0; i<count; ++i) run();
    check(cudaEventRecord(b,s));
    check(cudaEventSynchronize(b));
    float total;
    check(cudaEventElapsedTime(&total,a,b));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    std::cout << name << " us=" << total * 1000 / count << " relative_l2=" << relative
              << " max_abs=" << max_abs << (exact ? " bitwise=pass" : "") << '\n';
    return y;
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
#else
int main(int argc, char** argv) try {
#endif
    if (argc < 4 || argc > 5) {
        std::cerr << "Expected: SHARD.safetensors LAYER INPUT.f32 [ROW]\n";
        return 2;
    }
    ae::require_cuda_host();
    const int layer_id = std::stoi(argv[2]);
    const int row = argc == 5 ? std::stoi(argv[4]) : 0;
    Layer layer(argv[1],layer_id);
    Row x;
    BinaryFile(argv[3]).read(row * sizeof(x), x.data(), sizeof(x));
    const auto top = route(layer,x);
    cudaDeviceProp gpu{};
    check(cudaGetDeviceProperties(&gpu,0));
    std::cout << gpu.name << " layer=" << layer_id << " row=" << row << " experts=";
    for (int id : top.id) std::cout << ' ' << id;
    constexpr size_t bytes = picks * expert_bytes;
    Pinned host(bytes);
    Buffer input(sizeof(x)), scratch(scratch_floats*sizeof(float)), output(sizeof(x));
    Stream s;
    auto start = Clock::now();
    const auto layout = load(layer,top,host.data<Byte>());
    std::cout << "\nlayout=" << (layout == Layout::official ? "official" : "interleaved")
              << " bytes=" << bytes << " host_read_ms=" << since(start) << '\n';
    auto make_route = [&](const Byte* base) {
        Route r;
        for (int i=0; i<picks; ++i) {
            r.expert[i] = base + i * expert_bytes;
            r.weight[i] = top.weight[i];
        }
        return r;
    };
    start = Clock::now();
    const auto ref = reference(make_route(host.data<Byte>()),layout,x);
    std::cout << "cpu_oracle_ms=" << since(start)
              << " norm=" << std::sqrt(std::inner_product(ref.begin(),ref.end(),ref.begin(),0.)) << '\n';

    void* mapped;
    check(cudaHostGetDevicePointer(&mapped,host.data(),0));
    const auto remote = make_route(static_cast<Byte*>(mapped));
    check(cudaMemcpy(input.data(),x.data(),sizeof(x),cudaMemcpyHostToDevice));
    auto execute = [&](const Route& r) {
        experts(r,layout,input.data<float>(),scratch.data<float>(),output.data<float>(),s);
    };
    auto baseline = [&] {
        Buffer device(bytes);
        const auto resident = make_route(device.data<Byte>());
        bench("copy+compute",ref,s,output,[&] {
            check(cudaMemcpyAsync(device.data(),host.data(),bytes,cudaMemcpyHostToDevice,s));
            execute(resident);
        });
        const auto exact = bench("resident",ref,s,output,[&] { execute(resident); });
        bench("mapped",ref,s,output,[&] { execute(remote); });
        auto mixed = resident;
        mixed.expert[picks-1] = remote.expert[picks-1];
        bench("5+1 mapped",ref,s,output,[&] { execute(mixed); });
        bench("5+1 staged",ref,s,output,[&] {
            constexpr size_t at = (picks - 1) * expert_bytes;
            check(cudaMemcpyAsync(device.data<Byte>() + at, host.data<Byte>() + at,
                                  expert_bytes, cudaMemcpyHostToDevice, s));
            execute(resident);
        });
        return exact;
    };
    const auto exact = baseline();
    if (layout != Layout::official) return 0;
    Stream copy;
    Event ready[2], available[2];
    for (int hot : {0, picks - 1}) {
        auto route = make_route(host.data<Byte>());
        Buffer cache(hot * expert_bytes);
        if (hot) {
            check(cudaMemcpy(cache.data(), host.data(), hot * expert_bytes, cudaMemcpyHostToDevice));
            for (int e = 0; e < hot; ++e) route.expert[e] = cache.data<Byte>() + e * expert_bytes;
        }
        for (int rows : {hidden, 1152, 192}) {
            const int capacity = stage_bytes(rows, hot);
            Buffer stage(capacity);
            TileStage pipeline{stage.data<Byte>(), copy, ready, available};
            check(cudaMemsetAsync(scratch.data(), 0xff, scratch_floats * sizeof(float), s));
            std::cout << "hot=" << hot << " gate_rows=" << rows << " stage_bytes=" << capacity
                      << " cache_bytes=" << hot * expert_bytes << " h2d_bytes=" << (picks-hot) * expert_bytes << ' ';
            bench(rows == hidden ? "whole-overlap" : "tiled", ref, s, output, [&] {
                tiled_experts(route, hot, rows, pipeline, input.data<float>(), scratch.data<float>(),
                              output.data<float>(), s);
            }, &exact);
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
