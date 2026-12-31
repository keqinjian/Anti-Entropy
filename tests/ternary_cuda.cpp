#include "core/resources.hpp"
#include "backends/memory.hpp"
#include "codec/ternary.cuh"
#include "codec/ternary.hpp"
#include "core/binary_file.hpp"
#include "model/container.hpp"
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace ae::cuda;
using namespace ae::ternary;

template<class F>
float micros(cudaStream_t stream, F op) {
    Graph graph;
    constexpr int repeats = 16;
    graph.record(stream, [&] { for (int i = 0; i < repeats; ++i) op(); });
    graph.launch(stream);
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaEventRecord(start, stream));
    graph.launch(stream);
    check(cudaEventRecord(stop, stream));
    check(cudaEventSynchronize(stop));
    float ms;
    check(cudaEventElapsedTime(&ms, start, stop));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    return ms * 1000 / repeats;
}

std::vector<std::int32_t> integers(const ae::Container& c, ae::BinaryFile& file, const char* key) {
    const auto& a = c.arrays.at(key);
    if (a.type != 5) throw std::runtime_error("expected GGUF int32 array");
    std::vector<std::int32_t> values(a.count);
    file.read(a.offset, values.data(), a.bytes);
    return values;
}

void verify(const ae::Container& a, const ae::Container& b, const char* name) {
    const auto& ptq = a.at(name);
    const auto& q2 = b.at(name);
    if (ptq.type != "PTQ1_0" || q2.type != "Q2_0" || ptq.dims != q2.dims)
        throw std::runtime_error("expected paired Bonsai matrices");
    const int cols = int(ptq.dims[0]), rows = int(ptq.dims[1]);
    const int block = std::stoi(a.meta.at("prism.hadamard.block_size"));
    ae::BinaryFile left(a.path), right(b.path);
    auto signs = integers(a, left, "prism.hadamard.sign_values");
    const auto widths = integers(a, left, "prism.hadamard.sign_widths");
    std::span<const std::int32_t> selected(signs);
    for (int count : widths) {
        if (count == cols) break;
        selected = selected.subspan(count);
    }
    if (selected.size() < std::size_t(cols)) throw std::runtime_error("missing signs");
    selected = selected.first(cols);
    std::vector<float> input(cols), rotated(cols), cpu(cols);
    for (int i = 0; i < cols; ++i) input[i] = float(std::sin(i * .23) + std::cos(i * .051));
    cpu = input;
    rotate(cpu, selected, block);
    Stream stream;
    Buffer x(cols * 4), sign(cols * 4), r(cols * 4), y(rows * 4), weights(q2.bytes);
    check(cudaMemcpyAsync(x.data(), input.data(), cols * 4, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(sign.data(), selected.data(), selected.size_bytes(), cudaMemcpyHostToDevice, stream));
    const float rotate_us = micros(stream, [&] {
        ternary_rotate(x.data<float>(), sign.data<int>(), r.data<float>(), cols, block, false, stream);
    });
    check(cudaMemcpy(rotated.data(), r.data(), cols * 4, cudaMemcpyDeviceToHost));
    if (rotated != cpu) throw std::runtime_error("Hadamard mismatch");

    std::vector<float> first(rows), second(rows);
    auto run = [&](ae::BinaryFile& file, const ae::Tensor& t, Packing p, std::vector<float>& result) {
        std::vector<std::uint8_t> raw(t.bytes);
        file.read(t.offset, raw.data(), raw.size());
        check(cudaMemcpyAsync(weights.data(), raw.data(), raw.size(), cudaMemcpyHostToDevice, stream));
        const float us = micros(stream, [&] {
            ternary_project(p, weights.data(), r.data<float>(), y.data<float>(), cols, rows, stream);
        });
        check(cudaMemcpy(result.data(), y.data(), rows * 4, cudaMemcpyDeviceToHost));
        if (p == Packing::PTQ1_0) {
            double error = 0, energy = 0;
            for (int i = 0; i < rows; ++i) {
                const double ref = dot(p, raw.data() + i * (cols / width) * bytes(p), cpu);
                const double delta = ref - result[i];
                error += delta * delta;
                energy += ref * ref;
            }
            if (!(error < energy * 1e-10)) throw std::runtime_error("CUDA projection mismatch");
            std::cout << name << " rows=" << rows << " rel_l2=" << std::sqrt(error / energy);
        }
        return us;
    };
    const float a_us = run(left, ptq, Packing::PTQ1_0, first);
    const float b_us = run(right, q2, Packing::Q2_0, second);
    if (std::memcmp(first.data(), second.data(), rows * sizeof(float)))
        throw std::runtime_error("PTQ1_0 and Q2_0 projections differ");
    std::cout << " graph us/warm rotation=" << rotate_us << " PTQ1_0=" << a_us << " Q2_0=" << b_us << '\n';
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
#else
int main(int argc, char** argv) try {
#endif
    if (argc != 3) throw std::runtime_error("usage: ae_ternary_cuda_test <PTQ1_0.gguf> <Q2_0.gguf>");
    ae::require_cuda_host();
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    std::cout << device.name << '\n';
    const auto a = ae::inspect(argv[1]), b = ae::inspect(argv[2]);
    for (auto name : {"blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "token_embd.weight"})
        verify(a, b, name);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
