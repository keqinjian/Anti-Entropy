#include "backends/memory.hpp"
#include "codec/batch.cuh"
#include "flash/quant.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ae::cuda;
using ae::flash::quant::Codec;
constexpr int cols = 768, rows = 12, tokens = 9;

// Independent CPU unpack, followed by the same 32-lane FMA and shuffle order.
float dot(const float* w, const float* x) {
    float sum[32]{};
    for (int i = 0; i < cols; ++i) sum[i % 32] = std::fma(w[i], x[i], sum[i % 32]);
    for (int step = 16; step; step /= 2)
        for (int i = 0; i < step; ++i) sum[i] += sum[i + step];
    return sum[0];
}

void verify(const Codec& codec) {
    const auto type = encoding(codec.name);
    const int pitch = cols / codec.width * codec.bytes;
    if (row_bytes(type, cols) != pitch) throw std::runtime_error("wrong GGUF stride");

    // Three superblocks per row exercise both alignments of the 98/110-byte blocks.
    std::vector<std::uint8_t> data(rows * pitch);
    std::vector<float> decoded(rows * cols), x(tokens * cols), expected(tokens * rows);
    std::uint32_t state = 42;
    for (auto& b : data) {
        state = 1664525u * state + 1013904223u;
        b = std::uint8_t(state >> 24);
    }
    for (int i = 0; i < rows * cols / int(codec.width); ++i) {
        auto* b = data.data() + i * codec.bytes;
        b[1] = i % 7 == 0 ? 0 : i % 2 ? 0xa5 : 0x21;
        if (type == Encoding::Q4_K || type == Encoding::Q5_K) b[3] = 0x24;
        codec.decode(b, decoded.data() + i * codec.width);
    }
    for (int i = 0; i < int(x.size()); ++i) x[i] = float(i * 37 % 257 - 128) / 79.f;
    for (int t = 0; t < tokens; ++t)
        for (int r = 0; r < rows; ++r)
            expected[t * rows + r] = dot(decoded.data() + r * cols, x.data() + t * cols);

    Buffer bank(data.size()), inputs(x.size() * sizeof(float)), output(decoded.size() * sizeof(float));
    check(cudaMemcpy(bank.data(), data.data(), data.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(inputs.data(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    auto* y = output.data<float>();
    auto* src = inputs.data<float>();
    check(cudaMemset(y, 0xff, decoded.size() * sizeof(float)));
    auto compare = [&](const char* op, int count, auto reference) {
        std::vector<float> actual(count);
        check(cudaMemcpy(actual.data(), y, count * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < count; ++i)
            if (std::bit_cast<unsigned>(actual[i]) != std::bit_cast<unsigned>(reference(i)))
                throw std::runtime_error(std::string(codec.name) + " " + op + " mismatch at " + std::to_string(i));
        check(cudaMemset(y, 0xff, count * sizeof(float)));
    };
    std::vector<int> mapping(257 + rows, tokens);
    mapping[0] = 0;
    std::iota(mapping.begin() + 257, mapping.end(), 0);
    Buffer ids(mapping.size() * sizeof(int));
    check(cudaMemcpy(ids.data(), mapping.data(), mapping.size() * sizeof(int), cudaMemcpyHostToDevice));
    auto* order = ids.data<int>() + 257;
    decode_rows(type, bank.data(), y, cols, order, rows, cols, nullptr);
    compare("decode", rows * cols, [&](int i) { return decoded[i]; });
    for (int n : {3, tokens}) {
        matmul(type, bank.data(), src, y, cols, rows, n, nullptr);
        compare("matmul", n * rows, [&](int i) { return expected[i]; });
    }
    grouped(type, bank.data(), src, y, cols, rows, tokens, ids.data<int>(), order, nullptr, 1, nullptr);
    compare("grouped", tokens * rows, [&](int i) { return expected[i]; });

    // Two four-row experts in eight-row slots. A CPU-owned route yields zero.
    constexpr int route[] = {1, 0, -1};
    check(cudaMemcpy(order, route, sizeof(route), cudaMemcpyHostToDevice));
    matvec(type, bank.data(), src, y, cols, 4, nullptr, 3, order, cols, 4, 8 * pitch);
    compare("slot matvec", 12, [&](int i) {
        const int slot = route[i / 4];
        return slot < 0 ? 0.f : expected[(i / 4) * rows + slot * 8 + i % 4];
    });
    std::cout << codec.name << " OK\n";
}
}

int main() try {
    for (auto name : {"IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL", "Q4_K", "Q5_K"}) {
        const auto* codec = ae::flash::quant::codecs;
        const auto* end = std::end(ae::flash::quant::codecs);
        while (codec != end && codec->name != name) ++codec;
        if (codec == end) throw std::runtime_error("missing CPU decoder");
        verify(*codec);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
