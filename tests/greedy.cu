#include "core/resources.hpp"
#include "backends/greedy.cuh"
#include "backends/memory.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using namespace ae::cuda;

void verify(int cols) {
    constexpr int n = 6;
    const auto inf = std::numeric_limits<float>::infinity();
    std::vector<float> data(n * cols, -inf);
    data[37] = data[cols - 1] = 3;
    data[cols + 1] = -0.f;
    data[cols + 2] = 0.f;
    data[3 * cols] = 10;
    data[4 * cols - 1] = std::numeric_limits<float>::quiet_NaN();
    data[4 * cols + 25] = inf;
    data[6 * cols - 1] = -std::numeric_limits<float>::max();
    const int expected[n] = {37, 1, -1, -2, -2, cols - 1};
    Buffer x(data.size() * sizeof(float)), ids(n * sizeof(int)), scratch(n * 256 * sizeof(float));
    check(cudaMemcpy(x.data(), data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (bool parallel : {false, true}) {
        greedy(x.data<float>(), ids.data<int>(), cols, n, nullptr, parallel ? scratch.data<float>() : nullptr);
        int actual[n];
        check(cudaMemcpy(actual, ids.data(), sizeof(actual), cudaMemcpyDeviceToHost));
        if (!std::equal(actual, actual + n, expected)) throw std::runtime_error("GPU greedy mismatch");
    }
}
}
int main() try {
    ae::require_cuda_host();
    verify(257);
    verify(248320);
    std::cout << "greedy: OK\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
