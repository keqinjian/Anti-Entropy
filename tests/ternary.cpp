// Verify matching PrismML Bonsai PTQ1_0 / standard Q2_0 files without
// retaining any decoded matrices. Uses the model's actual sign vectors.
#include "codec/ternary.hpp"
#include "core/binary_file.hpp"
#include "model/container.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace ae::ternary;
using enum Packing;
using Bytes = std::vector<std::uint8_t>;
using Clock = std::chrono::steady_clock;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct Input {
    std::vector<float> rotated;
    std::vector<double> reference;
};

std::vector<std::int32_t> integers(const ae::Container& c, ae::BinaryFile& f, const char* key) {
    const auto& a = c.arrays.at(key);
    require(a.type == 5, "expected GGUF int32 array");
    std::vector<std::int32_t> values(a.count);
    f.read(a.offset, values.data(), a.bytes);
    return values;
}

// Direct normalized Sylvester matrix in double, independent of the butterflies.
Input make_input(std::span<const std::int32_t> signs, unsigned block) {
    Input input;
    auto& x = input.rotated;
    auto& ref = input.reference;
    for (std::size_t i = 0; i < signs.size(); ++i) {
        require(signs[i] == 1 || signs[i] == -1, "invalid Hadamard sign");
        x.push_back(float(std::sin(.23 * i) + std::cos(.051 * i)));
    }
    const auto original = x;
    rotate(x, signs, block);
    for (std::size_t i = 0; i < x.size(); ++i) {
        double value = 0;
        const auto base = i - i % block;
        for (unsigned j = 0; j < block; ++j) {
            const int parity = std::popcount(unsigned(i) & j) & 1;
            value += double(original[base + j]) * signs[base + j] * (parity ? -1 : 1);
        }
        ref.push_back(value / std::sqrt(double(block)));
        require(std::abs(x[i] - ref.back()) < 2e-6, "activation rotation mismatch");
    }
    auto inverse = x;
    rotate(inverse, signs, block, true);
    for (std::size_t i = 0; i < x.size(); ++i)
        require(std::abs(inverse[i] - original[i]) < 2e-6, "inverse embedding rotation mismatch");
    return input;
}

double reference_dot(const std::uint8_t* p, std::span<const double> x) {
    double sum = 0;
    for (std::size_t i = 0; i < x.size(); i += 64, p += 18) {
        const int bits = p[0] + 256 * p[1];
        const int exponent = (bits >> 10) & 31;
        const double d = std::ldexp((bits & 1023) + (exponent ? 1024 : 0),
                                    std::max(1, exponent) - 25) * (bits >> 15 ? -1 : 1);
        for (unsigned j = 0; j < 64; ++j)
            sum += x[i + j] * d * (((p[2 + j / 4] >> (2 * (j % 4))) & 3) - 1);
    }
    return sum;
}

void verify(const ae::Container& a, const ae::Container& b) {
    ae::BinaryFile fa(a.path), fb(b.path);
    require(a.tensors.size() == b.tensors.size(), "tensor count mismatch");
    const auto& m = a.meta;
    for (const auto& [k,v] : m)
        if (k.starts_with("prism.")) require(b.meta.at(k) == v, "mismatched " + k);
    require(m.at("prism.hadamard.transform") == "normalized-sylvester-walsh-hadamard" &&
            m.at("prism.hadamard.tied_output") == "1", "expected tied, rotated Bonsai weights");
    const unsigned block = unsigned(std::stoul(m.at("prism.hadamard.block_size")));
    auto vectors = [&](const char* key) {
        auto data = integers(a, fa, key);
        require(data == integers(b, fb, key), "mismatched sign metadata");
        return data;
    };
    auto widths = vectors("prism.hadamard.sign_widths");
    auto signs = vectors("prism.hadamard.sign_values");
    std::map<std::size_t, Input> inputs;
    std::span<const std::int32_t> remaining(signs);
    for (auto n : widths) {
        require(n > 0 && std::size_t(n) <= remaining.size(), "invalid sign vector size");
        inputs.emplace(n, make_input(remaining.first(n), block));
        remaining = remaining.subspan(n);
    }
    require(remaining.empty(), "unexpected extra signs");
    std::set<std::string> rotated;
    for (auto key : {"prism.hadamard.weight_names", "prism.hadamard.inverse_weight_names"}) {
        auto names = ae::strings(a, key);
        require(names == ae::strings(b, key), "mismatched rotation targets");
        rotated.insert(names.begin(), names.end());
    }

    std::uint64_t symbols = 0, outputs = 0;
    unsigned tensors = 0, plain = 0;
    double error = 0, energy = 0;
    for (const auto& t : a.tensors) {
        const auto& u = b.at(t.name);
        require(t.dims == u.dims, "shape mismatch: " + t.name);
        Bytes left(t.bytes), right(u.bytes);
        fa.read(t.offset, left.data(), left.size());
        fb.read(u.offset, right.data(), right.size());
        if (t.type == "F32") {
            require(u.type == "F32" && left == right, "F32 mismatch: " + t.name);
            ++plain;
            continue;
        }
        require(t.type == "PTQ1_0" && u.type == "Q2_0" && t.dims.size() == 2 &&
                rotated.erase(t.name) == 1, "unexpected matrix: " + t.name);
        const std::size_t cols = t.dims[0], rows = t.dims[1];
        const auto& input = inputs.at(cols);
        for (std::size_t i = 0; i < rows * cols / width; ++i) {
            const auto p = unpack(PTQ1_0, left.data() + i * bytes(PTQ1_0));
            const auto q = unpack(Q2_0, right.data() + i * bytes(Q2_0));
            if (p.scales != q.scales || p.symbols != q.symbols || (p.scales[0] & 0x7c00) == 0x7c00)
                throw std::runtime_error("scale or trit mismatch: " + t.name + " block " + std::to_string(i));
        }
        auto project = [&](Packing pack, const Bytes& source, std::vector<float>& out) {
            const auto start = Clock::now();
            for (std::size_t i = 0; i < rows; ++i)
                out[i] = dot(pack, source.data() + i * (cols / width) * bytes(pack), input.rotated);
            return std::chrono::duration<double,std::milli>(Clock::now() - start).count();
        };
        std::vector<float> p(rows), q(rows);
        const double ms_p = project(PTQ1_0, left, p);
        const double ms_q = project(Q2_0, right, q);
        if (t.name == "blk.0.ffn_gate.weight" || t.name == "token_embd.weight")
            std::cout << t.name << " CPU reference ms PTQ1_0=" << ms_p << " Q2_0=" << ms_q << '\n';
        for (std::size_t i = 0; i < rows; ++i) {
            const double ref = reference_dot(right.data() + i * (cols / 64) * 18, input.reference);
            const double delta = p[i] - ref;
            if (p[i] != q[i] || !std::isfinite(delta))
                throw std::runtime_error("projection mismatch: " + t.name + " row " + std::to_string(i));
            error += delta * delta;
            energy += ref * ref;
        }
        symbols += rows * cols;
        outputs += rows;
        ++tensors;
    }
    require(rotated.empty() && energy > 0 && error < 1e-10 * energy, "rotation or projection mismatch");
    std::cout << "matrices=" << tensors << " F32=" << plain << " trits=" << symbols
              << " scales=" << symbols / width << " projections=" << outputs
              << " relative_l2=" << std::sqrt(error / energy) << '\n';
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
#else
int main(int argc, char** argv) try {
#endif
    if (argc != 3) throw std::runtime_error("usage: ae_ternary_test <PTQ1_0.gguf> <Q2_0.gguf>");
    verify(ae::inspect(argv[1]), ae::inspect(argv[2]));
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
