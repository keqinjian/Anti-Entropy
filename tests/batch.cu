#include "core/resources.hpp"
#include "backends/memory.hpp"
#include "backends/qwen_ops.cuh"
#include "codec/batch.cuh"
#include "codec/gated.cuh"
#include "codec/matvec.cuh"
#include "codec/q6_rows.cuh"
#include "core/binary_file.hpp"
#include "model/container.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace {
using namespace ae::cuda;

struct Matrix {
    const ae::Tensor& tensor;
    Encoding type;
    int k, m;
    Buffer weights;

    Matrix(ae::BinaryFile& file, const ae::Tensor& t)
        : tensor(t), type(encoding(t.type)), k(int(t.dims[0])), m(int(t.dims[1])), weights(t.bytes) {
        std::vector<std::byte> data(t.bytes);
        file.read(t.offset, data.data(), data.size());
        check(cudaMemcpy(weights.data(), data.data(), data.size(), cudaMemcpyHostToDevice));
    }
};

void embeddings(const Matrix& a) {
    const int ids[] = {a.m - 1, 0, a.m - 1};
    constexpr int count = 3, copies = 4;
    const int stride = copies * a.k;
    Buffer tokens(sizeof(ids)), out(count * stride * sizeof(float));
    check(cudaMemcpy(tokens.data(), ids, sizeof(ids), cudaMemcpyHostToDevice));
    decode_rows(a.type, a.weights.data(), out.data<float>(), a.k, tokens.data<int>(),
                count, stride, nullptr);
    std::vector<float> got(count * stride), ref(a.k);
    check(cudaMemcpy(got.data(), out.data(), got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int t = 0; t < count; ++t) {
        decode_row(a.type, a.weights.data(), out.data<float>(), a.k, ids[t], nullptr);
        check(cudaMemcpy(ref.data(), out.data(), a.k * sizeof(float), cudaMemcpyDeviceToHost));
        for (int r = 0; r < copies; ++r)
            if (std::memcmp(got.data() + t * stride + r * a.k, ref.data(), a.k * sizeof(float)))
                throw std::runtime_error("embedding mismatch: " + a.tensor.name);
    }
}

void compare(const Matrix& a, int n, const std::vector<int>& ids = {}, bool mask = false,
             const Matrix* up = nullptr, bool interleaved = false) {
    const auto [k, m] = std::pair{a.k, a.m};
    const bool moe = !ids.empty();
    int divisor = moe && k == 2048 ? 8 : 1;
    const int routes = n * (moe ? 8 : 1);
    std::vector<float> x(k * (routes / divisor));
    for (int i = 0; i < int(x.size()); ++i) x[i] = float((i * 37 % 257) - 128) / 79.f;
    std::vector<float> reference(m * routes), output(reference.size());
    Buffer inputs(x.size() * 4), actual(output.size() * 4), expected(output.size() * 4);
    check(cudaMemcpy(inputs.data(), x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    check(cudaMemset(actual.data(), 0, output.size() * 4));
    auto* src = inputs.data<float>();
    auto* weights = a.weights.data();
    if (!moe) {
        for (int t = 0; t < n; ++t)
            matvec(a.type, weights, src + t*k, expected.data<float>() + t*m, k, m, nullptr);
        matmul(a.type, weights, src, actual.data<float>(), k, m, n, nullptr);
    } else {
        std::vector<int> offsets(257), order(routes), slots(256), indices(routes);
        for (int i = 0; i < 256; ++i)
            slots[i] = !mask ? i : i%3 ? 255-i : -1;
        for (int i = 0; i < routes; ++i) {
            ++offsets[ids[i] + 1];
            indices[i] = std::max(0, slots[ids[i]]);
        }
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto cursor = offsets;
        for (int i = 0; i < routes; ++i) order[cursor[ids[i]]++] = i;
        Buffer map((257 + 256 + routes * 2) * sizeof(int));
        auto* ptr = map.data<int>();
        for (auto* v : {&offsets, &slots, &order, &indices}) {
            check(cudaMemcpy(ptr, v->data(), v->size()*sizeof(int), cudaMemcpyHostToDevice));
            ptr += v->size();
        }
        const int *off = map.data<int>(), *sl = off+257, *ord = sl+256, *ind = ord+routes;
        for (int t = 0; t < n; ++t)
            matvec(a.type, weights, src + (t*8/divisor)*k, expected.data<float>() + t*8*m,
                   k, m, nullptr, 8, ind+t*8, divisor == 1 ? k : 0);
        if (up) {
            Buffer aux(output.size() * sizeof(float));
            for (int t = 0; t < n; ++t)
                matvec(up->type, up->weights.data(), src + t*k, aux.data<float>() + t*8*m,
                       k, m, nullptr, 8, ind+t*8);
            swiglu(expected.data<float>(), aux.data<float>(), routes*m, nullptr);
        }
        const bool direct = !interleaved && a.type == Encoding::Q6_K && (up || k == 512) && n == 3 && mask;
        Buffer top((interleaved || direct) ? n * sizeof(Routes) : 0);
        if (interleaved || direct)
            check(cudaMemcpy2D(top.data(), sizeof(Routes), ids.data(), sizeof(Routes::ids),
                               sizeof(Routes::ids), n, cudaMemcpyHostToDevice));
        if (interleaved) {
            auto pack = [](const Matrix& src, Buffer& dst) {
                check(cudaMemcpy(dst.data(), src.weights.data(), src.tensor.bytes, cudaMemcpyDeviceToDevice));
                pack_q6_tiles(dst.data(), int(src.tensor.bytes / (32 * 210)), src.k, nullptr);
            };
            Buffer bank(a.tensor.bytes), other(up ? up->tensor.bytes : 0);
            pack(a, bank);
            if (n <= 4) off = nullptr;
            check(cudaMemset(actual.data(), 0xff, output.size() * 4));
            if (up) {
                Buffer tmp(output.size() * 4);
                pack(*up, other);
                gated_q6x4(bank.data(), other.data(), src, actual.data<float>(), tmp.data<float>(),
                           n, top.data<Routes>(), off, ord, nullptr);
            } else {
                down_q6x4(bank.data(), src, actual.data<float>(), n, top.data<Routes>(), off, ord, nullptr);
            }
            if (n <= 3) {
                check(cudaMemcpy(reference.data(), actual.data(), output.size()*4, cudaMemcpyDeviceToHost));
                check(cudaMemset(actual.data(), 0xff, output.size()*4));
                volta_q6x4(bank.data(), other.data(), src, actual.data<float>(), n, top.data<Routes>(), nullptr);
                check(cudaMemcpy(output.data(), actual.data(), output.size()*4, cudaMemcpyDeviceToHost));
                if (std::memcmp(output.data(), reference.data(), output.size()*4))
                    throw std::runtime_error("Volta Q6x4 mismatch: " + a.tensor.name);
            }
        } else if (up) {
            gated_q6(weights, up->weights.data(), src, actual.data<float>(), n, off, ord,
                     mask ? sl : nullptr, nullptr, top.data<Routes>());
        } else if (direct) {
            down_slots_q6(weights, src, actual.data<float>(), n, top.data<Routes>(), sl, nullptr);
        } else {
            grouped(a.type, weights, src, actual.data<float>(), k, m, routes, off, ord,
                    mask ? sl : nullptr, divisor, nullptr);
        }
    }
    check(cudaMemcpy(reference.data(), expected.data(), reference.size()*4, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(output.data(), actual.data(), output.size()*4, cudaMemcpyDeviceToHost));
    if (mask)
        for (int i = 0; i < routes; ++i)
            if (ids[i] % 3 == 0) std::fill_n(reference.data() + i*m, m, 0.f);
    if (std::memcmp(output.data(), reference.data(), output.size()*4))
        throw std::runtime_error("batch mismatch: " + a.tensor.name);
    if (!moe && a.type == Encoding::Q8_0 && k % 2048 == 0 && m <= 12288) {
        Buffer tiled(a.tensor.bytes);
        check(cudaMemcpy(tiled.data(), weights, a.tensor.bytes, cudaMemcpyDeviceToDevice));
        pack_q8_tiles(tiled.data(), m * (k / 2048), nullptr);
        check(cudaMemset(actual.data(), 0xff, output.size()*4));
        matmul(Encoding::Q8x4, tiled.data(), src, actual.data<float>(), k, m, n, nullptr);
        check(cudaMemcpy(output.data(), actual.data(), output.size()*4, cudaMemcpyDeviceToHost));
        if (std::memcmp(output.data(), reference.data(), output.size()*4))
            throw std::runtime_error("tiled Q8 mismatch: " + a.tensor.name);
        if (k == 4096 && m == 2048 && n >= 2 && n <= 4) {
            check(cudaMemset(actual.data(), 0xff, output.size()*4));
            if (!verify_q8_output(tiled.data(), src, actual.data<float>(), nullptr, n))
                throw std::runtime_error("missing Q8 verification projection");
            check(cudaMemcpy(output.data(), actual.data(), output.size()*4, cudaMemcpyDeviceToHost));
            if (std::memcmp(output.data(), reference.data(), output.size()*4))
                throw std::runtime_error("verification output mismatch: " + a.tensor.name);
        }
    }
    std::cout << "bit-exact " << (interleaved ? "Q6x4 " : "") << (up ? "gated " : "") << a.tensor.name
              << " tokens=" << n << " mask=" << mask << '\n';
}

// Run last so the packed head can reuse the source allocation.
void packed_head(Matrix& a) {
    Buffer inputs(3 * a.k * sizeof(float)), scores(6 * a.m * sizeof(float));
    auto* x = inputs.data<float>();
    auto* y = scores.data<float>();
    for (int i = 0; i < 3; ++i) decode_row(a.type, a.weights.data(), x + i*a.k, a.k, i, nullptr);
    auto run = [&](Encoding type) {
        check(cudaMemset(y, 0xff, 6 * a.m * sizeof(float)));
        matmul(type, a.weights.data(), x, y, a.k, a.m, 2, nullptr);
        matmul(type, a.weights.data(), x, y + 2*a.m, a.k, a.m, 3, nullptr);
        draft_projection(type, a.weights.data(), x + a.k, DraftGuides{y}, y + 5*a.m, a.m, 1, nullptr);
        std::vector<float> result(6 * a.m);
        check(cudaMemcpy(result.data(), y, result.size()*sizeof(float), cudaMemcpyDeviceToHost));
        return result;
    };
    auto reference = run(a.type);
    // Every kept logit must match the complete second row, including ties.
    constexpr int prefix = DraftGuides::prefix;
    const int stride = (a.m - prefix) / DraftGuides::ways;
    for (int i = 0; i < prefix; ++i)
        if (reference[5*a.m+i] != reference[a.m+i]) throw std::runtime_error("draft prefix changed");
    for (int i = prefix; i < prefix + stride; ++i) {
        int best = i;
        for (int j = i + stride; j < a.m; j += stride)
            if (reference[j] > reference[best]) best = j;
        for (int j = i; j < a.m; j += stride) {
            const float expected = j == best ? reference[a.m+j] : -std::numeric_limits<float>::infinity();
            if (reference[5*a.m+j] != expected) throw std::runtime_error("guided draft or mask mismatch");
        }
    }
    if (a.type == Encoding::Q6_K) {
        auto* w = a.weights.data();
        q6_rows::pack(w, a.m, nullptr);
        check(cudaMemset(y, 0xff, 6 * a.m * sizeof(float)));
        q6_rows::project(w, x, y, a.m, 2, nullptr);
        q6_rows::project(w, x, y + 2*a.m, a.m, 3, nullptr);
        q6_rows::draft(w, x + a.k, DraftGuides{y}, y + 5*a.m, a.m, 1, nullptr);
        std::vector<float> got(6 * a.m);
        check(cudaMemcpy(got.data(), y, got.size()*sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(reference.data(), got.data(), got.size()*sizeof(float)))
            throw std::runtime_error("packed Q6 vocabulary or guided draft mismatch");
        std::cout << "bit-exact Q6 vocabulary and guided draft\n";
        return;
    }
    pack_q8_tiles(a.weights.data(), a.m, nullptr);
    auto output = run(Encoding::Q8x4);
    if (std::memcmp(reference.data(), output.data(), output.size()*sizeof(float)))
        throw std::runtime_error("packed vocabulary or guided draft mismatch");
    std::cout << "bit-exact Q8x4 vocabulary and guided draft\n";
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: ae_batch_test <Qwen4 first GGUF>");
    ae::require_cuda_host();
    auto model = ae::inspect(argv[1]);
    ae::BinaryFile file(model.path);
    constexpr int n = 37;
    constexpr int wide = 129;
    constexpr int prefill = 512;
    std::vector<int> ids(prefill*8);
    for (int i = 0; i < prefill; ++i)
        for (int j = 0; j < 8; ++j)
            ids[8*i+j] = j < 3 ? j : j == 7 ? 255 : 8 + (i*19+j*11) % 247;
    ids[8+3]=ids[3]; // For three rows, cover experts with one, two and three hits.
    for (const char* name : {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight"}) {
        Matrix a(file, model.at(name));
        if (a.k == 2048 && a.type == Encoding::Q6_K) {
            Matrix up(file, model.at("blk.0.ffn_up_exps.weight"));
            for (int rows : {2, 3, 4, 8}) compare(a, rows, ids, rows == 3 || rows == 4, &up);
            for (int rows : {1, 2, 3, 4, 8, 16, n, prefill}) compare(a, rows, ids, false, &up, true);
        } else if (a.type == Encoding::Q6_K) {
            for (int rows : {1, 2, 3, 4, 8, 16, n, prefill}) compare(a, rows, ids, false, nullptr, true);
        }
        compare(a, 2, ids);
        compare(a, 3, ids, true);
        compare(a, 8, ids);
        compare(a, n, ids);
        compare(a, n, ids, true);
        compare(a, wide, ids, true);
        compare(a, prefill, ids);
    }
    for (const char* name : {"blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight",
                             "blk.1.ple_key.weight",
                             "blk.0.hc_attn_down_inject.weight",
                            "blk.0.ffn_gate_inp.weight", "blk.1.ple_conv1d.weight"}) {
        Matrix a(file, model.at(name));
        compare(a, 3);
        compare(a, n);
        if (a.type == Encoding::F32 && a.k == 2048 && a.m == 256)
            for (int tokens : {5, 6, 8, 12, 16}) compare(a, tokens);
        if (a.type == Encoding::Q8_0) {
            embeddings(a);
            if (a.k == 2048)
                for (int tokens : {1, 2, 16}) compare(a, tokens);
            if (a.k == 4096 && a.m == 2048) compare(a, 2);
            for (int tokens : {4, 5, 8, wide}) compare(a, tokens);
        }
    }
    // Exercise both Q8_0 and Q8x4 at the 8192-row verification threshold.
    compare(Matrix(file, model.at("blk.3.attn_q.weight")), 16);
    Matrix head(file, model.at("output.weight"));
    if (head.type == Encoding::Q8_0) embeddings(head);
    for (int tokens : {2, 3, 4, 5, 8, 16}) compare(head, tokens);
    if ((head.type == Encoding::Q8_0 || head.type == Encoding::Q6_K) && head.k == 2048) packed_head(head);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
