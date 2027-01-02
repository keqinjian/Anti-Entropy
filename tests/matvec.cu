// Offline check against real Qwen4 GGUF rows. No layer dumps or model copies.
#include "core/resources.hpp"
#include "codec/batch.cuh"
#include "codec/matvec.cuh"
#include "codec/winner.cuh"
#include "backends/greedy.cuh"
#include "backends/qwen_ops.cuh"
#include "flash/draft_ops.cuh"
#include "flash/quant.hpp"
#include "model/container.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace ae::cuda;

namespace {
using Byte = unsigned char;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<class T>
struct Buffer {
    T* p = nullptr;
    explicit Buffer(std::size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    explicit Buffer(const std::vector<T>& data) : Buffer(data.size()) {
        check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    T at(std::size_t i) const {
        T value;
        check(cudaMemcpy(&value, p + i, sizeof(T), cudaMemcpyDeviceToHost));
        return value;
    }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

// Independent reference. Reconstruct the two 128-value halves in storage
// order, then perform the dot product in double, without simulating CUDA.
void unpack(std::string_view name, Encoding type, const Byte* p, float* y, int cols) {
    auto half = [](const Byte* a) {
        __half h;
        std::memcpy(&h, a, 2);
        return __half2float(h);
    };
    if (type == Encoding::Q6_K) {
        for (int b = 0; b < cols; b += 256, p += 210) {
            for (int j = 0; j < 128; ++j) {
                const int u = (j / 64) * 128 + j % 64;
                const int high = p[128 + 32 * (j / 64) + j % 32] >> (2 * ((j / 32) % 2));
                const int v0 = (p[j] & 15) + ((high & 3) << 4) - 32;
                const int v1 = (p[j] >> 4) + (high & 48) - 32;
                const auto* scales = reinterpret_cast<const signed char*>(p + 192);
                y[b + u] = half(p + 208) * scales[u / 16] * v0;
                y[b + u + 64] = half(p + 208) * scales[u / 16 + 4] * v1;
            }
        }
    } else if (type == Encoding::Q8_0) {
        for (int i = 0; i < cols; i += 32, p += 34)
            for (int j = 0; j < 32; ++j)
                y[i + j] = half(p) * static_cast<signed char>(p[2 + j]);
    } else if (type == Encoding::F32) {
        std::memcpy(y, p, 4 * cols);
    } else if (type == Encoding::F16 || type == Encoding::BF16) {
        for (int i = 0; i < cols; ++i, p += 2)
            y[i] = type == Encoding::F16 ? half(p)
                : std::bit_cast<float>((unsigned(p[0]) << 16) | (unsigned(p[1]) << 24));
    } else {
        for (const auto& c : ae::flash::quant::codecs) {
            if (c.name != name) continue;
            for (int i = 0; i < cols; i += c.width, p += c.bytes) c.decode(p, y + i);
            return;
        }
        throw std::runtime_error("missing reference decoder");
    }
}

void verify(std::ifstream& file, const ae::Tensor& t) {
    const Encoding type = encoding(t.type);
    const int cols = int(t.dims.at(0)), rows = std::min(2048, int(t.dims.at(1)));
    const bool routed = t.dims.size() == 3;
    const std::vector<int> ids{7, 21, 11, 19, 31, 0, 3, 15};
    const int n = routed ? int(ids.size()) : 1;
    const int sx = routed && cols == 512 ? cols : 0;
    const int sy = rows + 3;
    const auto pitch = row_bytes(type, cols);
    const auto nr = (routed ? 32 : 1) * rows;
    std::vector<Byte> w(pitch * nr);
    file.seekg(t.offset);
    if (!file.read(reinterpret_cast<char*>(w.data()), w.size()))
        throw std::runtime_error("short read");
    std::vector<float> x(sx ? n * sx : cols);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = float(std::sin(double(i) * .07) + std::cos(double(i) * .17));

    Buffer<Byte> weights(w);
    Buffer<int> experts(ids);
    Buffer<float> input(x), result(n * sy), decoded(cols);
    matvec(type, weights.p, input.p, result.p, cols, rows, nullptr,
           n, routed ? experts.p : nullptr, sx, sy);
    decode_row(type, weights.p, decoded.p, cols, nr - 1, nullptr);
    check(cudaGetLastError());
    std::vector<float> got(n * sy), row(cols), exact(cols);
    check(cudaMemcpy(got.data(), result.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(exact.data(), decoded.p, cols * sizeof(float), cudaMemcpyDeviceToHost));
    unpack(t.type, type, w.data() + pitch * (nr - 1), row.data(), cols);
    if (std::memcmp(exact.data(), row.data(), cols * sizeof(float)))
        throw std::runtime_error("row bit mismatch: " + t.name);

    double error = 0, norm = 0;
    for (int j = 0; j < n; ++j) {
        const int base = routed ? ids[j] * rows : 0;
        for (int r = 0; r < rows; ++r) {
            unpack(t.type, type, w.data() + pitch * (base + r), row.data(), cols);
            double expected = 0;
            for (int i = 0; i < cols; ++i) expected += double(row[i]) * x[j * sx + i];
            const double diff = got[j * sy + r] - expected;
            error += diff * diff;
            norm += expected * expected;
        }
    }
    std::cout << t.name << " [" << t.type << "] rows=" << n * rows
              << " rel_l2=" << std::sqrt(error / norm) << '\n';
    if (!(norm > 0 && error <= norm * 1e-10))
        throw std::runtime_error("matvec mismatch: " + t.name);
}

// Reframe contiguous Q6 blocks as Flash rows. Keep a zero input for
// the all-tied case and duplicate a row to exercise the rank boundary.
void verify_flash_head(std::ifstream& file, const ae::Tensor& t) {
    namespace fg = ae::flash::gpu;
    if (t.type != "Q6_K") return;
    constexpr int cols = 2560, rows = 512, pitch = 2100;
    std::vector<Byte> data(rows * pitch);
    file.seekg(t.offset);
    if (!file.read(reinterpret_cast<char*>(data.data()), data.size()))
        throw std::runtime_error("short Q6 head fixture");
    std::copy_n(data.begin(), pitch, data.begin() + pitch);
    std::vector<float> x(2 * cols), expected(2 * rows), actual(2 * rows);
    for (int i = 0; i < cols; ++i) x[i] = float(std::sin(i * .07) + std::cos(i * .17));
    Buffer<Byte> original(data), split(data);
    Buffer<float2> norms(rows);
    Buffer<float> input(x), out(2 * rows), temp(cols), scratch(2 * 256);
    Buffer<int> ids(2);
    fg::pack_head(nullptr, original.p, rows);
    fg::split_head(nullptr, split.p, rows, norms.p);
    const fg::Matrix head{fg::Code::Q6Split, cols, rows, pitch, split.p};
    fg::packed_head(nullptr, {fg::Code::Q6Head, cols, rows, pitch, original.p}, input.p, out.p, 2);
    check(cudaMemcpy(expected.data(), out.p, expected.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int keep : {rows, 1, 5}) {
        if (keep == rows) fg::packed_head(nullptr, head, input.p, out.p, 2);
        else fg::screen_head(nullptr, head, norms.p, input.p, out.p, 2, ids.p, temp.p, scratch.p, keep);
        check(cudaMemcpy(actual.data(), out.p, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int b : {0, rows}) {
            std::vector<float> rank(expected.begin() + b, expected.begin() + b + rows);
            std::nth_element(rank.begin(), rank.end() - keep, rank.end());
            const float floor = rank[rows - keep];
            for (int i = b; i < b + rows; ++i)
                if (!std::isfinite(actual[i]) || (std::max(actual[i], expected[i]) >= floor && actual[i] != expected[i]))
                    throw std::runtime_error("Flash Q6 screened rank mismatch");
        }
    }
    std::cout << "Flash Q6 dense, top-1 and top-5 match\n";
}

void verify_winners(const Byte* weights, int rows, const std::vector<float>& x, const int* expected = nullptr) {
    Buffer<Byte> panel(bounded::storage(rows)), work(8192);
    const int limit=expected?3:31;
    auto input_rows=x;
    for (int i=3;i<limit;++i) input_rows.insert(input_rows.end(),x.begin(),x.begin()+2048);
    Buffer<float> input(input_rows), dense(limit * rows), guide(limit * rows), scratch(3 * 256);
    Buffer<int> ref(3), ids(3);
    const int split_at=rows/2+7;
    bounded::pack(weights, panel.p, rows, 0, split_at, nullptr);
    bounded::pack(weights+split_at*2176, panel.p, rows, split_at, rows-split_at, nullptr);
    for (int n : {1, 2, 3, 4, 11, 31}) {
        if (n>limit) break;
        matmul(Encoding::Q8_0, weights, input.p, dense.p, 2048, rows, n, nullptr);
        check(cudaMemset(guide.p, 0xff, n * rows * sizeof(float)));
        bounded::full(panel.p,input.p,guide.p,rows,n,nullptr);
        std::vector<float> ordinary(n*rows),split(ordinary.size());
        check(cudaMemcpy(ordinary.data(),dense.p,ordinary.size()*sizeof(float),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(split.data(),guide.p,split.size()*sizeof(float),cudaMemcpyDeviceToHost));
        if (std::memcmp(ordinary.data(),split.data(),ordinary.size()*sizeof(float)))
            throw std::runtime_error("split Q8 full projection mismatch");
        if (n>3) continue;
        if (n==3) {
            constexpr int k=bounded::max_k;
            bounded::winners(panel.p,input.p,rows,n,ids.p,guide.p,scratch.p,work.p,nullptr,k);
            check(cudaMemcpy(split.data(),guide.p,split.size()*sizeof(float),cudaMemcpyDeviceToHost));
            auto top=[&](const auto& values,int base) {
                std::vector<int> order(rows);
                std::iota(order.begin(),order.end(),base);
                std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](int i,int j) {
                    return values[i]!=values[j] ? values[i]>values[j] : i<j;
                });
                order.resize(k);
                return order;
            };
            for (int j=0;j<n;++j) {
                auto order=top(ordinary,j*rows);
                if (order!=top(split,j*rows))
                    throw std::runtime_error("bounded Q8 top-k mismatch");
                for (int id:order) if (std::memcmp(&ordinary[id], &split[id], sizeof(float)))
                    throw std::runtime_error("bounded Q8 logit mismatch");
            }
        }
        greedy(dense.p, ref.p, rows, n, nullptr, scratch.p);
        bounded::winners(panel.p, input.p, rows, n, ids.p, guide.p, scratch.p, work.p, nullptr);
        // The first greedy pick seeds refinement. Match the final selection
        // in Stage::project and inspect only the winning score.
        greedy(guide.p, ids.p, rows, n, nullptr, scratch.p);
        check(cudaGetLastError());
        for (int j = 0; j < n; ++j) {
            const int id = ref.at(j), got = ids.at(j);
            if (id < 0 || id != got || (expected && id != expected[j]))
                throw std::runtime_error("bounded Q8 winner mismatch at row " + std::to_string(j));
            const int index = j * rows + id;
            const float a = dense.at(index), b = guide.at(index);
            if (!std::isfinite(a) || std::memcmp(&a, &b, sizeof(float)))
                throw std::runtime_error("bounded Q8 score mismatch at row " + std::to_string(j));
        }
    }
    std::cout << "Q8 winners [" << rows << "] IDs and scores bit match\n";
}

void verify_winner_edges() {
    // Reach both the vocabulary matmul and the parallel greedy reduction.
    constexpr int rows = 65536, cols = 2048;
    const auto pitch = row_bytes(Encoding::Q8_0, cols);
    Buffer<Byte> weights(rows * pitch);
    check(cudaMemset(weights.p, 0, rows * pitch));
    auto put = [&](int id, int column, int q, float scale) {
        Byte block[34]{};
        const auto d = __float2half_rn(scale);
        std::memcpy(block, &d, sizeof(d));
        block[2 + column % 32] = static_cast<Byte>(q);
        check(cudaMemcpy(weights.p + id * pitch + column / 32 * sizeof(block),
                         block, sizeof(block), cudaMemcpyHostToDevice));
    };
    std::vector<float> x(3 * cols);
    // The high-nibble midpoints predict 23.5 > 15. Full Q8 gives 16 < 30.
    x[0] = 1;
    put(7, 0, 16, 1);
    put(rows - 1, 0, 15, 2);
    // A negative input makes ID 49152 lead 17 to 8.5. Both exact scores
    // are 16, so the lower ID in a different greedy partition must win.
    x[cols + 63] = -1;
    put(31, 63, -16, 1);
    put(49152, 63, -8, 2);
    // The screen sees zero in every row, but the true maximum is positive.
    x[3 * cols - 1] = 0x1p-80f;
    put(512, cols - 1, 127, 1);
    const int expected[] = {rows - 1, 31, 512};
    verify_winners(weights.p, rows, x, expected);
}

void verify_fused(std::ifstream& file, const ae::Tensor& a, const ae::Tensor& b, bool mixer) {
    constexpr auto q8 = Encoding::Q8_0;
    if (encoding(a.type) != q8 || encoding(b.type) != q8) return;
    auto read = [&](const ae::Tensor& t) {
        std::vector<Byte> w(t.bytes);
        file.seekg(t.offset);
        if (!file.read(reinterpret_cast<char*>(w.data()), w.size()))
            throw std::runtime_error("short read: " + t.name);
        return w;
    };
    Buffer<Byte> left(read(a)), right(read(b));
    const int batch = mixer ? mix_q8_rows : 3;
    std::vector<float> x(batch * a.dims[0]);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(std::sin(i * .06 + 1.2));
    const int rows = int(a.dims[1]), count = mixer ? 2048 : 512;
    Buffer<float> input(x), ref(batch * count), out(batch * count), gate(8192), low(batch * rows), low_ref(batch * rows);
    auto compare = [&](float* first, float* second, int n) {
        std::vector<float> u(n), v(n);
        check(cudaMemcpy(u.data(), first, n * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(v.data(), second, n * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(u.data(), v.data(), n * sizeof(float)))
            throw std::runtime_error("fused mismatch: " + a.name);
    };
    if (mixer) {
        for (int i = 0; i < batch; ++i) {
            auto* normal = input.p + i * 8192;
            auto* hidden = low_ref.p + i * rows;
            matvec(q8, left.p, normal, hidden, 8192, rows, nullptr);
            activate_hc(hidden, nullptr, 1, nullptr, rows);
            matvec(q8, right.p, hidden, gate.p, 256, 8192, nullptr);
            mix(normal, gate.p, ref.p + i * count, nullptr);
        }
        for (int n : {1, 2, 3, 4, 5, 8, 9, 12, 16}) {
            // A missed tile must not inherit matching rows from the prior batch.
            check(cudaMemset(low.p, 0xff, n * rows * sizeof(float)));
            check(cudaMemset(out.p, 0xff, n * count * sizeof(float)));
            mix_q8(left.p, right.p, input.p, low.p, out.p, rows, nullptr, n);
            compare(low_ref.p, low.p, n * rows);
            compare(ref.p, out.p, n * count);
        }
        Buffer<float> normal(8 * a.dims[0]);
        const float* gamma = input.p + (batch - 1) * a.dims[0];
        auto check_packed = [&](int n, const void* panel = nullptr) {
            // Include a guard row in the comparison, especially for the three-token path.
            for (auto* p : {low.p, low_ref.p}) check(cudaMemset(p, 0xff, (n + 1) * rows * sizeof(float)));
            for (auto* p : {out.p, ref.p}) check(cudaMemset(p, 0xff, (n + 1) * count * sizeof(float)));
            norm4_packed(input.p, gamma, normal.p, nullptr, n, panel, hc_verify_down_bytes);
            mix_q8_packed(left.p, right.p, normal.p, low.p, out.p, rows, nullptr, n,
                          hc_candidate::automatic, panel, gate.p);
            norm4(input.p, gamma, normal.p, nullptr, n);
            mix_q8(left.p, right.p, normal.p, low_ref.p, ref.p, rows, nullptr, n);
            compare(low_ref.p, low.p, (n + 1) * rows);
            compare(ref.p, out.p, (n + 1) * count);
        };
        for (int n : {2, 3, 8}) check_packed(n);
        if (rows == 260) {
            Buffer<Byte> panel(hc_verify_bytes);
            pack_hc_verify(left.p, right.p, panel.p, nullptr);
            for (int n : {2, 3}) check_packed(n, panel.p);
        }
    } else {
        for (int n : {1, 2, 3}) {
            for (int i = 0; i < n; ++i) {
                matvec(q8, left.p, input.p + i * 2048, ref.p + i * count, 2048, count, nullptr);
                matvec(q8, right.p, input.p + i * 2048, gate.p + i * count, 2048, count, nullptr);
            }
            if (n > 1) {
                verify_q8(left.p, input.p, out.p, 2048, count, n, nullptr);
                compare(ref.p, out.p, n * count);
            }
            swiglu(ref.p, gate.p, n * count, nullptr);
            gate_up_q8(left.p, right.p, input.p, out.p, nullptr, n);
            compare(ref.p, out.p, n * count);
        }
        // The same contiguous Q8 blocks also form a 2048 x 512 projection.
        Buffer<float> down(batch * 2048), expected(batch * 2048);
        for (int i = 0; i < batch; ++i)
            matvec(q8, left.p, input.p + i * count, expected.p + i * 2048, count, 2048, nullptr);
        verify_q8(left.p, input.p, down.p, count, 2048, batch, nullptr);
        compare(expected.p, down.p, batch * 2048);
        // Reuse the real 512 x 2048 Q8 gate for dense, signed dot products.
        verify_winners(left.p, rows, x);
    }
    std::cout << a.name << " fused bit match\n";
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: ae_matvec_test <Qwen4 GGUF shard 1>");
    ae::require_cuda_host();
    verify_winner_edges();
    const auto model = ae::inspect(argv[1]);
    std::ifstream file(model.path, std::ios::binary);
    for (const char* name : {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                            "blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_inp.weight",
                            "token_embd.weight", "blk.3.indexer.k_proj.weight",
                            "blk.1.ple_conv1d.weight"})
        verify(file, model.at(name));
    verify_flash_head(file, model.at("blk.0.ffn_gate_exps.weight"));
    verify_fused(file, model.at("blk.0.hc_ffn_down_inject.weight"),
                 model.at("blk.0.hc_ffn_up.weight"), true);
    verify_fused(file, model.at("output_hc_down.weight"),
                 model.at("output_hc_up.weight"), true);
    verify_fused(file, model.at("blk.0.ffn_gate_shexp.weight"),
                 model.at("blk.0.ffn_up_shexp.weight"), false);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
