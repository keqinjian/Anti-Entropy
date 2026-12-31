#include "model.hpp"
#include "attention.cuh"
#include "backends/memory.hpp"
#include <cstdlib>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace ae::ds {
namespace {

constexpr int heads = 64, width = 512, window = 128, groups = 8, topk = 512;
using KV = std::array<float, width>;
using Phase = std::array<std::complex<float>, 32>;

// 1214 uses YaRN on both paths of a compressed layer. With the original
// length 65536 and beta 32/1, the correction interval is [15, 25].
struct Rotary {
    std::array<Phase, context> plain, yarn;

    Rotary() {
        for (int i = 0; i < 32; ++i) {
            const float base = 1.f / std::pow(10000.f, i / 32.f);
            const float freq = 1.f / std::pow(160000.f, i / 32.f);
            const float smooth = 1.f - std::clamp((i - 15) / 10.f, 0.f, 1.f);
            const float scaled = freq / 16 * (1 - smooth) + freq * smooth;
            for (int p = 0; p < context; ++p) {
                plain[p][i] = std::polar(1.f, p * base);
                yarn[p][i] = std::polar(1.f, p * scaled);
            }
        }
    }
};

void rotate(std::span<float> x, const Phase& phase, bool inverse = false) {
    auto tail = x.last(2 * phase.size());
    for (size_t i = 0; i < phase.size(); ++i) {
        std::complex<float> pair(tail[2*i], tail[2*i+1]);
        pair *= inverse ? std::conj(phase[i]) : phase[i];
        tail[2*i] = pair.real();
        tail[2*i+1] = pair.imag();
    }
}

// E2M1 has spacing 1/2 below 2, then 1 up to 4. The last midpoint (5)
// rounds to 4. Each block's positive scale is rounded to E4M3 first.
void round_fp4(std::span<float> x, bool index) {
    const int group = index ? 32 : 16;
    for (size_t j = 0; j < x.size(); j += group) {
        auto block = x.subspan(j, group);
        float peak = index ? 6.f * std::numeric_limits<float>::min() : 6.f / 512;
        for (float v : block) peak = std::max(peak, std::abs(v));
        const float raw = peak / 6;
        const float step = std::ldexp(1.f, std::max(-6, std::ilogb(raw)) - 3);
        const float scale = index ? std::exp2(std::ceil(std::log2(peak * (1.f/6)))) :
                                    std::nearbyint(raw / step) * step;
        if (!index && scale > 448.f) throw std::overflow_error("DeepSeek compressed KV scale exceeds E4M3");
        for (float& v : block) {
            const float value = std::abs(v) / scale;
            const float q = value < 2 ? std::nearbyint(2*value) * .5f :
                            value < 4 ? std::nearbyint(value) : value <= 5 ? 4.f : 6.f;
            v = std::copysign(q * scale, v);
        }
    }
}

using Key = std::array<float, 128>;
using Selection = std::array<int, topk>;
struct PairState { KV latent, gate; };

struct Compressed {
    std::vector<KV> rows, unrotated;
    std::vector<Key> keys;
    PairState pending{};

    void append(Model& model, const std::string& prefix, const Row& x, int pos,
                bool paired, const Rotary& rope) {
        if (paired && pos % 2 == 0) {
            model.project(prefix + "wkv", x, pending.latent);
            model.project(prefix + "wgate", x, pending.gate);
            return;
        }
        KV latent;
        model.project(prefix + "wkv", x, latent);
        if (paired) {
            KV second;
            model.project(prefix + "wgate", x, second);
            for (int i = 0; i < width; ++i) {
                const float peak = std::max(pending.gate[i], second[i]);
                const float a = std::exp(pending.gate[i] - peak), b = std::exp(second[i] - peak);
                latent[i] = pending.latent[i] * (a / (a+b)) + latent[i] * (b / (a+b));
            }
        }
        model.norm(prefix + "norm", latent);
        unrotated.push_back(latent);
        rotate(latent, rope.yarn[paired ? pos - 1 : pos]);
        round_fp4(latent, false);
        rows.push_back(latent);
    }

    // Only materialize index keys when a query can actually exclude rows.
    void index(Model& model, const std::string& prefix, int ratio, const Rotary& rope) {
        std::array<float, Experts::window * width> src;
        std::array<float, Experts::window * 128> dst;
        while (keys.size() < rows.size()) {
            const int n = int(std::min<size_t>(Experts::window, rows.size() - keys.size()));
            for (int i = 0; i < n; ++i)
                std::ranges::copy(unrotated[keys.size()+i], src.begin()+i*width);
            model.project_batch(prefix + "wk", std::span(src).first(n*width), std::span(dst).first(n*128), n);
            for (int i = 0; i < n; ++i) {
                const auto pos = keys.size() * ratio;
                auto& k = keys.emplace_back();
                std::copy_n(dst.data()+i*128, 128, k.data());
                model.norm(prefix + "k_norm", k);
                rotate(k, rope.yarn[pos]);
                round_fp4(k, true);
            }
        }
    }
};

// The first level retains 2,048 blocks of eight. Through 16K every block
// survives, but the second level already matters at compressed row 513.
static_assert(context <= 2048 * 8);
void shortlist(Model& model, const std::string& prefix, const Row& input, std::span<const float> qr,
               const Phase& phase, std::span<const Key> keys, Selection& selected) {
    std::array<float, 32 * 128> q;
    std::array<float, 32> weights;
    model.project(prefix + "wq_b", qr, q);
    model.project(prefix + "weights_proj", input, weights);
    std::array<float, context> score{};
    for (int h = 0; h < 32; ++h) {
        auto head = std::span(q).subspan(h*128, 128);
        rotate(head, phase);
        round_fp4(head, true);
        for (size_t t = 0; t < keys.size(); ++t) {
            // Each head contributes its rectified dot product.
            float dot = 0;
#if defined(__AVX2__)
            __m256 acc = _mm256_setzero_ps();
            for (int i = 0; i < 128; i += 8)
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(head.data()+i), _mm256_loadu_ps(keys[t].data()+i), acc);
            alignas(32) float parts[8];
            _mm256_store_ps(parts, acc);
            for (float v : parts) dot += v;
#else
            for (int i = 0; i < 128; ++i) dot += head[i] * keys[t][i];
#endif
            score[t] += std::max(0.f, dot) * (weights[h]/64.f);
        }
    }
    std::array<int, context> ids;
    std::iota(ids.begin(), ids.begin()+keys.size(), 0);
    std::nth_element(ids.begin(), ids.begin()+topk, ids.begin()+keys.size(), [&](int a, int b) {
        return score[a] == score[b] ? a < b : score[a] > score[b];
    });
    std::copy_n(ids.begin(), topk, selected.begin());
    std::ranges::sort(selected);
}

#if defined(__AVX2__)
// E4M3 step equals the binade divided by eight, floored at 2^-9.
// Apply it in the original units because the block scale is a power of two.
void round_fp8(std::span<float> x) {
    const auto exponent = _mm256_castsi256_ps(_mm256_set1_epi32(0x7f800000));
    const auto sign = _mm256_set1_ps(-0.f);
    for (size_t i = 0; i < x.size(); i += 32) {
        float* p = x.data() + i;
        auto peak = _mm256_set1_ps(1e-4f);
        for (int j = 0; j < 32; j += 8)
            peak = _mm256_max_ps(peak, _mm256_andnot_ps(sign, _mm256_loadu_ps(p+j)));
        auto m = _mm_max_ps(_mm256_castps256_ps128(peak), _mm256_extractf128_ps(peak, 1));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(1,1,1,1)));
        const float scale = std::exp2(std::ceil(std::log2(_mm_cvtss_f32(m) / 448.f)));
        const auto min_step = _mm256_set1_ps(scale / 512);
        const auto lo = _mm256_set1_ps(-448 * scale), hi = _mm256_set1_ps(448 * scale);
        for (int j = 0; j < 32; j += 8) {
            auto v = _mm256_min_ps(hi, _mm256_max_ps(lo, _mm256_loadu_ps(p+j)));
            auto step = _mm256_max_ps(min_step, _mm256_mul_ps(_mm256_and_ps(v, exponent), _mm256_set1_ps(.125f)));
            auto q = _mm256_round_ps(_mm256_div_ps(v, step), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_storeu_ps(p+j, _mm256_mul_ps(q, step));
        }
    }
}

inline __m256d load4(const float* p) {
    return _mm256_cvtps_pd(_mm_loadu_ps(p));
}

double dot(const double* q, const KV& key) {
    __m256d a = _mm256_setzero_pd(), b = a;
    for (int i = 0; i < width; i += 8) {
        a = _mm256_fmadd_pd(_mm256_load_pd(q+i), load4(key.data()+i), a);
        b = _mm256_fmadd_pd(_mm256_load_pd(q+i+4), load4(key.data()+i+4), b);
    }
    // Preserve the eight partial sums and the original reduction order.
    alignas(32) double partial[8];
    _mm256_store_pd(partial, a);
    _mm256_store_pd(partial+4, b);
    double sum = 0;
    for (double v : partial) sum += v;
    return sum;
}

void attend(std::span<float> q, std::span<const KV* const> rows, float sink) {
    alignas(32) double buf[width];
    for (int i = 0; i < width; i += 4) _mm256_store_pd(buf+i, load4(q.data()+i));
    std::array<double, window + topk> scores;
    const double scale = 1 / std::sqrt(double(width));
    double peak = sink;
    for (size_t t = 0; t < rows.size(); ++t) {
        scores[t] = dot(buf, *rows[t]) * scale;
        peak = std::max(peak, scores[t]);
    }
    double mass = std::exp(sink - peak);
    std::fill_n(buf, width, 0.);
    for (size_t t = 0; t < rows.size(); ++t) {
        const double weight = std::exp(scores[t] - peak);
        mass += weight;
        const auto w = _mm256_set1_pd(weight);
        const auto* value = rows[t]->data();
        for (int i = 0; i < width; i += 4) {
            auto scaled = _mm256_mul_pd(w, load4(value+i));
            _mm256_store_pd(buf+i, _mm256_add_pd(_mm256_load_pd(buf+i), scaled));
        }
    }
    const auto den = _mm256_set1_pd(mass);
    for (int i = 0; i < width; i += 4)
        _mm_storeu_ps(q.data()+i, _mm256_cvtpd_ps(_mm256_div_pd(_mm256_load_pd(buf+i), den)));
}

#else
void round_fp8(std::span<float> x) {
    for (size_t i = 0; i < x.size(); i += 32) {
        auto group = x.subspan(i, 32);
        float peak = 1e-4f;
        for (float a : group) peak = std::max(peak, std::abs(a));
        const float scale = std::exp2(std::ceil(std::log2(peak / 448.f)));
        for (float& a : group) {
            const float v = std::clamp(a / scale, -448.f, 448.f);
            const int exp = std::max(-6, std::ilogb(std::max(std::abs(v), 1.f/64)));
            const float step = std::ldexp(1.f, exp - 3);
            a = std::nearbyint(v / step) * step * scale;
        }
    }
}

double dot(std::span<const float> q, const KV& key) {
    double partial[8]{};
    for (int i = 0; i < width; i += 8)
        for (int j = 0; j < 8; ++j)
            partial[j] += double(q[i+j]) * key[i+j];
    double sum = 0;
    for (double v : partial) sum += v;
    return sum;
}

void attend(std::span<float> q, std::span<const KV* const> rows, float sink) {
    std::array<double, window + topk> scores;
    const double scale = 1 / std::sqrt(double(width));
    double peak = sink;
    for (size_t t = 0; t < rows.size(); ++t) {
        scores[t] = dot(q, *rows[t]) * scale;
        peak = std::max(peak, scores[t]);
    }
    // The sink contributes to the softmax denominator with a zero value.
    double mass = std::exp(sink - peak);
    std::array<double, width> sum{};
    for (size_t t = 0; t < rows.size(); ++t) {
        const double weight = std::exp(scores[t] - peak);
        mass += weight;
        const auto& value = *rows[t];
        for (int i = 0; i < width; ++i) sum[i] += weight * value[i];
    }
    for (int i = 0; i < width; ++i) q[i] = float(sum[i] / mass);
}
#endif

// A speculative window may wrap the local ring. Its extra slots protect
// every committed key until the verifier advances or rewinds the cursors.
struct SparseBatch {
    static constexpr int strip = window + Experts::window;
    static constexpr int shared_base(int bank) { return 40*strip + bank*(context/2); }
    static constexpr int capacity = 40*strip + 3*(context/2) + context;
    static_assert(capacity <= 65536 && context%2 == 0);
    cuda::Pinned storage{sizeof(SparseInput)}, local{strip*sizeof(KV)};
    cuda::Buffer device{sizeof(SparseInput)}, cache{capacity*sizeof(KV)};
    cuda::Stream stream;
    int end[40]{}, published[4]{};

    void rewind(int length) {
        for (auto& pos : end) pos = std::min(pos, length);
        for (int b = 0; b < 4; ++b)
            published[b] = std::min(published[b], b == 3 ? length : length/2);
    }

    SparseInput& host() { return *storage.data<SparseInput>(); }
    size_t run(int layer, int n, int first, int length, std::span<const KV> compressed) {
        auto q = device.data<SparseInput>();
        auto kv = cache.data<KV>();
        const size_t bytes = n*sizeof(q->query[0]);
        cuda::check(cudaMemcpyAsync(q, storage.data(), offsetof(SparseInput,query)+bytes, cudaMemcpyHostToDevice, stream));
        size_t uploaded = 0;
        for (int t = std::max(first, end[layer]); t < length;) {
            const int count = std::min(length-t, strip-t%strip);
            cuda::check(cudaMemcpyAsync(kv+layer*strip+t%strip, local.data<KV>()+t-first,
                                        count*sizeof(KV), cudaMemcpyHostToDevice, stream));
            uploaded += count;
            t += count;
        }
        end[layer] = length;
        if (!compressed.empty()) {
            const int bank = std::min((layer-2)/6, 3);
            auto& pos = published[bank];
            // Producers can already be ahead of their consumers. The per-row
            // address list restricts the latter to their causal prefix.
            if (pos < int(compressed.size())) {
                auto delta = compressed.subspan(pos);
                cuda::check(cudaMemcpyAsync(kv+shared_base(bank)+pos, delta.data(), delta.size_bytes(),
                                            cudaMemcpyHostToDevice, stream));
                uploaded += delta.size();
                pos = int(compressed.size());
            }
        }
        sparse_attention(q, cache.data<float>(), n, stream);
        cuda::check(cudaGetLastError());
        cuda::check(cudaMemcpyAsync(host().query, q->query, bytes, cudaMemcpyDeviceToHost, stream));
        stream.wait();
        return uploaded*sizeof(KV);
    }
};
} // namespace

struct Attention::Impl {
    std::array<std::array<KV, window>, 40> local;
    std::array<Compressed, 4> shared;
    std::vector<Selection> selected;
    std::vector<float> qr, channels, latent, grouped;
    std::unique_ptr<SparseBatch> device;
    // A tentative suffix overwrites only count slots of each rolling ring.
    // Shared compressed rows are append-only; paired compressors also have
    // one uncommitted half row at every odd-length prefix.
    int start = 0, trial = 0;
    std::vector<KV> overwritten;
    std::array<std::vector<PairState>, 3> halves;
};

Attention::Attention() : impl(std::make_unique<Impl>()) {}
Attention::~Attention() = default;

void Attention::checkpoint(int start, int count) {
    auto& a = *impl;
    a.start = start;
    a.trial = count;
    a.overwritten.resize(40*count);
    for (int l = 0; l < 40; ++l)
        for (int i = 0; i < count; ++i)
            if (start+i >= window) a.overwritten[l*count+i] = a.local[l][(start+i)%window];
    for (auto& v : a.halves) v.resize(count);
}

void Attention::commit(int count) {
    auto& a = *impl;
    const int end = a.start + count;
    if (count < a.trial) {
        if (a.device) a.device->rewind(end);
        for (int l = 0; l < 40; ++l)
            for (int i = count; i < a.trial; ++i)
                if (a.start+i >= window) a.local[l][(a.start+i)%window] = a.overwritten[l*a.trial+i];
        for (int b = 0; b < 4; ++b) {
            auto& c = a.shared[b];
            const size_t used = b == 3 ? end : end/2;
            c.rows.resize(used);
            c.unrotated.resize(used);
            if (c.keys.size() > used) c.keys.resize(used);
            if (b < 3 && end%2) c.pending = a.halves[b][count-1];
        }
    }
    a.trial = 0;
}

void Attention::batch(Model& model, int layer, int start, std::span<const Row> input, std::span<Row> output) {
    auto& a = *impl;
    const int n = int(input.size());
    static const Rotary rope;
    const std::string prefix = "layers." + std::to_string(layer) + ".attn.";
    constexpr int dim = std::tuple_size_v<Row>;
    static_assert(sizeof(Row) == dim*sizeof(float));
    const std::span<const float> x(input.front().data(), n*dim);
    a.qr.resize(n*1280);
    a.channels.resize(n*heads*width);
    a.latent.resize(n*width);
    a.grouped.resize(n*groups*1024);
    model.project_batch(prefix+"wq_a", x, a.qr, n);
    for (int i = 0; i < n; ++i)
        model.norm(prefix+"q_norm", std::span(a.qr).subspan(i*1280,1280));
    model.project_batch(prefix+"wq_b", a.qr, a.channels, n);
    model.project_batch(prefix+"wkv", x, a.latent, n);
    std::array<float, heads> sink;
    model.read(prefix+"attn_sink", sink);
    auto& ring = a.local[layer];
    const int first = std::max(0, start + 1 - window);
    const int prior = start-first;
    static const bool cpu_only = std::getenv("AE_DS41_CPU_ATTENTION") != nullptr;
    const bool gpu = !cpu_only && start+n >= 48;
    if (gpu && !a.device) a.device = std::make_unique<SparseBatch>();
    auto* device = gpu ? a.device.get() : nullptr;
    std::span<const KV> compressed;
    if (device) {
        std::ranges::copy(sink, device->host().sink);
        for (int j = std::max(0, device->end[layer]-first); j < prior; ++j)
            device->local.data<KV>()[j] = ring[(first+j)%window];
    }
    for (int i = 0; i < n; ++i) {
        const int pos = start + i;
        const auto& phase = layer < 2 ? rope.plain[pos] : rope.yarn[pos];
        auto& current = ring[pos % window];
        std::copy_n(a.latent.data()+i*width, width, current.data());
        model.norm(prefix+"kv_norm", current);
        rotate(current, phase);
        round_fp8(current);
        std::array<const KV*, window + topk> rows;
        int count = 0;
        if (device) device->local.data<KV>()[prior+i] = current;
        for (int t = std::max(0, pos + 1 - window); t <= pos; ++t) {
            if (device) device->host().ids[i][count] = uint16_t(layer*SparseBatch::strip + t%SparseBatch::strip);
            else rows[count] = &ring[t%window];
            ++count;
        }
        if (layer >= 2) {
            const int bank = std::min((layer - 2) / 6, 3);
            const int ratio = layer < 20 ? 2 : 1;
            auto& c = a.shared[bank];
            if (layer == 2 + 6 * bank) {
                c.append(model, prefix+"compressor.", input[i], pos, ratio == 2, rope);
                if (a.trial && ratio == 2 && pos%2 == 0)
                    a.halves[bank][pos-a.start] = c.pending;
            }
            // A producer may have already filled future rows. Never score
            // beyond the causal prefix of this query.
            const int visible = (pos+1)/ratio;
            compressed = std::span(c.rows).first(visible);
            auto add = [&](int j) {
                if (device) device->host().ids[i][count] = uint16_t(SparseBatch::shared_base(bank)+j);
                else rows[count] = &c.rows[j];
                ++count;
            };
            if (visible <= topk) {
                for (int j = 0; j < visible; ++j) add(j);
            } else {
                if (layer == 2+6*bank) c.index(model, prefix+"indexer.", ratio, rope);
                if (layer == 2+6*bank || (layer > 20 && layer%4 == 0)) {
                    if (int(a.selected.size()) <= pos) a.selected.resize(pos+1);
                    shortlist(model, prefix+"indexer.", input[i], std::span(a.qr).subspan(i*1280,1280),
                              phase, std::span(c.keys).first(visible), a.selected[pos]);
                }
                for (int j : a.selected[pos]) add(j);
            }
        }
        auto channels = std::span(a.channels).subspan(i*heads*width,heads*width);
        if (device) device->host().count[i] = count;
        for (int h = 0; h < heads; ++h) {
            auto q = channels.subspan(h*width, width);
            rotate(q, phase);
            if (device) {
                std::ranges::copy(q, device->host().query[i][h]);
            } else {
                attend(q, std::span(rows).first(count), sink[h]);
                rotate(q, phase, true);
                round_fp8(q);
            }
        }
    }
    if (device) {
        kv_full_bytes += (prior+n+compressed.size())*sizeof(KV);
        kv_upload_bytes += device->run(layer, n, first, start+n, compressed);
        for (int i = 0; i < n; ++i) {
            const auto& phase = layer < 2 ? rope.plain[start+i] : rope.yarn[start+i];
            for (int h = 0; h < heads; ++h) {
                auto q = std::span(a.channels).subspan((i*heads+h)*width, width);
                std::ranges::copy(device->host().query[i][h], q.begin());
                rotate(q, phase, true);
                round_fp8(q);
            }
        }
    }
    model.project_batch(prefix+"wo_a", a.channels, a.grouped, n, groups);
    model.project_batch(prefix+"wo_b", a.grouped, {output.front().data(), size_t(n*dim)}, n);
}
} // namespace ae::ds
