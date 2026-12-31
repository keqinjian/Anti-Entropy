#include "execution/draft_policy.hpp"
#include "runtime.hpp"
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <chrono>
#include <numeric>
#include <stdexcept>

namespace ae::ds {
namespace {
using Four = std::array<double,4>;
struct Mix {
    std::array<float,4> pre;
    Four post;
    std::array<Four,4> residual;
};

Mix coefficients(Model& model, const Streams& x, const std::string& key) {
    const auto matrix = model.mix_columns(key + "_fn");
    std::array<float,24> bias;
    std::array<float,3> scale;
    model.read(key + "_base", bias);
    model.read(key + "_scale", scale);

    double energy = 0;
    std::array<double,24> a{};
    auto w = matrix.data();
#if defined(__AVX2__)
    __m256d sums[6]{};
#endif
    for (const auto& row : x) for (float v : row) {
        energy += double(v) * v;
#if defined(__AVX2__)
        const auto value = _mm256_set1_pd(v);
        for (int i = 0; i < 6; ++i) {
            const auto col = _mm256_cvtps_pd(_mm_loadu_ps(w + i*4));
            // FP32 products are exactly representable in binary64.
            sums[i] = _mm256_fmadd_pd(col, value, sums[i]);
        }
#else
        for (int i = 0; i < 24; ++i) a[i] += double(w[i]) * v;
#endif
        w += 24;
    }
#if defined(__AVX2__)
    for (int i = 0; i < 6; ++i) _mm256_storeu_pd(a.data() + i*4, sums[i]);
#endif
    const double norm = 1. / std::sqrt(energy / (4 * x[0].size()) + 1e-20);
    for (int i = 0; i < 24; ++i)
        a[i] = a[i] * norm * scale[std::min(i/4,2)] + bias[i];

    Mix mix;
    constexpr double eps = 1e-6;
    auto& c = mix.residual;
    for (int i = 0; i < 4; ++i) {
        mix.pre[i] = float(1. / (1. + std::exp(-a[i])) + eps);
        mix.post[i] = 2. / (1. + std::exp(-a[4+i]));
        auto begin = a.begin() + 8 + 4*i;
        double max = *std::max_element(begin, begin+4);
        for (int j = 0; j < 4; ++j) c[i][j] = std::exp(begin[j] - max);
    }
    // First normalize each row as softmax + epsilon. Then alternate axes.
    for (int iter = 0; iter < 20; ++iter) {
        for (auto& row : c) {
            const double sum = std::accumulate(row.begin(), row.end(), 0.);
            for (auto& v : row) v = iter ? v / (sum + eps) : v / sum + eps;
        }
        for (int j = 0; j < 4; ++j) {
            double mass = eps;
            for (const auto& row : c) mass += row[j];
            for (auto& row : c) row[j] /= mass;
        }
    }
    return mix;
}

void combine(Streams& x, const Mix& mix, const Row& update) {
    for (size_t d = 0; d < update.size(); ++d) {
        Four next{};
        for (int j = 0; j < 4; ++j) {
            next[j] = mix.post[j] * update[d];
            for (int i = 0; i < 4; ++i) next[j] += mix.residual[i][j] * x[i][d];
        }
        for (int j = 0; j < 4; ++j) x[j][d] = float(next[j]);
    }
}


Row premix(Model& model, const Streams& h, const std::array<float, 4>& pre, const std::string& norm) {
    Row x{};
    for (int s = 0; s < 4; ++s)
        for (size_t j = 0; j < x.size(); ++j) x[j] += pre[s] * h[s][j];
    model.norm(norm, x);
    return x;
}

Experts::Selection select(Model& model, const std::string& p, const Row& x) {
    std::array<float, 384> scores, bias;
    std::array<int, 384> order;
    model.project(p + "gate", x, scores);
    model.read(p + "gate.bias", bias);
    for (auto& v : scores) v = std::sqrt(v > 20 ? v : std::log1p(std::exp(v)));

    std::array<int, 6> ids;
    std::array<float, 6> weights;
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort_copy(order.begin(), order.end(), ids.begin(), ids.end(), [&](int a, int b) {
        const float sa = scores[a] + bias[a], sb = scores[b] + bias[b];
        return sa == sb ? a < b : sa > sb;
    });
    // The correction bias selects experts, but their mixture uses raw scores.
    float mass = 0;
    for (int e : ids) mass += scores[e];
    for (int i = 0; i < 6; ++i) weights[i] = 1.5f * scores[ids[i]] / (mass + 1e-20f);
    return {ids, weights};
}

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

int winner(std::span<const float> logits) {
    if (!std::ranges::all_of(logits, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("non-finite DeepSeek logits");
    return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
}
}

Runtime::Runtime(const std::filesystem::path& root, const std::filesystem::path& tables, int slots, int readers,
                 ExpertDevice helper, bool draft_input)
    : model(root, tables, draft_input), engram(model), experts(slots, readers, helper),
      logits(vocabulary), capture(draft_input) {
    const auto& embed = model.tensor("embed.weight");
    if (embed.type != "BF16" || embed.dims != std::vector<uint64_t>{5120,vocabulary})
        throw std::invalid_argument("expected DeepSeek V4.1 Flash 1214 embedding");
}

void Runtime::project_committed(size_t count) {
    if (!capture) return;
    projected.resize(count);
    constexpr size_t width = std::tuple_size_v<Row>;
    for (size_t i = 0; i < count; i += Experts::window) {
        const size_t n = std::min<size_t>(count-i, Experts::window);
        model.project_batch("mtp.0.main_proj", {targets[i][0].data(), n*3*width},
                            {projected[i].data(), n*width}, int(n));
    }
    for (auto& row : projected) model.norm("mtp.0.main_norm", row);
}

int Runtime::extend(std::span<const int> tokens, const std::function<bool()>& closed, size_t window,
                    std::vector<int>* decisions) {
    struct State {
        Streams h;
        std::array<float,4> pre{1,0,0,0};
    };
    const auto start = history.size();
    if (start + tokens.size() > context) throw std::out_of_range("DeepSeek context exceeded");
    if (std::ranges::any_of(tokens, [](int t){ return t < 0 || t >= vocabulary; }))
        throw std::out_of_range("DeepSeek token out of range");

    std::vector<State> states(tokens.size());
    if (capture) targets.resize(tokens.size());
    history.insert(history.end(), tokens.begin(), tokens.end());
    for (size_t t = 0; t < tokens.size(); ++t) {
        std::array<uint16_t,5120> bits;
        model.raw("embed.weight", size_t(tokens[t])*sizeof(bits), bits.data(), sizeof(bits));
        auto& h = states[t].h;
        for (size_t i = 0; i < bits.size(); ++i)
            h[0][i] = std::bit_cast<float>(unsigned(bits[i]) << 16);
        for (int i = 1; i < 4; ++i) h[i] = h[0];
    }
    // Process the whole prompt at each layer. Its working set now contains
    // at most 384 routed experts instead of all 15,360 across the network.
    const size_t batch = std::min(tokens.size(), window);
    std::vector<Mix> mixes(batch), pre_attention(batch);
    std::vector<Row> query(batch), attended(batch);
    std::vector<Row> input(batch), output(batch), shared(batch);
    std::vector<Experts::Selection> routes(batch);
    for (int layer = 0; layer < 40; ++layer) {
        auto p = "layers." + std::to_string(layer) + ".";
        const auto ffn = p + "ffn.";
        for (size_t start_row = 0; start_row < tokens.size(); start_row += batch) {
            const auto n = std::min(batch, tokens.size() - start_row);
            size_t ready = 0;
            auto route = [&](int row) {
                if (size_t(row) < ready) return;
                if (closed && closed()) throw std::runtime_error("request cancelled");
                // Get a route out immediately on a cold window, then amortize
                // attention and routing launches while the banks are reading.
                const size_t first = row;
                ready = first == 0 && n > 8 ? 1 : std::min(first+8, n);
                auto tick = Clock::now();
                for (size_t i = first; i < ready; ++i) {
                    const auto t = start_row+i;
                    auto& [h, pre] = states[t];
                    if (layer == 1 || layer == 14)
                        engram.apply(model, layer, std::span(history).first(start+t+1), h);
                    // DSpark consumes the four-stream mean before attention
                    // in layers 37, 38 and 39, not their post-layer output.
                    if (capture && layer >= 37) {
                        auto& mean = targets[t][layer-37];
                        for (size_t j = 0; j < mean.size(); ++j)
                            mean[j] = ((h[0][j] + h[1][j]) + (h[2][j] + h[3][j])) * .25f;
                    }
                    pre_attention[i] = coefficients(model, h, p+"hc_attn");
                    query[i] = premix(model, h, pre, p+"attn_norm");
                }
                elapsed.mix_route_ms += ms(tick);
                tick = Clock::now();
                attention->batch(model, layer, int(start+start_row+first),
                                 std::span(query).subspan(first, ready-first),
                                 std::span(attended).subspan(first, ready-first));
                elapsed.attention_ms += ms(tick);
                tick = Clock::now();
                for (size_t i = first; i < ready; ++i) {
                    auto& h = states[start_row+i].h;
                    combine(h, pre_attention[i], attended[i]);
                    mixes[i] = coefficients(model, h, p+"hc_ffn");
                    input[i] = premix(model, h, pre_attention[i].pre, p+"ffn_norm");
                    routes[i] = select(model, ffn, input[i]);
                }
                elapsed.mix_route_ms += ms(tick);
            };
            experts.run(model, layer, std::span(input).first(n), std::span(routes).first(n),
                        std::span(output).first(n), route, [&] {
                const auto tick = Clock::now();
                model.shared_batch(ffn, std::span(input).first(n), std::span(shared).first(n));
                elapsed.shared_ms += ms(tick);
            });
            const auto merge = Clock::now();
            for (size_t i = 0; i < n; ++i) {
                auto& [h, pre] = states[start_row+i];
                for (size_t j = 0; j < output[i].size(); ++j) output[i][j] += shared[i][j];
                combine(h, mixes[i], output[i]);
                pre = mixes[i].pre;
            }
            elapsed.mix_route_ms += ms(merge);
        }
    }
    const auto tick = Clock::now();
    if (decisions) {
        for (size_t i = 0; i < tokens.size(); ++i)
            input[i] = premix(model, states[i].h, states[i].pre, "norm");
        verification.resize(tokens.size()*vocabulary);
        model.project_batch("head", {input.front().data(), tokens.size()*input[0].size()},
                            verification, int(tokens.size()));
        for (size_t i = 0; i < tokens.size(); ++i) {
            auto scores = std::span(verification).subspan(i*vocabulary, vocabulary);
            const int best = winner(scores);
            decisions->push_back(best);
            if (best == 1 || i+1 == tokens.size() || best != tokens[i+1]) {
                std::ranges::copy(scores, logits.begin());
                break;
            }
        }
        elapsed.head_ms += ms(tick);
        project_committed(decisions->size());
        return decisions->back();
    }
    const auto& last = states.back();
    model.project("head", premix(model, last.h, last.pre, "norm"), logits);
    elapsed.head_ms += ms(tick);
    project_committed(tokens.size());
    return winner(logits);
}

void Runtime::reset() {
    attention.reset();
    history.clear();
    projected.clear();
}

int Runtime::begin(std::span<const int> prompt, const std::function<bool()>& closed, size_t window) try {
    if (prompt.empty() || prompt.size() > context) throw std::invalid_argument("invalid prompt length");
    // Reuse only a complete causal state. A rolling window cannot be rolled
    // back to an arbitrary common prefix after an edit or a branch.
    if (!attention || prompt.size() <= history.size() ||
        !std::equal(history.begin(), history.end(), prompt.begin())) {
        reset();
        attention = std::make_unique<Attention>();
    }
    elapsed = {};
    attention->kv_upload_bytes = attention->kv_full_bytes = 0;
    reused = history.size();
    if (!window || window > Experts::window) throw std::invalid_argument("invalid expert window");
    return extend(prompt.subspan(reused), closed, window);
} catch (...) {
    reset();
    throw;
}

int Runtime::next(int token) try {
    if (!attention) throw std::logic_error("DeepSeek session has not started");
    return extend({&token, 1});
} catch (...) {
    reset();
    throw;
}

std::vector<int> Runtime::verify(std::span<const int> ids) try {
    if (!attention || ids.empty() || ids.size() > Experts::window || history.size()+ids.size() > context)
        throw std::invalid_argument("invalid target verification window");
    const auto start = history.size();
    attention->checkpoint(int(start), int(ids.size()));
    std::vector<int> decisions;
    extend(ids, {}, Experts::window, &decisions);
    attention->commit(int(decisions.size()));
    history.resize(start+decisions.size());
    ++elapsed.batches;
    elapsed.proposals += ids.size()-1;
    elapsed.accepted += decisions.size()-1;
    return decisions;
} catch (...) {
    reset();
    throw;
}

int Decoder::next(Runtime& engine, int token, int remaining) {
    if (!depth) return engine.next(token);
    emitted.push_back(token);
    if (cursor < ready.size()) return ready[cursor++];
    auto guess = draft::consensus(source, emitted, std::min<int>(depth, remaining-1));
    auto end = std::find_if(guess.begin(), guess.end(), [](int id) { return id < 2 || id >= 128799; });
    guess = guess.first(end - guess.begin());
    if (guess.size() < 2) return engine.next(token);
    std::vector<int> ids{token};
    ids.insert(ids.end(), guess.begin(), guess.end());
    ready = engine.verify(ids);
    cursor = 1;
    return ready.front();
}
} // namespace ae::ds
