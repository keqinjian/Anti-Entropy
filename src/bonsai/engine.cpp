#include "engine.hpp"
#include "execution/boost_options.hpp"
#include "kernels.cuh"
#include "backends/gdn.cuh"
#include "backends/greedy.cuh"
#include "codec/batch.cuh"
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace ae::bonsai {
namespace {
using cuda::check;

int activate(int device) {
    require_cuda_host();
    check(cudaSetDevice(device));
    return device;
}

cuda::TernaryLayout layout(const Model& model, const qwen::Plan& p) {
    if (p.codec_policy != CodecPolicy::representation) return cuda::TernaryLayout::native;
    const auto raw = Weights::bytes(model, p.mtp != 0);
    return p.device_bytes - p.workspace == raw ? cuda::TernaryLayout::grouped
                                                : cuda::TernaryLayout::expanded;
}

unsigned packet_width(const qwen::Plan& p) {
    return p.batch_decode ? std::max(p.window, p.parallel) : std::max(p.mtp, p.lookup) + 1;
}
} // namespace

Engine::Workspace::Workspace(Shape shape, const qwen::Plan& p, void* base) {
    const unsigned drafts = std::max(p.mtp, p.lookup);
    const unsigned batch = p.batch_decode ? p.parallel : drafts + 1;
    const auto window = std::max(batch, p.window);
    const auto hidden = shape.hidden, intermediate = shape.intermediate;
    auto take = [&](auto*& ptr, std::size_t count) {
        using T = std::remove_reference_t<decltype(*ptr)>;
        ptr = base ? reinterpret_cast<T*>(static_cast<std::byte*>(base) + bytes) : nullptr;
        bytes += count * sizeof(T);
    };
    take(residual, window * hidden);
    take(x, window * intermediate); // also stores the rotated SwiGLU input
    take(update, window * hidden);
    take(a, window * 2 * intermediate);
    take(beta_alpha, window * 2 * shape.delta_heads);
    // Attention and GDN are disjoint. Share the larger of their two slabs.
    const auto gdn = cuda::gdn_35_scratch_floats(window, shape.delta_heads);
    take(partial, std::max(gdn, unsigned(kernels::scratch_size(shape, window, p.context))));
    // Sampling borrows the retired activations. Draft records, normalized
    // target rows and all logits must survive until the commit decision.
    bytes = std::max<std::uint64_t>(bytes, cuda::draw_bytes);
    if (drafts) take(updates, shape.delta() * drafts);
    if (p.mtp) {
        take(this->hidden, (window + 1) * hidden);
        if (p.prefix_cache) take(saved_hidden, hidden);
    }
    take(logits, batch * vocab);
    if (p.adaptive_mtp && (p.mtp == 2 || p.goal == Goal::decode) && base) guide = logits + vocab;
    // One upload supplies all positions, lane indices, and token IDs.
    take(position, packet_width(p));
    take(slots, packet_width(p));
    take(ids, window);
    take(choice, batch);
    bytes = (bytes + 127) & ~std::uint64_t(127);
}

Engine::Lane::Lane(Shape shape, float* base, bool cache)
    : state(base), keys(base + (cache ? 2 : 1) * shape.state_floats()),
      snapshot(cache ? base + shape.state_floats() : nullptr) {}

qwen::Plan plan(const Model& model, const Host& host, const Limits& limits, const qwen::Request& r) {
    qwen::detail::require_default_boost_options(r);
    if (r.cpu_int8) throw std::invalid_argument("CPU INT8 requires Flash Next");
    if (!supports(model)) throw std::invalid_argument("expected one Prism Bonsai 2B or 27B GGUF");
    const auto shape = is_27b(model) ? large : compact;
    if (limits.gpus.size() != 1 || limits.caps.size() != 1)
        throw std::invalid_argument("Bonsai requires one GPU");
    const int id = limits.gpus.front();
    const auto d = std::ranges::find(host.devices, id, &Device::ordinal);
    if (d == host.devices.end()) throw std::invalid_argument("requested GPU unavailable");
    if (!r.context || r.context > max_context || !r.window || r.window > 512)
        throw std::invalid_argument("context must be 1..262144 and window 1..512");
    if (!r.parallel || r.parallel > 8 || !r.prefill_slice || r.prefill_slice > 512)
        throw std::invalid_argument("parallel must be 1..8 and prefill slice 1..512");
    if (r.mtp > 4 || r.lookup > max_lookup || (r.adaptive_mtp && r.mtp != 2))
        throw std::invalid_argument("Bonsai accepts --mtp auto|0..4 and --lookup 0..31");
    if ((r.mtp || r.lookup) && (!is_27b(model) || r.parallel != 1 || r.batch_decode))
        throw std::invalid_argument("Bonsai drafts require 27B with a single unbatched lane");
    if (r.mtp && !has_nextn(model))
        throw std::invalid_argument("Bonsai MTP requires a GGUF containing the NextN head");
    const bool transform = r.codec_policy == CodecPolicy::representation;
    if (transform && (!is_27b(model) || model.parts.front().at("token_embd.weight").type != "PTQ1_0"))
        throw std::invalid_argument("Bonsai representation requires 27B PTQ1_0");
    if (r.batch_verify || r.cpu_experts || r.split || r.sgemm || r.projection_cache || r.replay || r.kv_pool_tokens ||
        !r.compact || r.ple_source != qwen::PleSource::automatic ||
        r.residency != qwen::Residency::automatic || r.serial_attention)
        throw std::invalid_argument("Bonsai uses resident ternary projections and exact attention");
    qwen::Plan p{};
    p.codec_policy = r.codec_policy;
    p.graph = r.dispatch != qwen::Dispatch::eager;
    p.prefix_cache = r.prefix_cache;
    p.context = r.context;
    p.parallel = r.parallel;
    p.batch_decode = r.batch_decode;
    // The deeper decode profile trades longer inter-token gaps for throughput.
    // Preserve the ordinary plan for fixed MTP, eager execution and other devices.
    const bool decode = r.goal == Goal::decode && transform && r.adaptive_mtp && p.graph && d->sm == 89;
    if (decode) p.goal = Goal::decode;
    p.mtp = r.mtp;
    p.lookup = r.lookup;
    p.adaptive_mtp = r.adaptive_mtp;
    p.mtp_cost = r.mtp_cost;
    p.window = std::min(r.context, r.window);
    const auto kv_layers = shape.full() + int(p.mtp != 0);
    const std::uint64_t kv = 2ull * kv_layers * shape.kv_width() * p.context * sizeof(float);
    const auto state_bytes = shape.state_floats() * sizeof(float);
    p.per_lane_bytes = kv + state_bytes * (p.prefix_cache ? 2 : 1);
    p.workspace = Engine::Workspace(shape, p).bytes + p.parallel * p.per_lane_bytes;
    const auto budget = gpu_budget(*d, limits.caps.front(), limits.reserve);
    const auto native = Weights::bytes(model, p.mtp != 0) + p.workspace;
    require_budget("VRAM", native, budget);
    p.device_bytes = native;
    if (transform) {
        const auto expanded = Weights::bytes(model, p.mtp != 0, true, decode) + p.workspace;
        if (expanded <= budget) {
            p.device_bytes = expanded;
            p.codec_decision = "interleave four PTQ1_0 blocks per warp, " + std::to_string(expanded - native) +
                               " extra bytes, embedding and vocabulary stay native";
        } else {
            p.codec_decision = "pair output channels at 28 bytes per PTQ1_0 block, "
                               "34-byte layout exceeds the GPU budget by " +
                               std::to_string(expanded - budget) + " B";
        }
    }
    // A longer source lookup may have reserved all verification rows already.
    // Otherwise fall back one depth at a time without exceeding the user's cap.
    const bool wide = p.device_bytes > native;
    if (p.adaptive_mtp && p.graph && d->sm == 89 && (wide || decode)) {
        p.mtp = decode && wide ? 7 : 4;
        while (p.mtp > 2) {
            const auto workspace = Engine::Workspace(shape, p).bytes + p.parallel * p.per_lane_bytes;
            const auto extra = workspace - p.workspace;
            if (p.device_bytes + extra <= budget) {
                p.workspace = workspace;
                p.device_bytes += extra;
                break;
            }
            p.mtp = p.mtp == 7 ? 4 : 2;
        }
    }
    if (decode) {
        p.codec_decision = "PTQ1_0 five-block 28 B for 5120 columns, ";
        p.codec_decision += wide ? "34 B elsewhere" : "paired 28 B elsewhere";
        p.codec_decision += "; native embedding and vocabulary, guided MTP up to " + std::to_string(p.mtp);
        if (p.lookup) p.codec_decision += ", request-local continuation";
    } else if (r.goal == Goal::decode && is_27b(model)) {
        if (!p.codec_decision.empty()) p.codec_decision += "; ";
        p.codec_decision += "standard path, fast decode requires SM89, representation, graph and automatic MTP";
    }
    require_budget("RAM", 256 * MiB, std::min(host.free_ram, limits.ram));
    p.stages.push_back({id, 0, shape.layers, p.device_bytes, 0, p.graph});
    return p;
}

Engine::Engine(const Model& m, const qwen::Plan& p, const qwen::Callbacks& cb)
    : device_(activate(p.stages.front().device)), capacity_(p.context),
      parts_(kernels::partitions(p.context)), packet_width_(packet_width(p)),
      progressive_(p.adaptive_mtp && p.mtp >= 4),
      lane_stride_(p.per_lane_bytes / sizeof(float)), allocation_(p.device_bytes),
      // The idle workspace doubles as the upload buffer for grouped PTQ blocks.
      weights_(m, p.mtp != 0, allocation_.data(), cb,
               allocation_.data() + p.device_bytes - p.workspace, layout(m, p), p.goal == Goal::decode, device_),
      w_(weights_.shape, p, allocation_.data() + p.device_bytes - p.workspace),
      packet_(2 * packet_width_ + std::max<unsigned>(packet_width_, p.window)) {
    auto* base = allocation_.data() + p.device_bytes - p.per_lane_bytes * p.parallel;
    for (unsigned i = 0; i < p.parallel; ++i) {
        auto& lane = *lanes_.emplace_back(std::make_unique<Lane>(
            weights_.shape, reinterpret_cast<float*>(base + i * p.per_lane_bytes), p.prefix_cache));
        if (p.graph) lane.decode.record(stream_, [&] { forward({lane, 1, parts_}, true); });
    }
    // Captures depend only on row count. Slot IDs live in the packet, so
    // sequences may arrive out of order or leave a partial cohort.
    if (p.graph && p.batch_decode) {
        for (int n = 2; n <= int(p.parallel); ++n)
            cohorts_[n].record(stream_, [&] { forward({*lanes_[0], n, parts_, true}, true); });
    }
    if (p.graph && (p.mtp || p.lookup)) record_speculation(p);
}

Engine::~Engine() { cudaSetDevice(device_); }
void Engine::bind() const { check(cudaSetDevice(device_)); }

void Engine::reset(unsigned slot) {
    check(cudaMemsetAsync(lanes_[slot]->state, 0, weights_.shape.state_floats() * sizeof(float), stream_));
    if (w_.hidden) check(cudaMemsetAsync(w_.hidden, 0, large.hidden * sizeof(float), stream_));
}

void Engine::snapshot(unsigned slot, bool restore, std::span<const float> scores) {
    // KV rows are append-only. Only recurrent state must be copied back.
    auto& lane = *lanes_[slot];
    float* src = lane.state;
    float* dst = lane.snapshot;
    if (restore) std::swap(src, dst);
    check(cudaMemcpyAsync(dst, src, weights_.shape.state_floats() * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    if (w_.hidden) {
        src = w_.hidden;
        dst = w_.saved_hidden;
        if (restore) std::swap(src, dst);
        check(cudaMemcpyAsync(dst, src, large.hidden * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    }
    // On a complete prefix hit no fresh target pass precedes the first
    // proposal. Use this prompt's saved distribution instead of stale logits.
    if (w_.guide && restore && !scores.empty())
        check(cudaMemcpyAsync(w_.guide, scores.data(), scores.size_bytes(), cudaMemcpyHostToDevice, stream_));
}

void Engine::block(const Layer& layer, int i, Step step) {
    const auto [lane, n, parts, batch, prompts, verify] = step;
    const auto shape = weights_.shape;
    const auto hidden = shape.hidden, rotation = shape.rotation, delta_heads = shape.delta_heads;
    const auto width = shape.width();
    auto& w = w_;
    const int* slots = batch ? w.slots : nullptr;
    auto s = stream_.handle;
    kernels::residual_norm(shape, w.residual, i ? w.update : nullptr, layer.norm, w.x, n, s);

    // Only the ternary projections live in the rotated basis. GDN beta
    // and alpha consume the original normalized row before H(sign*x).
    if (recurrent(i)) {
        const auto& r = layer.gdn;
        cuda::matmul(cuda::Encoding::F32, r.beta_alpha, w.x, w.beta_alpha, hidden, 2 * delta_heads, n, s);
        cuda::ternary_rotate(w.x, weights_.narrow, w.x, hidden, rotation, false, s, n);
        r.qkvz(w.x, w.a, n, s);
        auto advance = [&](Lane& target, int first, int count, const int* order) {
            const int index = i - i / interval;
            float* prev = target.state + index * shape.state_stride();
            cuda::gdn_35(w.a + first * r.qkvz.rows, w.beta_alpha + first * 2 * delta_heads,
                         r.conv, r.decay, r.bias, r.norm, prev, prev + shape.conv_history(),
                         w.x + first * width, count, s, order, lane_stride_, delta_heads, w.partial,
                         verify ? w.updates + index * (n - 1) : nullptr);
        };
        if (prompts.empty()) advance(lane, 0, n, slots);
        else {
            int first = 0;
            for (auto* p : prompts) {
                advance(*lanes_[p->slot], first, p->count, nullptr);
                first += p->count;
            }
        }
    } else {
        const auto& a = layer.attn;
        cuda::ternary_rotate(w.x, weights_.narrow, w.x, hidden, rotation, false, s, n);
        a.qkv(w.x, w.a, n, s);
        const auto extent = std::size_t(capacity_) * shape.kv_width();
        auto* keys = lane.keys + (i / interval) * 2 * extent;
        kernels::attention(shape, w.a, a.qnorm, a.knorm, keys, keys + extent,
                           {w.position, slots, lane_stride_}, w.partial, w.x, parts, n, s);
    }
    cuda::ternary_rotate(w.x, weights_.middle, w.x, width, rotation, false, s, n);
    layer.output(w.x, w.update, n, s);
    kernels::residual_norm(shape, w.residual, w.update, layer.post_norm, w.x, n, s);
    cuda::ternary_rotate(w.x, weights_.narrow, w.x, hidden, rotation, false, s, n);
    layer.gate_up(w.x, w.a, n, s);
    cuda::ternary_swiglu(w.a, weights_.wide, w.x, shape.intermediate, rotation, s, n);
    layer.down(w.x, w.update, n, s);
}

void Engine::forward(Step step, bool output) {
    const int n = step.rows;
    const auto shape = weights_.shape;
    const int hidden = shape.hidden, rotation = shape.rotation;
    const auto& table = weights_.embedding;
    auto& w = w_;
    const auto s = stream_.handle;
    cuda::ternary_rows(table.pack, table.data, w.ids, w.residual, hidden, n, s);
    cuda::ternary_rotate(w.residual, weights_.narrow, w.residual, hidden, rotation, true, s, n);
    for (int i = 0; i < shape.layers; ++i) block(weights_.blocks[i], i, step);
    if (!output && !w.hidden) return;
    int count = step.batch || step.verify ? n : 1;
    const float* normalized = w.x;
    if (w.hidden) {
        kernels::residual_norm(shape, w.residual, w.update, weights_.norm, w.hidden + hidden, n, s);
        if (!step.verify) consume(n, false);
        if (!output) return;
        normalized = w.hidden + (n - count + 1) * hidden;
    } else if (step.prompts.empty()) {
        const int first = (n - count) * hidden;
        kernels::residual_norm(shape, w.residual + first, w.update + first, weights_.norm, w.x, count, s);
    } else {
        count = 0;
        int first = 0;
        for (auto* p : step.prompts) {
            first += p->count;
            if (!p->complete()) continue;
            const int i = (first - 1) * hidden;
            kernels::residual_norm(shape, w.residual + i, w.update + i, weights_.norm, w.x + count * hidden, 1, s);
            ++count;
        }
    }
    cuda::ternary_rotate(normalized, weights_.narrow, w.x, hidden, rotation, false, s, count);
    weights_.output(w.x, w.logits, count, s);
}

int Engine::step(unsigned slot, int position, std::span<const int> ids, bool output,
                 std::vector<float>* logits, cuda::Draw draw) {
    auto& lane = *lanes_[slot];
    packet_[0] = position;
    std::copy(ids.begin(), ids.end(), packet_.begin() + 2 * packet_width_);
    check(cudaMemcpyAsync(w_.position, packet_.data(), (ids.size() + 2 * packet_width_) * sizeof(int),
                          cudaMemcpyHostToDevice, stream_));
    if (output && ids.size() == 1 && lane.decode) lane.decode.launch(stream_);
    else forward({lane, int(ids.size()), kernels::partitions(position + int(ids.size()))}, output);
    int id = -1;
    if (output && logits) {
        read_scores(*logits, 0);
    } else if (output) {
        cuda::sample_logits(w_.logits, w_.choice, vocab, draw, w_.residual, stream_);
        check(cudaMemcpyAsync(&id, w_.choice, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    }
    if (output) guide(0);
    stream_.wait();
    return id;
}

void Engine::read_scores(std::vector<float>& dst, int row, int count) {
    dst.resize(count * vocab);
    check(cudaMemcpyAsync(dst.data(), w_.logits + row * vocab, dst.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, stream_));
}

void Engine::batch(std::span<Row*> rows, bool prompt) {
    for (auto* row : rows) {
        if (!row->position) reset(row->slot);
        else if (row->restore) snapshot(row->slot, true);
    }
    if (rows.size() == 1) {
        auto& r = *rows.front();
        r.id = step(r.slot, r.position, r.input.first(r.count), r.complete(), r.logits, r.draw);
        return;
    }

    // Rows of a prompt share one lane and advance its recurrence in order.
    // Only completed prompts have a final residual to project and sample.
    std::array<Row*, 8> completed;
    int n = 0, total = 0, end = 0;
    bool greedy = true;
    for (auto* row : rows) {
        auto& r = *row;
        std::iota(packet_.begin() + total, packet_.begin() + total + r.count, r.position);
        std::fill_n(packet_.begin() + packet_width_ + total, r.count, r.slot);
        std::copy_n(r.input.begin(), r.count, packet_.begin() + 2 * packet_width_ + total);
        total += r.count;
        end = std::max(end, r.position + int(r.count));
        if (r.complete()) {
            completed[n++] = row;
            greedy &= !r.logits && r.draw.greedy();
        }
        if (!prompt) {
            ++r.stats.coalesced_tokens;
            r.stats.coalesced_rows += unsigned(rows.size());
        }
    }
    check(cudaMemcpyAsync(w_.position, packet_.data(), (2 * packet_width_ + total) * sizeof(int),
                          cudaMemcpyHostToDevice, stream_));
    if (prompt) forward({*lanes_[0], total, kernels::partitions(end), true, rows}, n != 0);
    else if (cohorts_[n]) cohorts_[n].launch(stream_);
    else forward({*lanes_[0], n, parts_, true}, true);
    if (!n) { stream_.wait(); return; }
    const auto group = std::span(completed).first(n);

    // A traced request needs only its own complete logits. Sampling and
    // RNG state stay local to the request, even in a mixed cohort.
    int sampled = greedy ? n : 0;
    if (greedy) {
        cuda::greedy(w_.logits, w_.choice, vocab, n, stream_, w_.residual);
    } else {
        for (int j = 0; j < n; ++j) {
            auto& r = *group[j];
            if (r.logits) read_scores(*r.logits, j);
            else cuda::sample_logits(w_.logits + j * vocab, w_.choice + sampled++, vocab,
                                     r.draw, w_.residual, stream_);
        }
    }
    std::array<int, 8> tokens;
    if (sampled)
        check(cudaMemcpyAsync(tokens.data(), w_.choice, sampled * sizeof(int), cudaMemcpyDeviceToHost, stream_));
    stream_.wait();
    int j = 0;
    for (auto* r : group) if (!r->logits) r->id = tokens[j++];
}

} // namespace ae::bonsai
