#include "weights.hpp"
#include "backends/memory.hpp"
#include "core/binary_file.hpp"
#include "core/load_progress.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace ae::bonsai {
namespace {
bool metadata(const Container& c, const char* key, std::string_view value) {
    auto it = c.meta.find(key);
    return it != c.meta.end() && it->second == value;
}

// The GGUF sign vectors are indexed by input width. The table is small and
// shared by every occurrence of a projection of that width.
void load_signs(const Container& c, Shape shape, std::int32_t* dst) {
    const auto widths = strings(c, "prism.hadamard.sign_widths");
    const auto values = strings(c, "prism.hadamard.sign_values");
    std::set<int> expected{shape.hidden, shape.width(), shape.intermediate};
    if (widths.size() != expected.size() || values.size() != shape.signs())
        throw std::invalid_argument("unexpected Bonsai sign table");
    std::vector<std::int32_t> signs(values.size());
    std::size_t i = 0;
    for (const auto& width : widths) {
        const int n = std::stoi(width);
        if (!expected.erase(n) || i + n > signs.size())
            throw std::invalid_argument("invalid Bonsai sign vector width");
        const int offset = n == shape.hidden ? 0 : n == shape.width() ? shape.hidden : shape.signs() - n;
        auto* out = signs.data() + offset;
        for (int j = 0; j < n; ++j) {
            const auto& sign = values[i++];
            if (sign != "1" && sign != "-1") throw std::invalid_argument("invalid Bonsai sign");
            out[j] = sign == "1" ? 1 : -1;
        }
    }
    if (i != signs.size()) throw std::invalid_argument("incomplete Bonsai sign table");
    if (dst) cuda::check(cudaMemcpy(dst, signs.data(), signs.size() * sizeof(*dst), cudaMemcpyHostToDevice));
}

struct Transfer {
    const Tensor* tensor;
    std::byte* destination;
    std::byte* scales{};
    int grouped_blocks{};
    bool five{};
};

constexpr unsigned ptq = ternary::bytes(ternary::Packing::PTQ1_0);
constexpr unsigned code_bytes = ternary::width / 4;
constexpr unsigned group_bytes = 4 * ptq;

// Read the original file in increasing offset order, even though the
// execution layout places beta and alpha next to each other for one GEMV.
void upload(const Container& c, std::vector<Transfer>& jobs, const qwen::Callbacks& cb,
            std::byte* staging, int gpu, int layers) {
    load_progress::layers(gpu, 0, layers);
    load_progress::Tensors progress(gpu, 0, layers);
    if (load_progress::enabled)
        for (const auto& job : jobs) progress.expect(*job.tensor);
    std::ranges::sort(jobs, {}, [](const auto& x) { return x.tensor->offset; });
    BinaryFile file(c.path);
    std::vector<std::byte> chunk(Weights::staging_bytes);
    for (const auto& [t, dest, scales, blocks, five] : jobs) {
        // A grouped upload always contains a whole number of row pairs.
        const auto unit = blocks ? blocks * group_bytes / 2 : scales ? group_bytes : 1u;
        const auto step = chunk.size() / unit * unit;
        for (std::uint64_t i = 0; i < t->bytes; i += step) {
            if (cb.cancelled && cb.cancelled()) throw Weights::Cancelled{};
            const auto n = std::min<std::uint64_t>(t->bytes - i, step);
            file.read(t->offset + i, chunk.data(), n);
            auto* buffer = scales || blocks ? staging : dest + i;
            cuda::check(cudaMemcpy(buffer, chunk.data(), n, cudaMemcpyHostToDevice));
            if (five)
                cuda::ternary_pack_five(staging, dest + i, int(n / unit * 2), nullptr);
            else if (blocks)
                cuda::ternary_group(staging, dest + i, blocks, int(n / unit * 2), nullptr);
            if (scales)
                cuda::ternary_interleave(staging, dest + i / ptq * code_bytes,
                                         scales + i / ptq * 2, int(n / group_bytes), nullptr);
        }
        progress.submit(*t);
    }
}
} // namespace

std::uint64_t Weights::bytes(const Model& model, bool draft, bool expanded, bool decode) {
    const Shape shape = is_27b(model) ? large : compact;
    std::uint64_t bytes = shape.signs() * sizeof(std::int32_t);
    for (const auto& t : model.parts.front().tensors) {
        if (!draft && t.name.starts_with("blk.64.")) continue;
        const bool expand = expanded && t.type == "PTQ1_0" && t.name.starts_with("blk.") &&
                            !(decode && t.dims.front() == large.hidden);
        bytes += expand ? t.bytes / ptq * (code_bytes + 2) : t.bytes;
    }
    return bytes;
}

Weights::Weights(const Model& model, bool draft, void* destination, const qwen::Callbacks& cb,
                 std::byte* staging, cuda::TernaryLayout layout, bool decode, int gpu)
    : shape(is_27b(model) ? large : compact), blocks(shape.layers) {
    const auto& c = model.parts.front();
    const auto [layers, hidden, intermediate, heads, kv_heads, delta_heads, rotation] = shape;
    const int width = shape.width(), kv_width = shape.kv_width();
    auto equals = [&](const char* key, int value) { return metadata(c, key, std::to_string(value)); };
    if (!equals("qwen35.embedding_length", hidden) ||
        !equals("qwen35.feed_forward_length", intermediate) ||
        !equals("qwen35.attention.head_count", heads) ||
        !equals("qwen35.attention.head_count_kv", kv_heads) ||
        !equals("qwen35.attention.key_length", head_dim) ||
        !equals("qwen35.attention.value_length", head_dim) ||
        !equals("qwen35.ssm.conv_kernel", 4) ||
        !equals("qwen35.ssm.state_size", delta_dim) ||
        !equals("qwen35.ssm.group_count", groups) ||
        !equals("qwen35.ssm.time_step_rank", delta_heads) ||
        !equals("qwen35.ssm.inner_size", width) ||
        !equals("qwen35.full_attention_interval", interval) ||
        !equals("qwen35.rope.dimension_count", 64) ||
        !equals("prism.hadamard.block_size", rotation) ||
        !metadata(c, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard") ||
        !metadata(c, "prism.hadamard.axis", "input-last-dimension") ||
        !metadata(c, "prism.hadamard.sign_mode", "explicit") ||
        metadata(c, "prism.hadamard.tied_output", "1") != shape.tied() ||
        (!shape.tied() && !metadata(c, "prism.hadamard.gdn_v_grouped", "1")) ||
        std::stof(c.meta.at("qwen35.rope.freq_base")) != 1e7f ||
        std::stof(c.meta.at("qwen35.attention.layer_norm_rms_epsilon")) != 1e-6f)
        throw std::invalid_argument("unsupported Bonsai architecture or rotation");

    const auto& type = c.at("token_embd.weight").type;
    if (type != "PTQ1_0" && type != "Q2_0")
        throw std::invalid_argument("Bonsai supports PTQ1_0 or standard 64-value Q2_0");
    const auto pack = type == "PTQ1_0" ? ternary::Packing::PTQ1_0 : ternary::Packing::Q2_0;
    const auto inverse = strings(c, "prism.hadamard.inverse_weight_names");
    if (inverse.size() != 1 || inverse.front() != "token_embd.weight")
        throw std::invalid_argument("unexpected inverse rotation targets");
    const auto names = strings(c, "prism.hadamard.weight_names");
    std::set<std::string> targets(names.begin(), names.end());
    if (targets.size() != names.size()) throw std::invalid_argument("duplicate Bonsai rotation target");

    std::vector<Transfer> jobs;
    auto* cursor = static_cast<std::byte*>(destination);
    auto take = [&](const std::string& name, std::string_view format, std::initializer_list<int> dims) {
        const auto& t = c.at(name);
        if (t.type != format || !std::ranges::equal(t.dims, dims))
            throw std::invalid_argument("unexpected Bonsai matrix: " + name);
        auto* dst = cursor;
        jobs.push_back({&t, dst});
        if (cursor) cursor += t.bytes;
        return dst;
    };
    std::string prefix;
    auto f32 = [&](const char* name, std::initializer_list<int> dims) {
        return reinterpret_cast<const float*>(take(prefix + name, "F32", dims));
    };
    // Equal-input projections are adjacent in the device allocation. One
    // row-major product emits all channels, including Q/K/V and its gate.
    using Part = std::pair<const char*, int>;
    auto combine = [&](std::initializer_list<Part> parts, int cols = 0) {
        if (!cols) cols = hidden;
        auto* start = cursor;
        const auto first = jobs.size();
        Matrix merged{start, pack, cols, 0, prefix.empty() ? cuda::TernaryLayout::native : layout, decode};
        for (const auto& [name, rows] : parts) {
            const auto key = prefix + name + ".weight";
            if (!targets.erase(key)) throw std::invalid_argument("missing rotation: " + key);
            take(key, type, {cols, rows});
            merged.rows += rows;
        }
        if (decode && !prefix.empty() && cols == large.hidden)
            merged.layout = cuda::TernaryLayout::five;
        const bool five = merged.layout == cuda::TernaryLayout::five;
        if (five || merged.layout == cuda::TernaryLayout::grouped) {
            for (auto i = first; i < jobs.size(); ++i) {
                jobs[i].grouped_blocks = cols / ternary::width;
                jobs[i].five = five;
            }
        } else if (merged.layout == cuda::TernaryLayout::expanded) {
            // Keep a single scale plane after all rows of a merged projection.
            auto* codes = start;
            cursor = start + (cursor - start) / ptq * code_bytes;
            for (auto i = first; i < jobs.size(); ++i) {
                auto& job = jobs[i];
                const auto count = job.tensor->bytes / ptq;
                job.destination = codes;
                job.scales = cursor;
                codes += count * code_bytes;
                cursor += count * 2;
            }
        }
        return merged;
    };
    auto matrix = [&](const char* name, int cols, int rows) {
        return combine({{name, rows}}, cols);
    };

    norm = f32("output_norm.weight", {hidden});
    embedding = {take("token_embd.weight", type, {hidden, vocab}), pack, hidden, vocab};
    output = shape.tied() ? embedding : matrix("output", hidden, vocab);
    for (int i = 0; i < layers; ++i) {
        auto& layer = blocks[i];
        prefix = "blk." + std::to_string(i) + ".";
        layer.norm = f32("attn_norm.weight", {hidden});
        layer.post_norm = f32("post_attention_norm.weight", {hidden});
        layer.gate_up = combine({{"ffn_gate", intermediate}, {"ffn_up", intermediate}});
        layer.down = matrix("ffn_down", intermediate, hidden);
        if (recurrent(i)) {
            auto& r = layer.gdn;
            r.qkvz = combine({{"attn_qkv", shape.channels()}, {"attn_gate", width}});
            r.beta_alpha = f32("ssm_beta.weight", {hidden, delta_heads});
            f32("ssm_alpha.weight", {hidden, delta_heads});
            r.conv = f32("ssm_conv1d.weight", {4, shape.channels()});
            r.decay = f32("ssm_a", {delta_heads});
            r.bias = f32("ssm_dt.bias", {delta_heads});
            r.norm = f32("ssm_norm.weight", {delta_dim});
            layer.output = matrix("ssm_out", width, hidden);
        } else {
            auto& a = layer.attn;
            a.qkv = combine({{"attn_q", 2 * width}, {"attn_k", kv_width}, {"attn_v", kv_width}});
            a.qnorm = f32("attn_q_norm.weight", {head_dim});
            a.knorm = f32("attn_k_norm.weight", {head_dim});
            layer.output = matrix("attn_output", width, hidden);
        }
    }
    narrow = reinterpret_cast<std::int32_t*>(cursor);
    middle = narrow && !shape.tied() ? narrow + hidden : narrow;
    wide = middle ? middle + width : nullptr;
    load_signs(c, shape, reinterpret_cast<std::int32_t*>(cursor));
    if (cursor) cursor += shape.signs() * sizeof(std::int32_t);

    // Validate the optional block even when disabled. In that case leave
    // all 15 tensors in the file and charge neither storage nor transfer.
    const auto backbone = jobs.size();
    if (has_nextn(model)) {
        if (!draft) cursor = nullptr;
        prefix = "blk.64.";
        auto q4 = [&](const char* name, int cols, int rows) {
            return take(prefix + name + ".weight", "Q4_0", {cols, rows});
        };
        auto& d = nextn;
        d.enorm = f32("nextn.enorm.weight", {hidden});
        d.hnorm = f32("nextn.hnorm.weight", {hidden});
        d.shared_norm = f32("nextn.shared_head_norm.weight", {hidden});
        d.norm = f32("attn_norm.weight", {hidden});
        d.post_norm = f32("post_attention_norm.weight", {hidden});
        d.qnorm = f32("attn_q_norm.weight", {head_dim});
        d.knorm = f32("attn_k_norm.weight", {head_dim});
        d.eh_proj = q4("nextn.eh_proj", hidden * 2, hidden);
        d.qkv = q4("attn_q", hidden, 2 * width);
        q4("attn_k", hidden, kv_width);
        q4("attn_v", hidden, kv_width);
        d.attn_output = q4("attn_output", width, hidden);
        d.gate_up = q4("ffn_gate", hidden, intermediate);
        q4("ffn_up", hidden, intermediate);
        d.down = q4("ffn_down", intermediate, hidden);
    }
    if (!targets.empty() || jobs.size() != c.tensors.size())
        throw std::invalid_argument("incomplete Bonsai layer mapping");
    if (!draft) jobs.resize(backbone);
    if (destination) {
        upload(c, jobs, cb, staging, gpu, layers);
        cuda::check(cudaStreamSynchronize(nullptr));
    }
}

} // namespace ae::bonsai
