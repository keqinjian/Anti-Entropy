#include "bonsai/runtime.hpp"
#include "execution/draft_policy.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using namespace ae;
using namespace ae::qwen;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check_source_lookup() {
    std::array<int, 96> prompt;
    std::iota(prompt.begin(), prompt.end(), 100);
    prompt[22] = prompt[20];
    std::vector<int> ids(prompt.begin(), prompt.end());
    ids.insert(ids.end(), prompt.begin() + 8, prompt.begin() + 16);
    draft::SourceLookup lookup;
    auto guess = [&] { return lookup.propose(ids, 31, prompt.size(), true); };
    auto commit = [&](std::initializer_list<int> tokens) {
        lookup.observe(ids, {tokens.begin(), tokens.size()});
        ids.insert(ids.end(), tokens);
    };
    auto first = guess();
    require(first.size() == 7 && first.front() == 116 && first[4] == 120, "short alignment probe");
    commit({116, 117, 118, 119, 507});
    auto edited = guess();
    require(edited.size() == 31 && edited[0] == 121 && edited[1] == 507, "source replacement");
    commit({700});
    const auto retry = guess();
    require(!retry.empty() && retry.front() == 121, "lost source alignment on inserted token");
    commit({701});
    require(guess().empty(), "source cursor did not release after two rejections");
    for (int i = 0; i < 32; ++i) ids.push_back(800 + i % 16);
    require(guess().size() == 4, "unconfirmed period must use a short probe");
    commit({800, 801, 802, 803, 804});
    auto cycle = guess();
    require(cycle.size() == 31 && cycle[16] == 805 && cycle[30] == 803, "confirmed period");

    // Expand one source token into two. Three unchanged tokens establish
    // the new alignment, so the second occurrence needs no correction.
    lookup = ae::draft::SourceLookup{};
    prompt[22] = 122;
    prompt[26] = 120;
    ids.assign(prompt.begin(), prompt.end());
    ids.insert(ids.end(), prompt.begin() + 8, prompt.begin() + 16);
    guess();
    commit({116, 117, 118, 119, 507});
    guess();
    commit({700});
    require(guess().size() == 4, "short insertion retry");
    commit({121, 122, 123, 124, 125});
    auto expansion = guess();
    require(expansion.size() == 31 && expansion[0] == 507 && expansion[1] == 700 &&
            expansion[2] == 127, "source and target advanced by different amounts");
}

struct Replay {
    std::vector<float> scores;
    std::vector<int> continuation, sampled;
};

// Independent NumPy FP64 reconstruction of all 64 blocks.  The prompt
// has 27 tokens.  Its final token, then "9" and "5", predict these rows.
void reference(unsigned row, std::span<const float> logits, int id) {
    constexpr int ids[] = {24, 20, 248046};
    constexpr double winners[] = {22.44086143, 24.35625302, 24.03434494};
    require(row < 3 && id == ids[row] && logits.size() == 248320, "27B token sequence drift");
    require(std::abs(logits[id] - winners[row]) < 3e-4, "27B FP64 reference drift");
    if (!row)
        require(std::abs(logits[18] - 13.94386137) < 3e-4 && std::abs(logits[248046] - 13.82066162) < 3e-4,
                "27B first-step alternative scores drift");
}

Replay replay(const Model& model, const Host& host, Limits limits, unsigned depth) {
    Request req;
    req.context = 512;
    req.window = depth ? 16 : 128;
    req.mtp = depth;
    if (depth) {
        // At 7 GiB the 34-byte layout cannot fit. Verify the grouped
        // 28-byte path against the native target without an extra load.
        limits.caps.front() = 7168 * MiB;
        req.codec_policy = CodecPolicy::representation;
    }
    req.prefix_cache = true;
    req.prompt = "Please reply with only the result of 37 + 58.";
    req.max_tokens = 8;
    bonsai::Runtime runtime(model, host, limits, req);
    Callbacks trace;
    Replay result;
    unsigned rows = 0;
    trace.on_sample = [&](auto logits, int id) {
        reference(rows++, logits, id);
        result.scores.insert(result.scores.end(), logits.begin(), logits.end());
    };
    const auto first = runtime.run(req, trace);
    require(first.reason == "stop" && first.prompt_tokens == 27 && rows == 3, "27B chat mismatch");
    const auto hit = runtime.run(req);
    require(hit.cached_tokens == 27 && hit.history_recomputed == 4 && hit.generated == first.generated,
            "27B snapshot restore failed");

    req.messages = {{"user", req.prompt}, {"assistant", "95"}, {"user", "再加 1 等于几？请只写数字。"}};
    req.preserve_thinking = true;
    req.prompt.clear();
    const auto appended = runtime.run(req);
    req.principal = "independent";
    const auto fresh = runtime.run(req);
    require(appended.cached_tokens == 29 && !fresh.cached_tokens && fresh.generated == appended.generated,
            "27B prefix or principal isolation failure");
    result.continuation = appended.generated;

    // Default history drops the generation-only thinking markers.
    req = Request{};
    req.prompt = "Please reply with only the result of 37 + 58.";
    req.max_tokens = 8;
    runtime.run(req);
    req.messages = {{"user", req.prompt}, {"assistant", "95"}, {"user", "再加 1 等于几？请只写数字。"}};
    req.prompt.clear();
    const auto stable = runtime.run(req);
    req.principal = "independent";
    const auto cold = runtime.run(req);
    require(stable.cached_tokens == 23 && !cold.cached_tokens && stable.generated == cold.generated,
            "27B default chat checkpoint mismatch");

    req.messages.clear();
    req.prompt = "Describe the first rain of spring in one paragraph.";
    req.max_tokens = 48;
    req.sampling = {.temperature = .8f, .top_p = .95f, .top_k = 20, .seed = 421};
    const auto sample = runtime.run(req);
    if (depth)
        require(sample.verified_batches && sample.accepted < sample.proposed && sample.repaired,
                "27B did not exercise a partial speculative commit");
    result.sampled = sample.generated;

    // The last successful write can be the point at which the reader closes.
    req.max_tokens = 1;
    bool disconnected = false;
    Callbacks closing;
    closing.emit = [&](auto) { disconnected = true; };
    closing.cancelled = [&] { return disconnected; };
    const auto cancelled = runtime.run(req, closing);
    require(disconnected && cancelled.reason == "cancelled" && cancelled.generated.size() == 1,
            "27B missed last-write cancellation");
    const auto retry = runtime.run(req);
    require(!retry.cached_tokens && retry.generated == cancelled.generated,
            "27B published cancelled history or changed the seeded retry");
    return result;
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
#else
int main(int argc, char** argv) try {
#endif
    require(argc == 2, "usage: ae_bonsai27_test <PTQ1_0-mtp.gguf>");
    check_source_lookup();
    const auto model = ae::read_model(std::array{std::filesystem::path(argv[1])});
    require(ae::bonsai::has_nextn(model), "expected Bonsai 2.5 27B with NextN");
    ae::Limits limits;
    limits.gpus = {0};
    limits.caps = {8192 * ae::MiB};
    limits.reserve = 1536 * ae::MiB;
    const auto host = ae::probe(limits.gpus);
    const auto target = replay(model, host, limits, 0);
    const auto draft = replay(model, host, limits, 3);
    require(target.continuation == draft.continuation && target.sampled == draft.sampled,
            "27B MTP diverged from target sampling");
    require(target.scores == draft.scores, "27B MTP changed verified target logits");
    std::cout << "Bonsai 27B target and MTP3 matched " << target.scores.size() << " logits\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
