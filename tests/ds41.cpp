#include "deepseek/runtime.hpp"
#include "core/expert_pages.hpp"
#include "backends/memory.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <bit>
#include <iostream>
#include <stdexcept>

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
#else
int main(int argc, char** argv) try {
#endif
    const bool draft = argc == 7 && std::filesystem::path(argv[6]) == "--draft-input";
    if (draft) --argc;
    if (argc != 4 && argc != 5 && argc != 6) throw std::invalid_argument("ae_ds41_check MODEL TABLES SLOTS [READERS [GPU1_SLOTS [--draft-input]]]");
    ae::ExpertPages pages(64, 1);
    auto first = pages.acquire(0);
    auto active = pages.acquire(0);
    pages.acquire(1);
    pages.acquire(1);
    if (first.slot != -1 || active.slot != 0 || pages.acquire(1).slot != -1)
        throw std::runtime_error("admission overwrote an active page");
    pages.release(active);
    auto hit = pages.acquire(0);
    if (!hit.hit) throw std::runtime_error("second miss did not retain its page");
    pages.release(hit, false);
    auto retry = pages.acquire(0);
    if (retry.hit) throw std::runtime_error("failed read became visible");
    pages.release(retry);
    ae::cuda::check(cudaSetDevice(0));
    const int slots = std::stoi(argv[3]);
    ae::ds::ExpertDevice helper;
    if (argc == 6) helper = {1, std::stoi(argv[5])};
    ae::ds::Runtime r(argv[1], argv[2], slots, argc >= 5 ? std::stoi(argv[4]) : 3, helper, draft);
    const std::vector<int> prompt{0,128803,102240,2793,3139,12108,1148,1299,9090,4988,1503,320,128804,128822};
    auto text = r.text().encode("法国的首都是哪里？只回答城市名。");
    if (!std::equal(text.begin(), text.end(), prompt.begin()+2, prompt.end()-2))
        throw std::runtime_error("1214 tokenizer mismatch");
    auto run = [&](size_t window) {
        const auto before = r.traffic();
        const auto start = std::chrono::steady_clock::now();
        const auto token = r.begin(prompt, {}, window);
        const auto wall = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        const auto after = r.traffic();
        std::cout << "rows=" << window << " loads=" << after.loaded - before.loaded
                  << " expert_ms=" << after.elapsed_ms - before.elapsed_ms
                  << " total_ms=" << wall << std::endl;
        return token;
    };
    const int batch = run(prompt.size());
    const auto stats = r.traffic();
    const std::vector<ae::ds::Row> features(r.draft_features().begin(), r.draft_features().end());
    if (draft && features.size() != prompt.size()) throw std::runtime_error("missing DSpark inputs");
    std::cout << "expert picks=" << stats.loaded + stats.hits << " tiles=" << stats.tiles
              << " loads=" << stats.loaded << std::endl;
    const std::vector<float> ref(r.scores().begin(), r.scores().end());
    std::uint64_t fingerprint = 14695981039346656037ull;
    for (float v : ref)
        fingerprint = (fingerprint ^ std::bit_cast<std::uint32_t>(v)) * 1099511628211ull;
    std::cout << "logits fingerprint=" << fingerprint << std::endl;
    // Reuse only weights. Both prefill paths start at position zero,
    // execute all layers, and project the vocabulary exactly once.
    if (stats.loaded <= size_t(slots) && (!helper.slots || stats.loaded <= size_t(helper.slots))) {
        for (size_t n : {size_t(1), prompt.size()}) {
            if (run(n) != batch || !std::ranges::equal(ref, r.scores()))
                throw std::runtime_error("expert window changed logits");
        }
    }
    r.reset();
    int step = r.begin(std::span(prompt).first(1));
    for (size_t i = 0; i < prompt.size(); ++i) {
        if (i) step = r.next(prompt[i]);
        if (draft && r.draft_features().front() != features[i])
            throw std::runtime_error("DSpark changed input across batches");
    }
    double peak = 0;
    for (size_t i = 0; i < ref.size(); ++i)
        peak = std::max(peak, std::abs(double(r.scores()[i]) - ref[i]));
    std::cout << "batch=" << batch << " serial=" << step << " logits=" << ref.size()
              << " max_abs=" << peak << "\n";
    if (batch != step || batch != 33870 || peak > 1e-5)
        throw std::runtime_error("1214 causal prefill mismatch");
    // Force a rejection after an odd-length prefix. This also tests
    // restoring a pending compressor half that a later guess overwrote.
    auto prefix = std::span(prompt).first(12);
    r.begin(prefix);
    const int next = r.next(prompt[12]);
    const int after = r.next(next);
    const auto last = draft ? r.draft_features().back() : ae::ds::Row{};
    const std::vector<float> accepted(r.scores().begin(), r.scores().end());
    r.begin(prefix);
    auto rejected = r.verify(std::array{prompt[12], (next+1)%ae::ds::vocabulary, 42, 43});
    if (rejected != std::vector{next} || r.next(prompt[13]) != batch || !std::ranges::equal(ref, r.scores()))
        throw std::runtime_error("proposal rejection changed the continuation");
    r.begin(prefix);
    auto partial = r.verify(std::array{prompt[12], next, (after+1)%ae::ds::vocabulary});
    if (partial != std::vector{next, after} || !std::ranges::equal(accepted, r.scores()))
        throw std::runtime_error("partial acceptance changed the scores");
    if (draft) {
        if (r.draft_features().size() != 2 || r.draft_features()[1] != last)
            throw std::runtime_error("rejected rows leaked into DSpark");
        std::cout << "draft inputs=" << features.size() << " dim=" << last.size() << " exact=1" << std::endl;
    }
    std::cout << "verify rejected=1 partial=1 exact=1\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
