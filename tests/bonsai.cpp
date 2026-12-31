#include "bonsai/runtime.hpp"
#include <array>
#include <barrier>
#include <future>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace ae;
using namespace ae::qwen;

// Independent dense FP64 reconstruction from Q2_0. The two formats share
// ternary symbols, so cross-checking just their outputs can miss common bugs.
void check_reference(std::span<const float> logits) {
    if (logits.size() != 248320 || !(std::abs(logits[24] - 25.34990125) < 2e-4) ||
        !(std::abs(logits[16] - 25.13547436) < 2e-4) ||
        !(std::abs(logits[248068] - 16.68127155) < 2e-4))
        throw std::runtime_error("Bonsai first-step logits drift");
}

void check_cohorts(bonsai::Runtime& runtime) {
    constexpr int count = 4;
    std::array<Request, count> requests;
    std::array<Completion, count> expected;
    for (int i = 0; i < count; ++i) {
        auto& r = requests[i];
        r.principal = "client-" + std::to_string(i);
        r.prompt = "Write a Python function to count primes below " + std::to_string(i * 127 + 7) + ".";
        if (i == 1) r.effort = Effort::high;
        if (i == 2) r.prompt += std::string(140, '1'); // different rotary and attention partition
        if (i % 2) r.sampling = {.temperature = .7f, .top_p = .9f, .top_k = 20, .seed = unsigned(i)};
        r.max_tokens = 7 + i;
        r.cpu_sampling = i == 3;
        expected[i] = runtime.run(r);
        r.principal += "-new"; // force fresh prefills on the concurrent replay
    }

    for (bool warm : {false, true}) {
        std::barrier start(count);
        std::array<std::future<Completion>, count> jobs;
        for (int i = count - 1; i >= 0; --i) {
            jobs[i] = std::async(std::launch::async, [&, i] {
                start.arrive_and_wait();
                return runtime.run(requests[i]);
            });
        }
        unsigned shared = 0;
        for (int i = 0; i < count; ++i) {
            auto result = jobs[i].get();
            if (result.cached_tokens != (warm ? expected[i].prompt_tokens : 0) || result.generated != expected[i].generated)
                throw std::runtime_error("Bonsai mixed cohort diverged from serial replay");
            shared += result.coalesced_tokens;
        }
        if (!shared) throw std::runtime_error("Bonsai batch decode path was not exercised");
    }
}

std::vector<float> replay(const Model& model, const Host& host, const Limits& limits, bool fast) {
    Request r;
    r.prompt = "Please reply with only the result of 37 + 58.";
    r.window = fast ? 128 : 1;
    r.dispatch = fast ? Dispatch::graph : Dispatch::eager;
    r.max_tokens = 6;
    r.prefix_cache = true;
    r.parallel = fast ? 4 : 1;
    r.batch_decode = fast;
    bonsai::Runtime runtime(model, host, limits, r);
    Callbacks cb;
    std::string answer;
    std::vector<float> scores;
    cb.on_sample = [&](std::span<const float> logits, int) {
        if (scores.empty()) check_reference(logits);
        scores.insert(scores.end(), logits.begin(), logits.end());
    };
    cb.emit = [&](std::string_view text) { answer += text; };
    const auto first = runtime.run(r, cb);
    if (answer != "95" || first.prompt_tokens != 27 || first.reason != "stop" ||
        first.generated != std::vector{24, 20, 248046})
        throw std::runtime_error("Bonsai chat replay mismatch");

    if (fast) {
        const auto hit = runtime.run(r);
        if (hit.generated != first.generated || hit.cached_tokens != first.prompt_tokens)
            throw std::runtime_error("Bonsai prompt snapshot not restored");
        r.max_tokens = 1;
        if (runtime.run(r).cached_tokens != first.prompt_tokens) throw std::runtime_error("first-token cache miss");
        r.max_tokens = 6;
        r.messages = {{"user", r.prompt}, {"assistant", answer}, {"user", "再加 1 等于几？"}};
        r.prompt.clear();
        r.preserve_thinking = true;
        const auto appended = runtime.run(r);
        r.principal = "other";
        const auto fresh = runtime.run(r);
        if (appended.cached_tokens != 29 || fresh.cached_tokens || fresh.generated != appended.generated)
            throw std::runtime_error("Bonsai continuation mismatch or cross-principal cache hit");

        r.effort = Effort::high;
        r.sampling = {.temperature = .8f, .top_p = .95f, .top_k = 20};
        const auto sampled = runtime.run(r);
        r.cpu_sampling = true;
        if (runtime.run(r).generated != sampled.generated)
            throw std::runtime_error("Bonsai seeded CPU and device sampling disagree");
        check_cohorts(runtime);
    }
    return scores;
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
#else
int main(int argc, char** argv) try {
#endif
    if (argc != 3) throw std::runtime_error("usage: ae_bonsai_test <PTQ1_0.gguf> <Q2_0.gguf>");
    ae::Limits limits;
    limits.gpus = {0};
    limits.caps = {1024 * ae::MiB};
    auto host = ae::probe(limits.gpus);
    auto run = [&](int i) {
        auto model = ae::read_model(std::array{std::filesystem::path(argv[i])});
        return replay(model, host, limits, i == 1);
    };
    const auto a = run(1), b = run(2);
    if (a.size() != 3 * 248320 || b.size() != a.size()) throw std::runtime_error("missing score rows");
    double err = 0, energy = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - b[i];
        err += d * d;
        energy += double(b[i]) * b[i];
    }
    const double rel = std::sqrt(err / energy);
    if (!(rel < 2e-5)) throw std::runtime_error("Bonsai serial / batch mismatch");
    std::cout << "PTQ1_0 graph vs Q2_0 serial logits=" << a.size() << " rel_l2=" << rel << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
