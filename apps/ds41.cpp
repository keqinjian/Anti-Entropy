#include "deepseek/runtime.hpp"
#include "backends/memory.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#endif

#ifdef AE_SERVER
namespace ae::ds { void serve(Runtime& engine, int port, int gpu, unsigned lookup); }
#endif

namespace {
using namespace ae::ds;
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

int run(const std::vector<std::string>& args) {
    std::filesystem::path model, tables;
    std::string prompt;
    int slots = 240, readers = 3, count = 32, gpu = 0, port = 0;
    ExpertDevice helper;
    int lookup = 0;
    bool raw = false, trace = false;
    std::vector<int> ids;
    for (size_t i = 1; i < args.size(); ++i) {
        const auto& key = args[i];
        auto value = [&]() -> const std::string& {
            if (++i == args.size()) throw std::invalid_argument("missing value for " + key);
            return args[i];
        };
        if (key == "--model") model = std::filesystem::u8path(value());
        else if (key == "--tables") tables = std::filesystem::u8path(value());
        else if (key == "--prompt") prompt = value();
#ifdef AE_SERVER
        else if (key == "--serve") {
            port = std::stoi(value());
            if (port < 1 || port > 65535) throw std::invalid_argument("invalid HTTP port");
        }
#endif
        else if (key == "--slots") slots = std::stoi(value());
        else if (key == "--readers") readers = std::stoi(value());
        else if (key == "--expert-gpu") helper.gpu = std::stoi(value());
        else if (key == "--expert-slots") helper.slots = std::stoi(value());
        else if (key == "--expert-pinned-mib") {
            const int mib = std::stoi(value());
            if (mib < 0) throw std::invalid_argument("negative expert RAM budget");
            helper.ram_bytes = size_t(mib) << 20;
        }
        else if (key == "--lookup") lookup = std::stoi(value());
        else if (key == "--gpu") gpu = std::stoi(value());
        else if (key == "--max-tokens") count = std::stoi(value());
        else if (key == "--trace") trace = true;
        else if (key == "--raw") raw = true;
        else if (key == "--ids") {
            std::istringstream in(value());
            std::string s;
            while (std::getline(in,s,',')) ids.push_back(std::stoi(s));
        } else throw std::invalid_argument("unknown option " + key);
    }
    if (lookup < 0 || lookup >= Experts::window || (lookup && trace))
        throw std::invalid_argument("--lookup expects 0..31 and cannot be combined with per-step --trace");
    if (model.empty() || (int(!prompt.empty()) + int(!ids.empty()) + int(port != 0) != 1) || slots < 6 || slots > 15360 || count < 1)
        throw std::invalid_argument("ae_ds41 --model DIR [--tables DIR] [--slots N] [--expert-pinned-mib N] [--lookup N] [--readers 1..3] [--gpu ID] [--expert-gpu ID --expert-slots N] "
                                    "(--prompt TEXT [--raw] | --ids 0,123 | --serve PORT) [--max-tokens N] [--trace]");
    auto start = Clock::now();
    ae::cuda::check(cudaSetDevice(gpu));
    Runtime engine(model, tables.empty() ? model : tables, slots, readers, helper);
#ifdef AE_SERVER
    if (port) {
        serve(engine, port, gpu, lookup);
        return 0;
    }
#endif
    if (!prompt.empty()) {
        ids = engine.text().encode(prompt);
        if (!raw) {
            ids.insert(ids.begin(), {0,128803});
            ids.insert(ids.end(), {128804,128822});
        }
    }
    if (ids.empty() || ids.size() + size_t(count) > context) throw std::invalid_argument("prompt + max-tokens must fit 2048");
    std::cerr << "DS41 40 layers, slots=" << slots << " readers=" << readers << " open_s=" << seconds(start) << " prompt=" << ids.size() << "\n";
    if (trace) {
        std::cerr << "ids";
        for (int id : ids) std::cerr << ' ' << id;
        std::cerr << "\n";
    }
    start = Clock::now();
    int id = engine.begin(ids);
    double prefill = seconds(start);
    auto traffic = engine.traffic();
    std::cerr << "first_s=" << prefill << " routed_loads=" << traffic.loaded << " hits=" << traffic.hits
              << " tiles=" << traffic.tiles << " expert_ms=" << traffic.elapsed_ms
              << " exposed_ms=" << traffic.wait_ms << " early=" << traffic.early_loads
              << " weight_mib=" << traffic.upload_bytes / 1048576. << " result_mib=" << traffic.return_bytes / 1048576.
              << " helper_picks=" << traffic.helper_picks << " helper_loads=" << traffic.helper_loads << "\n";
    auto timings = engine.work();
    std::cerr << "attn_ms=" << timings.attention_ms << " mix_route_ms=" << timings.mix_route_ms
              << " shared_ms=" << timings.shared_ms << " head_ms=" << timings.head_ms
              << " file_mib=" << traffic.file_bytes / 1048576. << " ram_hits=" << traffic.ram_hits << "\n";
    Decoder decoder(ids, lookup);
    auto first = Clock::now();
    int n = 0;
    for (;;) {
        ++n;
        if (trace) {
            auto logits = engine.scores();
            std::array<int, 5> best;
            std::vector<int> order(vocabulary);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort_copy(order.begin(), order.end(), best.begin(), best.end(),
                                   [&](int a, int b){ return logits[a] > logits[b]; });
            for (int i : best) std::cerr << i << '=' << logits[i] << ' ';
            std::cerr << "\n";
        }
        if (id == 1) break;
        std::cout << engine.text().decode(id) << std::flush;
        if (n == count) break;
        id = decoder.next(engine, id, count-n);
    }
    const auto duration = seconds(first);
    auto stats = engine.work();
    std::cerr << "verify_batches=" << stats.batches << " proposed=" << stats.proposals
              << " kv_upload_mib=" << stats.kv_upload_bytes / 1048576.
              << " kv_full_mib=" << stats.kv_full_bytes / 1048576.
              << " accepted=" << stats.accepted << " decode_ram_hits=" << engine.traffic().ram_hits - traffic.ram_hits
              << " decode_file_mib=" << (engine.traffic().file_bytes - traffic.file_bytes) / 1048576. << "\n";
    std::cerr << "decode_loads=" << engine.traffic().loaded - traffic.loaded
              << " hits=" << engine.traffic().hits - traffic.hits
              << " exposed_ms=" << engine.traffic().wait_ms - traffic.wait_ms
              << " weight_mib=" << (engine.traffic().upload_bytes - traffic.upload_bytes) / 1048576.
              << " result_mib=" << (engine.traffic().return_bytes - traffic.return_bytes) / 1048576.
              << " helper_picks=" << engine.traffic().helper_picks - traffic.helper_picks
              << " helper_loads=" << engine.traffic().helper_loads - traffic.helper_loads << "\n";
    std::cout << "\n";
    std::cerr << "generated=" << n << " stop=" << (id == 1 ? "eos" : "length")
              << " elapsed_s=" << seconds(start) << " decode_tps=" << (n > 1 ? (n-1)/duration : 0) << "\n";
    return 0;
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
    SetConsoleOutputCP(CP_UTF8);
    std::vector<std::string> args;
    for (int i = 0; i < argc; ++i) {
        const auto s = std::filesystem::path(argv[i]).u8string();
        args.emplace_back(s.begin(), s.end());
    }
    return run(args);
#else
int main(int argc, char** argv) try {
    return run({argv, argv + argc});
#endif
} catch (const std::exception& ex) {
    std::cerr << "ae_ds41: " << ex.what() << "\n";
    return 1;
}
