#include "text.hpp"

#include <nlohmann/json.hpp>
#ifdef _WIN32
#include <icu.h>
#else
#include <unicode/uregex.h>
#include <unicode/ustring.h>
#include <unicode/utf8.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace ae::ds {
namespace {
using Regex = std::unique_ptr<URegularExpression, decltype(&uregex_close)>;

void check(UErrorCode status) {
    if (U_FAILURE(status)) throw std::runtime_error(std::string("DeepSeek tokenizer: ") + u_errorName(status));
}

Regex compile(const std::string& pattern) {
    UErrorCode status = U_ZERO_ERROR;
    std::vector<UChar> text(pattern.size() + 1);
    int32_t length;
    u_strFromUTF8(text.data(), int32_t(text.size()), &length, pattern.data(), int32_t(pattern.size()), &status);
    check(status);
    Regex regex(uregex_open(text.data(), length, 0, nullptr, &status), uregex_close);
    check(status);
    return regex;
}

// Each Isolated pass preserves both matches and gaps. UTF-8 UText makes
// match offsets directly usable as byte offsets into the original input.
void isolate(const Regex& pattern, std::vector<std::string_view>& parts) {
    UErrorCode status = U_ZERO_ERROR;
    Regex regex(uregex_clone(pattern.get(), &status), uregex_close);
    check(status);
    std::vector<std::string_view> out;
    for (auto part : parts) {
        UText text = UTEXT_INITIALIZER;
        utext_openUTF8(&text, part.data(), part.size(), &status);
        uregex_setUText(regex.get(), &text, &status);
        utext_close(&text);
        size_t pos = 0;
        while (uregex_findNext(regex.get(), &status)) {
            const size_t start = uregex_start(regex.get(), 0, &status);
            const size_t end = uregex_end(regex.get(), 0, &status);
            if (pos < start) out.push_back(part.substr(pos, start - pos));
            if (start < end) out.push_back(part.substr(start, end - start));
            pos = end;
        }
        check(status);
        if (pos < part.size()) out.push_back(part.substr(pos));
    }
    parts.swap(out);
}

std::uint64_t pair_key(int a, int b) {
    return (std::uint64_t(a) << 32) | std::uint32_t(b);
}
} // namespace

std::string decode_bytes(std::string_view piece) {
    static constexpr auto inverse = [] {
        std::array<int, 324> map;
        map.fill(-1);
        int spare = 256;
        for (int b = 0; b < 256; ++b) {
            const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            map[printable ? b : spare++] = b;
        }
        return map;
    }();
    std::string bytes;
    bytes.reserve(piece.size());
    for (int pos = 0; pos < int(piece.size());) {
        UChar32 c;
        U8_NEXT(piece.data(), pos, int(piece.size()), c);
        if (unsigned(c) >= inverse.size() || inverse[c] < 0) return std::string(piece);
        bytes.push_back(char(inverse[c]));
    }
    return bytes;
}

struct Text::Impl {
    struct Merge { int rank, id; };
    std::vector<std::string> pieces;
    std::array<int, 256> bytes;
    std::unordered_map<std::uint64_t, Merge> merges;
    std::vector<Regex> splits;

    explicit Impl(const std::filesystem::path& dir) {
        std::ifstream file(dir / "tokenizer.json", std::ios::binary);
        if (!file) throw std::runtime_error("cannot open DeepSeek tokenizer.json");
        const auto json = nlohmann::json::parse(file);
        const auto& steps = json.at("pre_tokenizer").at("pretokenizers");
        for (const auto& step : steps) {
            if (step.at("type") == "Split" && step.at("behavior") == "Isolated" && !step.at("invert").get<bool>())
                splits.push_back(compile(step.at("pattern").at("Regex").get<std::string>()));
            else if (step.at("type") != "ByteLevel" || step.at("add_prefix_space") || step.at("use_regex"))
                throw std::runtime_error("unsupported DeepSeek pre-tokenizer");
        }
        const auto& model = json.at("model");
        const auto& vocab = model.at("vocab");
        pieces.resize(vocab.size());
        bytes.fill(-1);
        for (const auto& [word, index] : vocab.items()) {
            const int id = index.get<int>();
            pieces.at(id) = word;
            if (word.size() <= 2) {
                const auto b = decode_bytes(word);
                if (b.size() == 1) bytes[static_cast<unsigned char>(b[0])] = id;
            }
        }
        if (std::ranges::find(bytes, -1) != bytes.end())
            throw std::runtime_error("incomplete DeepSeek byte alphabet");
        for (const auto& extra : json.at("added_tokens")) {
            const auto id = extra.at("id").get<size_t>();
            if (id >= pieces.size()) pieces.resize(id + 1);
            pieces[id] = extra.at("content").get<std::string>();
        }

        const auto& rules = model.at("merges");
        merges.reserve(rules.size());
        int rank = 0;
        for (const auto& rule : rules) {
            auto pair = rule.get<std::string>();
            const auto sep = pair.find(' ');
            const int left = vocab.at(pair.substr(0, sep)), right = vocab.at(pair.substr(sep + 1));
            pair.erase(sep, 1);
            merges.emplace(pair_key(left, right), Merge{rank++, vocab.at(pair).get<int>()});
        }
    }
};

Text::Text(const std::filesystem::path& dir) : impl(std::make_shared<Impl>(dir)) {}
const std::vector<std::string>& Text::vocab() const { return impl->pieces; }
std::string Text::decode(int token) const { return decode_bytes(impl->pieces.at(token)); }

std::vector<int> Text::encode(std::string_view literal) const {
    struct Node { int id, prev, next; };
    struct Edge {
        int rank, left, end, id;
        bool operator<(const Edge& other) const {
            return std::tie(rank, left) > std::tie(other.rank, other.left);
        }
    };
    std::vector<std::string_view> parts{literal};
    for (const auto& pattern : impl->splits) isolate(pattern, parts);

    std::vector<int> result;
    std::vector<Node> nodes;
    std::vector<Edge> heap;
    for (auto part : parts) {
        const int n = int(part.size());
        nodes.resize(n + 1);
        for (int i = 0; i < n; ++i)
            nodes[i] = {impl->bytes[static_cast<unsigned char>(part[i])], i - 1, i + 1};
        auto enqueue = [&](int i) {
            if (i < 0 || nodes[i].next == n) return;
            const auto& right = nodes[nodes[i].next];
            const auto it = impl->merges.find(pair_key(nodes[i].id, right.id));
            if (it == impl->merges.end()) return;
            heap.push_back({it->second.rank, i, right.next, it->second.id});
            std::push_heap(heap.begin(), heap.end());
        };
        for (int i = 0; i + 1 < n; ++i) enqueue(i);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end());
            const auto [rank, i, end, id] = heap.back();
            heap.pop_back();
            const int right = nodes[i].next;
            // Ignore a stale pair when either neighbor already merged.
            if (right < 0 || right == n || nodes[right].next != end) continue;
            nodes[i].id = id;
            nodes[i].next = end;
            nodes[right].next = -1;
            nodes[end].prev = i;
            enqueue(nodes[i].prev);
            enqueue(i);
        }
        for (int i = 0; i < n; i = nodes[i].next) result.push_back(nodes[i].id);
    }
    return result;
}
} // namespace ae::ds
