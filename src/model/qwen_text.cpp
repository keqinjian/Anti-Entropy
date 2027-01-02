#include "qwen_text.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

#if defined(_WIN32)
#include <icu.h>
#else
#include <unicode/uchar.h>
#include <unicode/utf8.h>
#endif

namespace ae::qwen {
namespace {
constexpr int vision_start = 248053, vision_end = 248054, image_pad = 248056;

template<class T, std::size_t N>
void load(const Container& model, const std::string& key, std::array<T, N>& out) {
    auto values = strings(model, key);
    if (values.size() != N) throw std::runtime_error("unexpected number of entries in " + key);
    for (std::size_t i = 0; i < N; ++i) {
        auto value = std::stoull(values[i]);
        if (value > std::numeric_limits<T>::max()) throw std::runtime_error("invalid " + key);
        out[i] = static_cast<T>(value);
    }
}

// GPT-2 represents non-printable bytes by consecutive codepoints above U+00FF.
void raw_bytes(std::string& token) {
    static constexpr auto inverse = [] {
        std::array<int, 324> map{};
        map.fill(-1);
        int spare = 256;
        for (int b = 0; b < 256; ++b) {
            bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            map[printable ? b : spare++] = b;
        }
        return map;
    }();
    int len = static_cast<int>(token.size());
    // Printable ASCII is already in the byte alphabet and needs no rewrite.
    int pos = 0;
    while (pos < len && static_cast<unsigned>(token[pos] - 33) <= 126 - 33) ++pos;
    if (pos == len) return;
    // Each decoded codepoint emits one byte, so writes never overtake reads.
    std::size_t written = pos;
    while (pos < len) {
        UChar32 c;
        U8_NEXT(token.data(), pos, len, c);
        if (static_cast<unsigned>(c) >= inverse.size() || inverse[c] < 0)
            throw std::runtime_error("invalid byte alphabet in Qwen4 vocabulary");
        token[written++] = static_cast<char>(inverse[c]);
    }
    token.resize(written);
}

std::uint64_t pair_key(int left, int right) {
    return (std::uint64_t(left) << 32) | std::uint32_t(right);
}

enum class Kind { word, number, space, newline, other };

Kind classify(UChar32 c) {
    if (c == '\n' || c == '\r') return Kind::newline;
    if (c < 128) {
        if (('A' <= c && c <= 'Z') || ('a' <= c && c <= 'z')) return Kind::word;
        if ('0' <= c && c <= '9') return Kind::number;
        return c == ' ' || (c >= 9 && c <= 13) ? Kind::space : Kind::other;
    }
    auto category = U_GET_GC_MASK(c);
    if (category & (U_GC_L_MASK | U_GC_M_MASK)) return Kind::word;
    if (category & U_GC_N_MASK) return Kind::number;
    return u_isUWhiteSpace(c) ? Kind::space : Kind::other;
}

// The split is ordered: contractions, words with an optional prefix, one
// number, punctuation with line endings, and whitespace. Offsets are bytes.
template<class Emit>
void split(std::string_view text, Emit emit) {
    struct Rune { int offset; Kind kind; };
    std::vector<Rune> runes;
    int length = static_cast<int>(text.size());
    runes.reserve(text.size() + 1);
    for (int pos = 0; pos < length;) {
        int start = pos;
        UChar32 cp;
        U8_NEXT(text.data(), pos, length, cp);
        if (cp < 0) throw std::invalid_argument("invalid UTF-8 text");
        runes.push_back({start, classify(cp)});
    }
    int n = static_cast<int>(runes.size());
    runes.push_back({length, Kind::newline});
    auto kind = [&](int i) { return runes[i].kind; };
    auto contraction = [&](int i) {
        if (text[i] != '\'' || i + 1 == length) return 0;
        int a = text[i + 1] | 32;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        if (i + 2 >= length) return 0;
        int b = text[i + 2] | 32;
        return ((a == 'r' || a == 'v') && b == 'e') || (a == 'l' && b == 'l') ? 3 : 0;
    };
    for (int i = 0; i < n;) {
        int start = runes[i].offset;
        auto first = kind(i);
        if (int width = contraction(start)) {
            i += width;
        } else if (first == Kind::number) {
            ++i;
        } else if (first == Kind::word || (first != Kind::newline && kind(i + 1) == Kind::word)) {
            ++i;
            while (i < n && kind(i) == Kind::word) ++i;
        } else if (first == Kind::other || (text[start] == ' ' && kind(i + 1) == Kind::other)) {
            ++i;
            while (i < n && kind(i) == Kind::other) ++i;
            while (i < n && kind(i) == Kind::newline) ++i;
        } else {
            int begin = i, line_end = -1;
            while (i < n && (kind(i) == Kind::space || kind(i) == Kind::newline)) {
                if (kind(i) == Kind::newline) line_end = i + 1;
                ++i;
            }
            if (line_end >= 0) i = line_end;
            else if (i < n && i - begin > 1) --i;
        }
        emit(text.substr(start, runes[i].offset - start));
    }
}

} // namespace

PleIndex::PleIndex(const Container& model) {
    const auto prefix = model.meta.at("general.architecture") + ".ple.";
    boundary_ = std::stoi(model.meta.at(prefix + "eos_token_id"));
    load(model, prefix + "layer_multipliers", factors_);
    load(model, prefix + "head_offsets", bases_);
    load(model, prefix + "head_vocab_sizes", sizes_);
    validate(std::numeric_limits<int>::max());
}

PleIndex::PleIndex(int boundary, std::array<std::uint64_t, 3> factors,
                   std::array<int, 16> bases, std::array<int, 16> sizes, int rows)
    : factors_(factors), bases_(bases), sizes_(sizes), boundary_(boundary) {
    validate(rows);
}

void PleIndex::validate(int rows) const {
    for (int i = 0; i < 16; ++i)
        if (sizes_[i] <= 0 || bases_[i] < 0 || bases_[i] > rows - sizes_[i])
            throw std::runtime_error("invalid Qwen4 PLE range");
}

std::array<int, 16> PleIndex::ple_rows(std::span<const int> history) const {
    if (history.empty()) throw std::invalid_argument("PLE requires a current token");
    std::array<int, 16> rows;
    auto key = factors_[0] * history.back();
    auto earlier = history.first(history.size() - 1);
    for (int order = 1; order <= 2; ++order) {
        int token = earlier.empty() ? boundary_ : earlier.back();
        if (token < 0 || token == boundary_) {
            token = boundary_;
            earlier = {};
        } else {
            earlier = earlier.first(earlier.size() - 1);
        }
        key ^= factors_[order] * token;
        for (int h = (order - 1) * 8; h < order * 8; ++h)
            rows[h] = bases_[h] + static_cast<int>(key % sizes_[h]);
    }
    return rows;
}

Tokenizer::Tokenizer(const Container& model)
    : Tokenizer(model.meta.at("tokenizer.ggml.pre"), strings(model, "tokenizer.ggml.tokens"),
                strings(model, "tokenizer.ggml.token_type"), strings(model, "tokenizer.ggml.merges")) {}

Tokenizer::Tokenizer(std::string_view pre, std::vector<std::string> pieces,
                     std::vector<std::string> types, std::vector<std::string> pairs)
    : pieces_(std::move(pieces)) {
    if (pre != "qwen4" && pre != "qwen35")
        throw std::runtime_error("expected Qwen4 or Qwen3.5 byte BPE");
    if (types.size() != pieces_.size()) throw std::runtime_error("invalid Qwen token types");
    words_.reserve(pieces_.size());
    for (int i = 0; i < size(); ++i) words_.emplace(pieces_[i], i);
    end_text_ = words_.at("<|endoftext|>");
    start_ = words_.at("<|im_start|>");
    end_ = words_.at("<|im_end|>");
    think_ = words_.at("<think>");
    end_think_ = words_.at("</think>");
    tool_ = words_.at("<tool_call>");
    end_tool_ = words_.at("</tool_call>");
    if (words_.at("<|vision_start|>") != vision_start || words_.at("<|vision_end|>") != vision_end ||
        words_.at("<|image_pad|>") != image_pad) throw std::runtime_error("unexpected Qwen image vocabulary");

    // At most half full. A vacant slot also ends an unsuccessful lookup.
    merges_.resize(std::bit_ceil(std::max<std::size_t>(2, 2 * pairs.size())));
    int rank = 0;
    for (auto& pair : pairs) {
        auto sep = pair.find(' ');
        if (sep == std::string::npos) throw std::runtime_error("invalid BPE pair");
        std::string_view text(pair);
        auto key = pair_key(words_.at(text.substr(0, sep)), words_.at(text.substr(sep + 1)));
        pair.erase(sep, 1);
        auto& cell = merges_[merge_slot(key)];
        if (cell.rank < 0) cell = {key, rank, words_.at(pair)};
        ++rank;
    }
    words_.clear();
    bytes_.fill(-1);
    text_.resize(pieces_.size());
    for (int i = 0; i < size(); ++i) {
        if (types[i] != "1") continue;
        text_[i] = true;
        auto& piece = pieces_[i];
        raw_bytes(piece);
        words_.emplace(piece, i);
        if (piece.size() == 1) bytes_[static_cast<unsigned char>(piece[0])] = i;
    }
    if (std::find(bytes_.begin(), bytes_.end(), -1) != bytes_.end())
        throw std::runtime_error("incomplete Qwen byte vocabulary");
}

// Use the high product bits so both token IDs affect the initial slot.
std::size_t Tokenizer::merge_slot(std::uint64_t key) const {
    const auto mask = merges_.size() - 1;
    auto shift = 64 - std::countr_zero(merges_.size());
    std::size_t i = (key * 0x9E3779B97F4A7C15ull) >> shift;
    while (merges_[i].rank >= 0 && merges_[i].key != key) i = (i + 1) & mask;
    return i;
}

std::vector<int> Tokenizer::encode(std::string_view text) const {
    struct Node { int token, prev, next; };
    struct Edge {
        int rank, left, end, token;
        bool operator<(const Edge& rhs) const {
            return std::tie(rank, left) > std::tie(rhs.rank, rhs.left);
        }
    };
    std::vector<Node> nodes;
    std::vector<Edge> heap;
    std::vector<int> result;
    result.reserve(text.size() / 3);
    split(text, [&](std::string_view piece) {
        // Qwen4 uses a direct whole-piece match even for unmergeable entries.
        if (auto it = words_.find(piece); it != words_.end()) {
            result.push_back(it->second);
            return;
        }
        int n = static_cast<int>(piece.size());
        nodes.resize(n + 1);
        for (int i = 0; i < n; ++i)
            nodes[i] = {bytes_[static_cast<unsigned char>(piece[i])], i - 1, i + 1};
        auto queue = [&](int i) {
            if (i < 0 || nodes[i].next == n) return;
            auto right = nodes[i].next;
            const auto& merge = merges_[merge_slot(pair_key(nodes[i].token, nodes[right].token))];
            if (merge.rank < 0) return;
            heap.push_back({merge.rank, i, nodes[right].next, merge.token});
            std::push_heap(heap.begin(), heap.end());
        };
        for (int i = 0; i + 1 < n; ++i) queue(i);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end());
            auto [rank, i, end, token] = heap.back();
            heap.pop_back();
            int right = nodes[i].next;
            // A neighbour that merged first changed the covered byte interval.
            if (right < 0 || right == n || nodes[right].next != end) continue;
            nodes[i].token = token;
            nodes[i].next = end;
            nodes[right].next = -1;
            nodes[end].prev = i;
            queue(nodes[i].prev);
            queue(i);
        }
        for (int i = 0; i < n; i = nodes[i].next) result.push_back(nodes[i].token);
    });
    return result;
}

Effort parse_effort(std::string_view name) {
    for (size_t i=0;i<effort_names.size();++i)
        if (name==effort_names[i]) return static_cast<Effort>(i);
    throw std::invalid_argument("expected off, low, high or xhigh");
}

std::vector<int> Tokenizer::chat(std::string_view prompt, Effort effort) const {
    const Message user{"user", std::string(prompt), {}};
    return chat({&user, 1}, effort);
}

std::vector<const Message*> ordered_history(std::span<const Message> messages) {
    std::vector<const Message*> ordered;
    ordered.reserve(messages.size());
    std::unordered_set<std::string_view> issued;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m.role == "tool" || !m.tool_call_id.empty())
            throw std::invalid_argument("unexpected tool result");
        ordered.push_back(&m);
        if (m.tool_calls.empty()) continue;
        if (m.role != "assistant") throw std::invalid_argument("tool_calls requires assistant role");
        std::unordered_map<std::string_view, const Message*> results;
        while (i + 1 < messages.size() && messages[i + 1].role == "tool") {
            const auto& next = messages[++i];
            if (next.tool_call_id.empty() || !results.emplace(next.tool_call_id, &next).second)
                throw std::invalid_argument("missing or duplicate tool result id");
        }
        for (auto& call : m.tool_calls) {
            if (call.id.empty() || !issued.emplace(call.id).second)
                throw std::invalid_argument("missing or duplicate tool call id");
            auto found = results.find(call.id);
            if (found == results.end()) throw std::invalid_argument("missing tool result");
            ordered.push_back(found->second);
        }
        if (results.size() != m.tool_calls.size()) throw std::invalid_argument("unknown tool result id");
    }
    return ordered;
}

std::vector<ImageView> find_images(std::span<const Message> messages, std::span<const int> ids) {
    std::vector<ImageView> views;
    auto next = ids.begin();
    for (const auto& m : messages) for (const auto& picture : m.images) {
        const auto& image = *picture.image;
        const auto pad = std::find(next, ids.end(), image_pad);
        if (pad == ids.end()) throw std::invalid_argument("missing image placeholders");
        const auto start = static_cast<std::size_t>(pad - ids.begin());
        const auto count = image.rows.size() / 2048;
        if (!start || start + count >= ids.size() || ids[start - 1] != vision_start ||
            ids[start + count] != vision_end)
            throw std::invalid_argument("image placeholder mismatch");
        views.push_back({static_cast<int>(start), image.nx, image.ny, image.rows});
        next = pad + count + 1;
    }
    return views;
}

static std::string_view trim(std::string_view text) {
    const int n = static_cast<int>(text.size());
    int i = 0, j = n;
    while (i < j) {
        int next = i;
        UChar32 c;
        U8_NEXT(text.data(), next, n, c);
        if (!u_isUWhiteSpace(c)) break;
        i = next;
    }
    while (i < j) {
        int prev = j;
        UChar32 c;
        U8_PREV(text.data(), i, prev, c);
        if (!u_isUWhiteSpace(c)) break;
        j = prev;
    }
    return text.substr(i, j - i);
}

std::vector<int> Tokenizer::assistant_text(std::span<const int> generated) const {
    std::string text;
    for (auto id : generated) {
        auto piece = text_bytes(id);
        if (piece.empty()) return {};
        text.append(piece);
    }
    try {
        return encode(trim(text));
    } catch (const std::invalid_argument&) {
        // A clipped UTF-8 code point cannot seed the next text turn.
        return {};
    }
}

std::vector<int> Tokenizer::chat(std::span<const Message> messages, Effort effort,
                                 std::span<const std::string> tools, bool preserve_thinking) const {
    if (messages.empty()) throw std::invalid_argument("empty chat history");
    std::vector<int> result;
    auto append = [&](std::string_view text) {
        auto ids = encode(text);
        result.insert(result.end(), ids.begin(), ids.end());
    };
    auto finish = [&] {
        result.push_back(end_);
        append("\n");
    };
    auto tool_call = [&](std::string_view body) {
        result.push_back(tool_);
        append(body);
        result.push_back(end_tool_);
    };
    result.push_back(start_);
    std::string system = std::string("system\nReasoning effort is set to ") + effort_name(effort) + ".";
    if (tools.empty()) append(system);
    else {
        system += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                  "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (auto& definition : tools) system += definition + "\n";
        system += "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
        append(system);
        tool_call("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
                  "</parameter>\n</function>\n");
    }
    finish();
    // By default, reasoning from completed turns does not occupy context.
    // Only this formatter can emit control IDs.
    auto ordered = ordered_history(messages);
    int pictures = 0, remaining = 4096;
    std::size_t last_user = 0;
    for (std::size_t i = 0; i < ordered.size(); ++i)
        if (ordered[i]->role == "user") last_user = i;
    for (std::size_t i = 0; i < ordered.size(); ++i) {
        const auto& m = *ordered[i];
        result.push_back(start_);
        if (!m.images.empty()) {
            std::size_t from = 0;
            for (std::size_t p = 0; p < m.images.size(); ++p) {
                const auto& [offset, image] = m.images[p];
                if (!image || m.role != "user" || offset < from || offset > m.content.size() ||
                    ++pictures > max_images) throw std::invalid_argument("invalid Qwen4 image placement");
                const auto n = std::int64_t(image->nx) * image->ny;
                if (image->nx <= 0 || image->ny <= 0 || n > remaining ||
                    image->rows.size() != std::size_t(n) * 2048)
                    throw std::invalid_argument("invalid Qwen4 image features or token budget");
                remaining -= int(n);
                auto text = std::string_view(m.content).substr(from, offset - from);
                if (!p) append("user\n" + std::string(text));
                else append(text);
                result.push_back(vision_start);
                result.insert(result.end(), static_cast<std::size_t>(n), image_pad);
                result.push_back(vision_end);
                from = offset;
            }
            append(std::string_view(m.content).substr(from));
        } else if (m.role == "assistant") {
            append("assistant\n");
            result.push_back(think_);
            if (preserve_thinking || i >= last_user) append(trim(m.reasoning));
            result.push_back(end_think_);
            append(trim(m.content));
            for (auto& call : m.tool_calls) {
                std::string body = "\n<function=" + call.name + ">\n";
                for (auto& [name, value] : call.arguments)
                    body += "<parameter=" + name + ">\n" + value + "\n</parameter>\n";
                tool_call(body + "</function>\n");
            }
        } else if (m.role == "tool") {
            append("tool\n" + m.content + "\n");
        } else if (m.role == "user" || m.role == "system" || m.role == "developer") {
            append((m.role == "developer" ? "system" : m.role) + "\n" + m.content);
        } else {
            throw std::invalid_argument("unsupported message role");
        }
        finish();
    }
    result.push_back(start_);
    append("assistant\n");
    result.push_back(think_);
    if (effort == Effort::off) result.push_back(end_think_);
    return result;
}

std::string Tokenizer::decode(int token) const {
    return pieces_.at(token);
}

bool Tokenizer::is_stop(int token) const {
    return token == end_ || token == end_text_;
}

} // namespace ae::qwen
