#include "model.hpp"
#include "text.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(_WIN32)
#include <icu.h>
#else
#include <unicode/uchar.h>
#include <unicode/unorm2.h>
#include <unicode/ustring.h>
#endif

namespace ae::ds {
namespace {

constexpr int heads = 8, width = 256, columns = heads * 3, dim = 5120;
using Byte = std::uint8_t;
using Embedding = std::array<float, columns * width>;

// The 1214 model fixes these odd factors by PCG64(10007 * layer), with a
// draw range of [0, INT64_MAX / 99092 / 2). Order is newest token first.
constexpr std::uint64_t factors[2][4] = {
    {76632096046245, 4839876093313, 35959672319349, 73987337458391},
    {67716810739261, 51510806800915, 30921347202721, 82619226485591}
};

std::u16string token_key(std::string_view piece, const UNormalizer2* nfkd) {
    const auto text = decode_bytes(piece);
    // The longest 1214 token contains 128 decoded characters. Byte fragments
    // keep their original tokenizer spelling, including a literal U+FFFD.
    UChar src[256], dst[256];
    int32_t n, substitutions;
    UErrorCode status = U_ZERO_ERROR;
    u_strFromUTF8WithSub(src, 256, &n, text.data(), int32_t(text.size()), 0xfffd, &substitutions, &status);
    if (substitutions || text.find("\xef\xbf\xbd") != std::string::npos) {
        u_strFromUTF8(src, 256, &n, piece.data(), int32_t(piece.size()), &status);
        if (U_FAILURE(status)) throw std::runtime_error("invalid Engram byte token");
        return {src, size_t(n)};
    }

    // NFD(NFKC(x)) = NFKD(x). Strip all mark categories, then lower-case
    // and fold ASCII whitespace. A pure whitespace token keeps one space.
    const int end = unorm2_normalize(nfkd, src, n, dst, 256, &status);
    if (U_FAILURE(status)) throw std::runtime_error("cannot normalize Engram token");
    int used = 0;
    for (int i = 0; i < end;) {
        UChar32 c;
        U16_NEXT(dst, i, end, c);
        if (U_GET_GC_MASK(c) & U_GC_M_MASK) continue;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            if (used && dst[used - 1] == ' ') continue;
            c = ' ';
        }
        U16_APPEND_UNSAFE(dst, used, u_tolower(c));
    }
    if (used == 1 && dst[0] == ' ') return u" ";
    int start = 0;
    while (start < used && u_isUWhiteSpace(dst[start])) ++start;
    while (used > start && u_isUWhiteSpace(dst[used - 1])) --used;
    if (start == used) return {src, size_t(n)};
    return {dst + start, size_t(used - start)};
}

std::vector<int> compressed_ids(const std::vector<std::string>& vocab) {
    UErrorCode status = U_ZERO_ERROR;
    const auto nfkd = unorm2_getNFKDInstance(&status);
    if (U_FAILURE(status)) throw std::runtime_error("Engram requires ICU normalization");
    std::unordered_map<std::u16string, int> dictionary;
    dictionary.reserve(99092);
    std::vector<int> ids(vocab.size());
    for (size_t i = 0; i < vocab.size(); ++i) {
        if (vocab[i].empty()) continue;
        ids[i] = dictionary.try_emplace(token_key(vocab[i], nfkd), int(dictionary.size())).first->second;
    }
    if (dictionary.size() != 99092) throw std::runtime_error("incompatible 1214 Engram vocabulary");
    return ids;
}

// Each head owns a disjoint range. Prime selection continues across n-gram
// orders and layers, while the row offset starts at zero for each table.
unsigned next_prime(unsigned p) {
    for (;;) {
        p += 2;
        unsigned d = 3;
        while (d * d <= p && p % d != 0) d += 2;
        if (d * d > p) return p;
    }
}

struct Table {
    std::string weights, scales, projection;
    std::array<unsigned, columns> buckets;
    std::array<float, 4 * dim> qk;

    void load(Model& model, int layer, unsigned& prime) {
        const auto prefix = "layers." + std::to_string(layer) + ".engram.";
        weights = prefix + "embed.weight";
        scales = prefix + "embed.scale";
        projection = prefix + "wkv";
        unsigned rows = 0;
        for (auto& size : buckets) {
            prime = next_prime(prime);
            size = prime;
            rows += size;
        }
        const auto& w = model.tensor(weights);
        const auto& s = model.tensor(scales);
        if (w.type != "F8_E4M3" || w.dims != std::vector<std::uint64_t>{width, rows} ||
            s.type != "F8_E8M0" || s.dims != std::vector<std::uint64_t>{width / 32, rows})
            throw std::runtime_error("invalid Engram embedding table " + prefix);
        std::array<float, 4 * dim> k;
        model.read(prefix + "q_weight", qk);
        model.read(prefix + "k_weight", k);
        for (size_t i = 0; i < k.size(); ++i) qk[i] *= k[i];
    }
};

void read_head(Model& model, const Table& table, size_t row, float* out) {
    static const auto e4m3 = [] {
        std::array<float, 256> lut;
        for (int i = 0; i < 128; ++i) {
            const int e = i >> 3;
            float x = e ? std::ldexp(float(8 + (i & 7)), e - 10) : i / 512.f;
            if (i == 127) x = std::numeric_limits<float>::quiet_NaN();
            lut[i] = x;
            lut[128 + i] = -x;
        }
        return lut;
    }();
    Byte codes[width], scales[width / 32];
    model.raw(table.weights, row * sizeof codes, codes, sizeof codes);
    model.raw(table.scales, row * sizeof scales, scales, sizeof scales);
    for (int g = 0; g < width / 32; ++g) {
        const float scale = scales[g] == 255 ? std::numeric_limits<float>::quiet_NaN()
                                            : std::ldexp(1.f, int(scales[g]) - 127);
        for (int j = g * 32; j < g * 32 + 32; ++j) {
            // Round to BF16 before wkv, including underflow at tiny scales.
            auto bits = std::bit_cast<std::uint32_t>(e4m3[codes[j]] * scale);
            out[j] = std::bit_cast<float>((bits + 0x7fffU + ((bits >> 16) & 1)) & 0xffff0000U);
        }
    }
}

} // namespace

struct Engram::Impl {
    std::vector<int> ids;
    Table tables[2];
    Embedding embedding;
    std::array<float, 5 * dim> kv;

    explicit Impl(Model& model) : ids(compressed_ids(model.vocab())) {
        unsigned prime = 15999999;
        tables[0].load(model, 1, prime);
        tables[1].load(model, 14, prime);
    }
};

Engram::Engram(Model& model) : impl(std::make_unique<Impl>(model)) {}
Engram::~Engram() = default;

void Engram::apply(Model& model, int layer, std::span<const int> history, Streams& h) {
    if ((layer != 1 && layer != 14) || history.empty()) throw std::invalid_argument("invalid Engram input");
    const auto index = layer == 1 ? 0 : 1;
    const auto& table = impl->tables[index];
    std::uint64_t hash = 0;
    unsigned base = 0;
    for (size_t back = 0; back < 4; ++back) {
        const int token = back < history.size() ? history[history.size() - 1 - back] : 2;
        hash ^= impl->ids.at(token) * factors[index][back];
        if (!back) continue;
        for (int head = 0; head < heads; ++head) {
            const size_t col = (back - 1) * heads + head;
            const unsigned size = table.buckets[col];
            read_head(model, table, base + hash % size, impl->embedding.data() + col * width);
            base += size;
        }
    }

    // The four streams have distinct keys and gates but share one value.
    auto& kv = impl->kv;
    model.project(table.projection, impl->embedding, kv);
    for (int stream = 0; stream < 4; ++stream) {
        auto& x = h[stream];
        const float* key = kv.data() + stream * dim;
        const float* qk = table.qk.data() + stream * dim;
        float xx = 0, kk = 0, dot = 0;
        for (int i = 0; i < dim; ++i) {
            xx += x[i] * x[i];
            kk += key[i] * key[i];
            dot += x[i] * qk[i] * key[i];
        }
        const float inv = (1.f / std::sqrt(xx / dim + 1e-20f)) * (1.f / std::sqrt(kk / dim + 1e-20f));
        dot *= inv * (1.f / std::sqrt(float(dim)));
        const float score = std::copysign(std::sqrt(std::max(std::abs(dot), 1e-6f)), dot);
        const float gate = 1.f / (1.f + std::exp(-score));
        for (int i = 0; i < dim; ++i) x[i] += gate * kv[4 * dim + i];
    }
}

} // namespace ae::ds
