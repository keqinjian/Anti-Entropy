// CPU replay: kv_residual dump.f32 layers
// Input is little-endian FP32 [layers, K/V, tokens, 512]. No floating point
// arithmetic is used in the codec, including for zeros, NaNs and subnormals.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace std;
using Clock = chrono::steady_clock;
constexpr size_t width = 512, page_tokens = 64, capacity = width * page_tokens;
static_assert(endian::native == endian::little);

struct Page {
    size_t head, tail; // offsets in 16-bit words
    uint16_t escapes;
    uint8_t exponent_bits, first;
};

// Keep the densest contiguous exponent range, reserving code 0 for an
// exception. Each extra exponent bit costs one more bit in the tail.
Page choose(span<const uint32_t> x, size_t head, size_t tail) {
    array<int,256> freq{};
    for (auto v : x) ++freq[(v >> 23) & 255];
    Page best{head, tail, 0, 8, 0}; // ordinary BF16 split
    size_t cost = x.size() * 2;
    for (int bits : {3, 4, 5}) {
        int range = (1 << bits) - 1, hits = 0;
        for (int e = 0; e < 256; ++e) {
            hits += freq[e];
            if (e >= range) hits -= freq[e - range];
            if (e + 1 < range) continue;
            size_t misses = x.size() - hits;
            size_t bytes = x.size() * (bits + 8) / 8 + (misses + 1) / 2 * 2;
            if (bytes < cost || (bytes == cost && misses < best.escapes)) {
                cost = bytes;
                best = {head, tail, uint16_t(misses), uint8_t(bits), uint8_t(e + 1 - range)};
            }
        }
    }
    return best;
}

struct Split {
    vector<Page> pages;
    vector<uint16_t> head, tail;

    void append(span<const uint32_t> x) {
        const Page p = choose(x, head.size(), tail.size());
        pages.push_back(p);
        const int bits = 8 + p.exponent_bits;
        head.resize(p.head + x.size() + (p.escapes + 1) / 2);
        tail.resize(p.tail + x.size() * bits / 16);
        auto* high = head.data() + p.head;
        auto* low = tail.data() + p.tail;
        auto* escape = reinterpret_cast<uint8_t*>(high + x.size());
        // Pack 16 rows down columns so adjacent values always share a shift.
        const size_t stride = x.size() / 16;
        const unsigned mask = (1u << bits) - 1;
        for (int row = 0; row < 16; ++row) {
            const int shift = row * bits % 16;
            auto* dst = low + row * bits / 16 * stride;
            for (size_t j = 0; j < stride; ++j) {
                size_t i = row * stride + j;
                const unsigned v = x[i], e = (v >> 23) & 255;
                unsigned code = e;
                if (bits != 16) {
                    code = e - p.first + 1;
                    if (code == 0 || code >= (1u << p.exponent_bits)) {
                        *escape++ = uint8_t(e);
                        code = 0;
                    }
                }
                high[i] = uint16_t(((v >> 16) & 0x8000) | (code << (23 - bits)) |
                                   ((v & 0x7fffff) >> bits));
                unsigned fragment = (v & mask) << shift;
                dst[j] |= uint16_t(fragment);
                if (shift + bits > 16) dst[stride + j] = uint16_t(fragment >> 16);
            }
        }
    }

    template<bool exact>
    void restore(span<uint32_t> out) const {
        for (const auto& p : pages) {
            const size_t n = min(capacity, out.size()), stride = n / 16;
            const int bits = 8 + p.exponent_bits;
            const auto* high = head.data() + p.head;
            const auto* low = tail.data() + p.tail;
            auto* escape = reinterpret_cast<const uint8_t*>(high + n);
            for (int row = 0; row < 16; ++row) {
                const int shift = row * bits % 16;
                const auto* src = low + row * bits / 16 * stride;
                for (size_t j = 0; j < stride; ++j) {
                    const size_t i = row * stride + j;
                    const unsigned h = high[i], code = (h & 0x7fff) >> (23 - bits);
                    unsigned e = code;
                    if (bits != 16) e = code ? code + p.first - 1 : *escape++;
                    unsigned v = ((h & 0x8000) << 16) | (e << 23) | ((h << bits) & 0x7fffff);
                    if constexpr (exact) {
                        unsigned fragment = src[j] >> shift;
                        if (shift + bits > 16) fragment |= unsigned(src[stride + j]) << (16 - shift);
                        v |= fragment & ((1u << bits) - 1);
                    }
                    out[i] = v;
                }
            }
            out = out.subspan(n);
        }
    }
};

struct Stats {
    size_t raw = 0, head = 0, tail = 0, directory = 0, escapes = 0;
    size_t counts[9]{};
    double encode = 0, restore = 0, copy = 0, split = 0;
    double energy = 0, trunc_error = 0, head_error = 0;

    void print() const {
        const auto packed = head + directory + tail;
        cout << "{\"fp32_bytes\":" << raw << ",\"trunc16_head_bytes\":" << raw/2
             << ",\"trunc16_tail_bytes\":" << raw/2 << ",\"head_bytes\":" << head
             << ",\"directory_bytes\":" << directory << ",\"tail_bytes\":" << tail
             << ",\"packed_bytes\":" << packed << ",\"saved_pct\":" << 100.0*(1.0-double(packed)/raw)
             << ",\"tail_saved_pct\":" << 100.0*(1.0-2.0*tail/raw)
             << ",\"trunc16_rel_l2\":" << (energy ? sqrt(trunc_error/energy) : 0)
             << ",\"head_rel_l2\":" << (energy ? sqrt(head_error/energy) : 0)
             << ",\"exceptions\":" << escapes << ",\"pages_e3_e4_e5_e8\":["
             << counts[3] << ',' << counts[4] << ',' << counts[5] << ',' << counts[8]
             << "],\"copy_GBps\":" << raw/copy/1e9 << ",\"trunc16_restore_GBps\":" << raw/split/1e9
             << ",\"encode_GBps\":" << raw/encode/1e9 << ",\"restore_GBps\":" << raw/restore/1e9
             << ",\"restore_ms\":" << restore*1e3 << ",\"bitwise_equal\":true}";
    }
};

void run(span<const uint32_t> raw, Stats& plane, Stats& total) {
    Split packed;
    packed.head.reserve(raw.size()*9/8);
    packed.tail.reserve(raw.size());
    const auto start = Clock::now();
    for (size_t i = 0; i < raw.size(); i += capacity)
        packed.append(raw.subspan(i, min(capacity, raw.size()-i)));
    const double encode = chrono::duration<double>(Clock::now()-start).count();

    vector<uint16_t> high(raw.size()), low(raw.size());
    vector<uint32_t> out(raw.size());
    packed.restore<false>(out);
    double energy = 0, trunc_error = 0, head_error = 0;
    for (size_t i = 0; i < raw.size(); ++i) {
        high[i] = uint16_t(raw[i] >> 16);
        low[i] = uint16_t(raw[i]);
        const double v = bit_cast<float>(raw[i]);
        if (!isfinite(v)) continue;
        const double a = v - bit_cast<float>(raw[i] & 0xffff0000u);
        const double b = v - bit_cast<float>(out[i]);
        energy += v*v;
        trunc_error += a*a;
        head_error += b*b;
    }
    auto measure = [&](auto restore) {
        array<double,3> seconds;
        for (size_t i = 0; i < raw.size(); ++i) out[i] = ~raw[i];
        for (auto& t : seconds) {
            const auto begin = Clock::now();
            restore();
            t = chrono::duration<double>(Clock::now()-begin).count();
            if (memcmp(raw.data(), out.data(), raw.size_bytes()))
                throw runtime_error("restored FP32 bits differ");
        }
        sort(seconds.begin(), seconds.end());
        return seconds[1];
    };
    const double copy = measure([&] { memcpy(out.data(), raw.data(), raw.size_bytes()); });
    const double split = measure([&] {
        for (size_t i = 0; i < raw.size(); ++i) out[i] = (uint32_t(high[i]) << 16) | low[i];
    });
    const double restore = measure([&] { packed.restore<true>(out); });
    for (Stats* s : {&plane, &total}) {
        s->raw += raw.size_bytes();
        s->directory += packed.pages.size() * sizeof(Page);
        s->head += packed.head.size()*2;
        s->tail += packed.tail.size()*2;
        for (const auto& p : packed.pages) {
            ++s->counts[p.exponent_bits];
            s->escapes += p.escapes;
        }
        s->encode += encode;
        s->copy += copy;
        s->split += split;
        s->restore += restore;
        s->energy += energy;
        s->trunc_error += trunc_error;
        s->head_error += head_error;
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3) throw runtime_error("usage: kv_residual dump.f32 layers");
    const int layers = stoi(argv[2]);
    ifstream file(argv[1], ios::binary | ios::ate);
    const streamoff bytes = file.tellg();
    if (layers <= 0 || bytes <= 0 || bytes % (size_t(layers) * 2 * width * sizeof(uint32_t)))
        throw runtime_error("expected nonempty FP32 [layers,2,tokens,512] dump");
    file.seekg(0);
    vector<uint32_t> plane(bytes / sizeof(uint32_t) / layers / 2);
    Stats k, v, all;
    for (int layer = 0; layer < layers; ++layer) {
        for (Stats* s : {&k, &v}) {
            if (!file.read(reinterpret_cast<char*>(plane.data()), plane.size()*sizeof(uint32_t)))
                throw runtime_error("incomplete plane");
            run(plane, *s, all);
        }
    }
    cout << fixed << setprecision(8) << "{\"layers\":" << layers << ",\"tokens\":" << plane.size()/width
         << ",\"page_tokens\":" << page_tokens << ",\"threads\":1,\"K\":";
    k.print();
    cout << ",\"V\":";
    v.print();
    cout << ",\"all\":";
    all.print();
    cout << "}\n";
} catch (const exception& e) {
    cerr << e.what() << '\n';
    return 1;
}
