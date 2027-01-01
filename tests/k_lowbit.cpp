// Check low-bit K-quant decoding without model files or accelerator hardware.
// Fixtures are packed from logical values, and expected outputs are calculated
// before packing. A wrong bit plane, group mapping, or scale interpretation
// cannot pass by agreeing with another decoder using the same indexing code.
#include "codec/k_lowbit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ae::kquant;
using enum LowBit;
using Bytes = std::vector<std::uint8_t>;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

// Independent FP16 conversion for finite fixtures (including subnormals).
float half(std::uint16_t bits) {
    const int e = (bits >> 10) & 31;
    const int m = bits & 1023;
    const auto x = std::ldexp(float(m + (e ? 1024 : 0)), (e ? e : 1) - 25);
    return bits & 0x8000 ? -x : x;
}

void put_half(Bytes& b, std::size_t i, std::uint16_t bits) {
    b[i] = std::uint8_t(bits & 255);
    b[i + 1] = std::uint8_t(bits >> 8);
}

struct Fixture {
    Bytes data;
    std::vector<float> expected;
};

Fixture q2(std::uint16_t scale_bits, std::uint16_t min_bits, unsigned phase) {
    Fixture f{Bytes(84), std::vector<float>(256)};
    put_half(f.data, 80, scale_bits);
    put_half(f.data, 82, min_bits);
    const float scale = half(scale_bits), min = half(min_bits);
    for (unsigned group = 0; group != 16; ++group) {
        // Sweep every possible scale and minimum, with unrelated patterns.
        const unsigned s = (group + phase) % 16;
        const unsigned m = (13 * group + 4 * phase) % 16;
        f.data[group] = std::uint8_t(s | (m << 4));
        for (unsigned lane = 0; lane != 16; ++lane) {
            const unsigned i = 16 * group + lane;
            // Exercises every 2-bit symbol in every 16-element subgroup.
            const unsigned symbol = (lane + 3 * group + phase + lane / 4) % 4;
            f.expected[i] = (scale * float(s)) * float(symbol) - min * float(m);
            // Pack four successive 32-value planes into the two 128-value
            // halves. Bitplanes are not adjacent low-bit logical elements.
            const unsigned at = 16 + 32 * (group / 8) + 16 * (group % 2) + lane;
            f.data[at] |= std::uint8_t(symbol << (2 * (group / 2 % 4)));
        }
    }
    return f;
}

Fixture q3(std::uint16_t scale_bits, unsigned phase) {
    Fixture f{Bytes(110), std::vector<float>(256)};
    put_half(f.data, 108, scale_bits);
    const float scale = half(scale_bits);
    for (unsigned group = 0; group != 16; ++group) {
        // Across four phases, visit all 64 biased six-bit scale values,
        // including the most negative and most positive signed scales.
        const unsigned s = (7 * group + 16 * phase) % 64;
        f.data[96 + group % 8] |= std::uint8_t((s & 15) << (group / 8 * 4));
        f.data[104 + group % 4] |= std::uint8_t((s >> 4) << (group / 4 * 2));
        for (unsigned lane = 0; lane != 16; ++lane) {
            const unsigned i = 16 * group + lane;
            const int symbol = int((lane + 3 * group + phase + lane / 8) % 8) - 4;
            f.expected[i] = (scale * float(int(s) - 32)) * float(symbol);
            const unsigned column = 16 * (group % 2) + lane;
            const unsigned at = 32 + 32 * (group / 8) + column;
            f.data[at] |= std::uint8_t((symbol < 0 ? symbol + 4 : symbol) << (2 * (group / 2 % 4)));
            // Set mask bit for nonnegative codes, across all eight planes.
            if (symbol >= 0) f.data[column] |= std::uint8_t(1 << (group / 2));
        }
    }
    return f;
}

void append(Fixture& dst, const Fixture& src) {
    dst.data.insert(dst.data.end(), src.data.begin(), src.data.end());
    dst.expected.insert(dst.expected.end(), src.expected.begin(), src.expected.end());
}

void check_fixture(LowBit format, const Fixture& f) {
    // Unaligned packed input is valid for bytes read from storage.
    Bytes payload{0x91};
    payload.insert(payload.end(), f.data.begin(), f.data.end());
    payload.push_back(0x72);
    const auto encoded = std::span<const std::uint8_t>(payload).subspan(1, f.data.size());
    std::vector<float> decoded(f.expected.size() + 2, -9876.0f);
    decode(format, encoded, std::span<float>(decoded).subspan(1, f.expected.size()));
    require(decoded.front() == -9876.0f && decoded.back() == -9876.0f,
            "decoder wrote outside output");
    for (std::size_t i = 0; i != f.expected.size(); ++i)
        require(decoded[i + 1] == f.expected[i] &&
                std::signbit(decoded[i + 1]) == std::signbit(f.expected[i]),
                "decoded value mismatch at " + std::to_string(i));

    // Nontrivial signed activation pattern. The reference is a logical-order
    // FP32 fused multiply-add over the pre-packing values, independent of decode.
    std::vector<float> x(f.expected.size());
    float sum = 0;
    for (std::size_t i = 0; i != x.size(); ++i) {
        x[i] = float(int((19 * i + i / 16) % 53) - 26) / 17.0f;
        sum = std::fma(f.expected[i], x[i], sum);
    }
    require(dot(format, encoded, x) == sum, "ordered dot mismatch");
}

template<class F>
void invalid(F&& f, const char* message) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

void check_sizes(LowBit format) {
    const Bytes block(block_bytes(format));
    std::array<float, 512> values{};
    std::array<float, 256> sentinels{};
    sentinels.fill(123.0f);
    decode(format, {}, {});
    require(dot(format, {}, {}) == 0.0f, "empty dot must be zero");
    invalid([&] { decode(format, block, {}); }, "accepted missing output");
    invalid([&] { decode(format, {}, sentinels); }, "accepted missing block");
    invalid([&] { decode(format, std::span(block).first(block.size()-1), sentinels); },
            "accepted truncated packed block");
    for (float s : sentinels) require(s == 123.0f, "invalid decode populated output");
    invalid([&] { decode(format, block, std::span(values).first(255)); }, "accepted partial output");
    invalid([&] { decode(format, block, std::span(values).first(257)); }, "accepted partial output");
    invalid([&] { decode(format, block, values); }, "accepted mismatched block count");
    invalid([&] { dot(format, {}, sentinels); }, "dot accepted missing block");
    invalid([&] { dot(format, block, {}); }, "dot accepted missing activations");
    invalid([&] { dot(format, std::span(block).first(block.size()-1), sentinels); },
            "dot accepted truncated packed block");
    invalid([&] { dot(format, block, std::span(values).first(255)); }, "dot accepted partial activation");
    invalid([&] { dot(format, block, values); }, "dot accepted mismatched block count");
    Bytes trailing(block.size()+1);
    invalid([&] { decode(format, trailing, sentinels); }, "accepted trailing byte");
    invalid([&] { dot(format, trailing, sentinels); }, "dot accepted trailing byte");
}
void check_nonfinite() {
    // These blocks have effective gain +1, offset +1 in Q2_K, and all
    // symbols +1; make only a stored half nonfinite. IEEE classification,
    // not NaN payload propagation, is the portable reference contract.
    Bytes q2_data(84,0x55), q3_data(110,0x55);
    std::fill_n(q2_data.begin(),16,0x11);
    std::fill_n(q3_data.begin(),32,0xff);
    std::fill_n(q3_data.begin()+96,8,0x11);
    std::fill_n(q3_data.begin()+104,4,0xaa);
    std::array<float,256> output{}, x{};
    x.fill(1.0f);
    auto classify = [&](LowBit format, const Bytes& data, float want) {
        auto matches = [want](float got) {
            return std::isnan(want) ? std::isnan(got) :
                   std::isinf(got) && std::signbit(got)==std::signbit(want);
        };
        decode(format,data,output);
        for (float got : output) require(matches(got),"nonfinite decode classification");
        require(matches(dot(format,data,x)),"nonfinite dot classification");
    };
    constexpr float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (std::uint16_t bits : {std::uint16_t(0x7c00),std::uint16_t(0xfc00),std::uint16_t(0x7e01)}) {
        const float want=bits==0x7c00 ? inf : bits==0xfc00 ? -inf : nan;
        put_half(q2_data,80,bits);
        put_half(q2_data,82,0x3c00);
        classify(Q2_K,q2_data,want);
        put_half(q2_data,80,0x3c00);
        put_half(q2_data,82,bits);
        classify(Q2_K,q2_data,-want);
        put_half(q3_data,108,bits);
        classify(Q3_K,q3_data,want);
    }
    put_half(q2_data,80,0x7c00);
    put_half(q2_data,82,0x7c00);
    classify(Q2_K,q2_data,nan);
}

} // namespace

int main() {
    try {
        require(block_width == 256 && block_bytes(Q2_K) == 84 && block_bytes(Q3_K) == 110,
                "invalid GGUF block geometry");
        require(lowbit_format("Q2_K") == Q2_K && lowbit_format("Q3_K") == Q3_K &&
                !lowbit_format("IQ2_S") && !lowbit_format("Q4_K") && !lowbit_format("q2_k") &&
                !lowbit_format(""), "low-bit format lookup mismatch");

        // Mixed-sign finite scales, exact fractions, subnormal, signed zero,
        // smallest normal and largest finite half. Separate block gains and
        // offsets also catch confusing Q2_K's d/dmin or treating min as signed.
        constexpr std::uint16_t gains[]{0x3c00, 0xb800, 0x0001, 0x03ff, 0x0400,
                                       0x7bff, 0xfbff, 0x0000, 0x8000, 0x3555};
        for (unsigned k = 0; k != std::size(gains); ++k) {
            Fixture a, b;
            // Sixteen Q2 phases cover all 16*16 affine subscale pairs;
            // four Q3 phases cover all 64 signed subscales.
            for (unsigned phase = 0; phase != 16; ++phase) {
                auto l = q2(gains[k], gains[(7*k + phase + 2) % std::size(gains)], phase);
                check_fixture(Q2_K, l);
                append(a,l);
                if (phase < 4) {
                    auto r = q3(gains[k], phase);
                    check_fixture(Q3_K, r);
                    append(b,r);
                }
            }
            check_fixture(Q2_K,a);
            check_fixture(Q3_K,b);
        }
        check_sizes(Q2_K);
        check_sizes(Q3_K);
        check_nonfinite();
        const auto unknown = static_cast<LowBit>(-1);
        invalid([&] { block_bytes(unknown); }, "unsupported enum accepted");
        invalid([&] { decode(unknown, {}, {}); }, "decode accepted an unsupported enum");
        invalid([&] { dot(unknown, {}, {}); }, "dot accepted an unsupported enum");
        std::cout << "Q2_K and Q3_K reference decoding and dot checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
