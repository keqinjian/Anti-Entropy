#include "codec/k_lowbit.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>
#include <stdexcept>

extern "C" void reference_q2(const unsigned char*,float*);
extern "C" void reference_q3(const unsigned char*,float*);
extern "C" void quantize_q2(const float*, unsigned char*);
extern "C" void quantize_q3(const float*, unsigned char*);
using namespace ae::kquant;

int main() {
    std::uint32_t state = 0x8bac4123;
    auto random = [&]() { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; };
    for (auto format : {LowBit::Q2_K, LowBit::Q3_K}) {
        std::vector<std::uint8_t> block(block_bytes(format));
        std::array<float, block_width> expected, actual, activation;
        unsigned finite = 0, special = 0, compared = 0, quantized = 0;
        for (unsigned i = 0; i != 9216; ++i) {
            for (auto& b : block) b = std::uint8_t(random());
            // Most random blocks use finite half encodings, with full exponent
            // and sign range. Preserve a subtest with nonfinite half encodings.
            if (i < 7680) {
                block[block.size()-1] &= 0xfb; // Force a finite exponent.
                if (format == LowBit::Q2_K) block[block.size()-3] &= 0xfb;
                ++finite;
            } else if (i < 8192) ++special;
            else {
                std::array<float, block_width> values{};
                for (unsigned j = 0; j != block_width; ++j) {
                    const auto sample = float(int(random()%8191)-4095)/4096.f;
                    const unsigned phase = (i-8192)%8;
                    switch (phase) {
                    case 0: values[j] = 0; break;
                    case 1: values[j] = 0.5f; break;
                    case 2: values[j] = -0.75f; break;
                    case 3: values[j] = sample; break;
                    case 4: values[j] = sample*1e-4f; break;
                    case 5: values[j] = sample*256.f; break;
                    case 6: values[j] = (j%16==0 ? -16.f : sample*0.1f); break;
                    case 7: values[j] = sample*(j<128?0.01f:10.f); break;
                    }
                }
                if (format == LowBit::Q2_K) quantize_q2(values.data(),block.data());
                else quantize_q3(values.data(),block.data());
                ++quantized;
            }
            if (format == LowBit::Q2_K) reference_q2(block.data(),expected.data());
            else reference_q3(block.data(),expected.data());
            decode(format, block, actual);
            for (unsigned j = 0; j != block_width; ++j) {
                if (std::isnan(expected[j])) {
                    if (!std::isnan(actual[j])) throw std::runtime_error("NaN mismatch");
                } else if (std::bit_cast<std::uint32_t>(expected[j]) != std::bit_cast<std::uint32_t>(actual[j])) {
                    std::cerr << "mismatch block " << i << " offset " << j << " expected " << expected[j] << " actual " << actual[j] << '\n';
                    return 1;
                }
                ++compared;
                activation[j]=float(int(random()%887)-443)/257.0f;
            }
            float expected_dot = 0.0f;
            for (unsigned j = 0; j != block_width; ++j)
                expected_dot=std::fma(expected[j],activation[j],expected_dot);
            const float actual_dot=dot(format,block,activation);
            if ((std::isnan(expected_dot) && !std::isnan(actual_dot)) ||
                (!std::isnan(expected_dot) && std::bit_cast<std::uint32_t>(expected_dot) != std::bit_cast<std::uint32_t>(actual_dot)))
                throw std::runtime_error("dot mismatch");
        }
        std::cout << (format == LowBit::Q2_K ? "Q2_K" : "Q3_K") << ' ' << finite << " finite-only + " << special
                  << " unrestricted random blocks + " << quantized << " upstream-quantized blocks; " << compared << " decoded FP32 values; 9216 dot matches\n";
    }
}
