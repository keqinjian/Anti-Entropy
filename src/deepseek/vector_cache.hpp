#pragma once
#include "model/container.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace ae::ds {

// Publish the decoded vector only after an exact read. A failed request must
// leave the cache empty so a later request can retry with the same model.
inline std::span<const float> cached_values(std::vector<float>& values, const Tensor& t,
                                           size_t count, auto read) {
    if (values.empty()) {
        std::vector<float> loaded;
        if (t.type == "F32" && t.bytes % sizeof(float) == 0 && t.bytes / sizeof(float) == count) {
            loaded.resize(count);
            read(loaded.data(), t.bytes);
        } else if (t.type == "BF16" && t.bytes % 2 == 0 && t.bytes / 2 == count) {
            std::vector<std::uint16_t> bits(count);
            read(bits.data(), t.bytes);
            loaded.resize(bits.size());
            std::ranges::transform(bits, loaded.begin(), [](auto b) { return std::bit_cast<float>(std::uint32_t(b) << 16); });
        } else throw std::runtime_error("invalid vector " + t.name);
        values.swap(loaded);
    }
    if (values.size() != count) throw std::invalid_argument(t.name);
    return values;
}
}
