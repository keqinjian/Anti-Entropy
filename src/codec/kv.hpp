#pragma once
#include <cstddef>

namespace ae {
enum class KvStorage { f32, f16, i8, prefix8, prefix16 };

// Physical stride of one 512-channel K or V row in float-sized arena words.
// INT8 groups keep FP32 scales separate from the vector loads of codes.
constexpr unsigned kv_words(KvStorage format) {
    if (format==KvStorage::f32) return 512;
    return format==KvStorage::f16 || format==KvStorage::prefix16 ? 256u : 128u+16u;
}

// A protected bank starts with the model's dense attention window in FP32.
// No second copy. The suffix has its native FP16 or INT8 pitch.
inline constexpr unsigned kv_prefix=2048;
constexpr std::size_t kv_extent(KvStorage format,std::size_t rows) {
    const auto n=(format==KvStorage::prefix8 || format==KvStorage::prefix16) ? (rows<kv_prefix ? rows : kv_prefix) : 0;
    return n*kv_words(KvStorage::f32)+(rows-n)*kv_words(format);
}
}
