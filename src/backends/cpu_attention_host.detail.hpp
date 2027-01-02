#pragma once
#include "backends/cpu_attention_host.hpp"

namespace ae::cpu::detail {
inline void gqa_cancel(const std::stop_token& stop,std::size_t token=0) {
    if (!(token%64) && stop.stop_requested()) throw GqaHostCancelled();
}
// One tile of adjacent query heads sharing one KV head, 4/8/12 heads,
// validated by the portable dispatcher. Uses caller-owned score/query pack.
void gqa_shared_avx2(GqaShape shape,GqaKv kv,std::span<const std::size_t> slots,
                     std::size_t first,std::size_t heads,const float* q,float* dst,
                     std::span<float> scratch,float scale,const std::stop_token& stop);
}
