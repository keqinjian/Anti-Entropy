#include "cpu_qsa_index.hpp"
#include "backends/cpu_features.hpp"

namespace ae::cpu {

QsaIndexBlockDot qsa_index_block_dot(bool allow_simd) {
    return allow_simd && supports_avx2() ? detail::qsa_index_block_avx2 : nullptr;
}

} // namespace ae::cpu
