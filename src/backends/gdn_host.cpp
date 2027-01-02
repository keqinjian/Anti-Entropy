#include "gdn_host.hpp"
#include "cpu_features.hpp"

namespace ae::cpu {
namespace detail {

void gdn_step_reference(float* matrix, const float* q, const float* k, const float* v,
                        float decay, float beta, float* y) {
    constexpr unsigned width=GdnShape<32>::width;
    for (unsigned j=0; j<width; ++j) {
        auto* m = matrix+j*width;
        const float delta = (v[j] - decay*gdn_dot(k,m,width))*beta;
        for (unsigned t=0; t<width; ++t) m[t] = std::fma(k[t],delta,decay*m[t]);
        y[j] = gdn_dot(m,q,width);
    }
}
} // namespace detail

GdnStep gdn_host_step(bool allow_simd) {
    return allow_simd && supports_avx2() ? detail::gdn_step_avx2 : detail::gdn_step_reference;
}

} // namespace ae::cpu
