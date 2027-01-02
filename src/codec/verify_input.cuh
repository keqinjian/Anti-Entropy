#pragma once
#include <cuda_runtime_api.h>

namespace ae::cuda::verify_input {
// Qwen4 FP32 verification. For GDN only q and k are set.
// q is Q8x4 Q or QKVZ. k is raw Q8 K or beta/alpha. QSA also needs
// raw Q8 V and the two BF16 index matrices. Outputs keep native strides.
struct Weights { const void *q, *k, *v = nullptr, *iq = nullptr, *ik = nullptr; };
struct Outputs { float *q, *k, *v = nullptr, *iq = nullptr, *ik = nullptr; };
// Resolve once per stage before graph capture. Each bit denotes a row count.
struct Plan {
    unsigned qsa{}, gdn{}, wide_qsa{}, wide_gdn{};
    bool batch{};
    constexpr bool allows(bool attention, int n, bool grouped = false) const {
        return (!grouped || batch) && n >= 2 && n <= 12 &&
               ((attention ? qsa : gdn) & (1u << n));
    }
};
Plan plan(int sm);
// Also qualify experimental tiles for an isolated operator comparison.
Plan trial_plan(int sm);
// The original 2048-column Q8x4 bank and all FP32
// input rows must be 16-byte aligned. False leaves every output untouched.
bool project(Weights, const float* x, Outputs, int n, cudaStream_t, Plan);
// Same QSA outputs with native Q6_K Q instead of tiled Q8x4.
bool project_q6(Weights, const float* x, Outputs, int n, cudaStream_t);
}
