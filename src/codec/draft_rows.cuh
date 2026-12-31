#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>

namespace ae::cuda {

// Proposal only. One warp owns one group of distant vocabulary rows.
// Preserve the first ID on ties, mask the other rows, and project the
// winner directly from its packed weights. Target sampling stays dense.
template<int ways>
__device__ __forceinline__ int draft_row(int row,int stride,const float* prior,float* logits) {
    static_assert(ways>1 && ways<=32);
    int best=row;
    float top=prior[row];
    #pragma unroll
    for (int i=1;i<ways;++i) {
        const int id=row+i*stride;
        const float value=prior[id];
        if (value>top) { best=id; top=value; }
    }
    const int id=row+int(threadIdx.x)*stride;
    if (threadIdx.x<ways && id!=best) logits[id]=-CUDART_INF_F;
    return best;
}
} // namespace ae::cuda
