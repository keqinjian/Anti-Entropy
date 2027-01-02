#pragma once
#include "backends/memory.hpp"
#include "backends/qwen_ops.cuh"

namespace ae::stq {
class Container;

class Experts {
    int chunk_;
    cuda::Buffer weights_, scratch_;
public:
    Experts(const Container& file,int max_rows);
    // Unweighted [rows,8,2048] in router order, ready for cuda::merge.
    void forward(int layer,const float* x,const cuda::Routes* top,float* routed,
                 int rows,cudaStream_t stream) const;
};
}
