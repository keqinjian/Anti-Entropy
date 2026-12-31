#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>

namespace ae::cuda::bounded {
// Q8_0 vocabulary head, 2048 columns. The two nibble planes replace
// the original 2176 bytes per row. Only the two norms are additional.
constexpr std::size_t storage(int rows) { return std::size_t(rows)*(2176+2*sizeof(float)); }

// q8 points to count native rows in a separate upload buffer. panel
// always points to the beginning of the whole storage(rows) allocation.
void pack(const void* q8,void* panel,int rows,int first,int count,cudaStream_t stream);

// Full logits, in the original 32-lane FP32 dot order.
void full(const void* panel,const float* input,float* output,int rows,int n,cudaStream_t stream);

// Re-run greedy or draw from the first k scores. Only the top k are
// exact. Never use this guide for unrestricted sampling or a prefix cache.
// 1..3 input rows, vocabulary size divisible by 128. Scratch holds
// 256 floats per row and work is the retired MoE workspace (8 KiB).
constexpr unsigned max_k=20;
void winners(const void* panel,const float* input,int rows,int n,
             int* ids,float* guide,float* scratch,void* work,cudaStream_t stream,int k=1);
}
