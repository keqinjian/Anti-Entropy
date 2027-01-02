#pragma once
#include "matvec.cuh"

namespace ae::cuda {

// Native 12288 x 2048 Q5_K for one to three rows. Borrows n * 2048 floats.
inline constexpr int q5_dot_row=1472;
void cache_q5_dot(const void* w, void* dst, int rows, cudaStream_t);
void volta_q5_qkvz(const void* w, const float* x, float* y, int n, float* scratch, cudaStream_t, bool cached=false);

// Short MTP projections with 2048 inputs. Each warp reuses eight
// precomputed affine coefficients and a lane-major low plane.
inline constexpr int q5_panel_bytes=224;
void cache_q5(const void* w,void* dst,int rows,cudaStream_t);
void verify_q8(const void* w,const float* x,float* y,int cols,int rows,int n,cudaStream_t);
// For 2-4 or 8 rows optional Q8_0 beta/alpha weights share the input, writing [n,64] scales.
void verify_q5(const void* panel,const float* x,float* y,int rows,int n,cudaStream_t,
               const void* ba=nullptr,float* scales=nullptr);
void verify_q6_output(const void* w,const float* x,float* y,int n,cudaStream_t);

// In-place from GGUF Q8_0. Each independent tile holds 2048 weights.
void pack_q8_tiles(void* weights, int count, cudaStream_t stream);

// Transcode complete groups of eight IQ3_S blocks into direct odd nibbles.
void pack_iq3s_tiles(const void* src,void* dst,int blocks,cudaStream_t stream);

// In-place between GGUF Q6_K and Q6x4. One tile holds 32 superblocks across four
// or sixteen channels, depending on the projection width.
void pack_q6_tiles(void* weights, int count, int cols, cudaStream_t stream);
void unpack_q6_tiles(void* weights, int count, int cols, cudaStream_t stream);

// One Q6_K projection per expert. Nonnegative slots index the device bank.
// A negative index packs a prior DMA into dst in place.
struct Q6PanelSlots { int index[256]; };
void gather_q6_tiles(void* dst, const void* bank, Q6PanelSlots slots,
                     int tiles_per_expert, int cols, cudaStream_t stream);

// Move only new members of the hot set out of a retiring Q6x4 panel.
struct Q6Promotions {
    struct Move { int id, slot; };
    Move moves[256];
};
void promote_q6_tiles(void* bank, const void* panel, Q6Promotions batch, int count,
                      int tiles_per_expert, int cols, cudaStream_t stream);

// X[n,cols] times W[rows,cols]^T. Both activations and outputs are FP32.
void matmul(Encoding type, const void* weights, const float* x, float* y,
            int cols, int rows, int n, cudaStream_t stream);

// FP32 router [256,2048] and shared gate [2048] for two or three tokens.
void joint_router(const void* router, const void* gate, const float* x, float* scores,
                  float* shared_score, int n, cudaStream_t stream);

// Decode each selected row once and repeat it stride / cols times in place.
void decode_rows(Encoding type, const void* weights, float* y, int cols,
                 const int* device_ids, int n, int stride, cudaStream_t stream);

// Device-side expert buckets: offsets[257], order[n] of original (token*8+rank).
// slots[e] is the weight bank index (identity if null). Negative entries skip
// an expert without writing its output. Gather X[order[i]/input_divisor],
// scatter Y[order[i]] to preserve the original route order for the merge.
void grouped(Encoding type, const void* weights, const float* x, float* y,
             int cols, int rows, int n, const int* offsets, const int* order,
             const int* slots, int input_divisor, cudaStream_t stream);

} // namespace ae::cuda
