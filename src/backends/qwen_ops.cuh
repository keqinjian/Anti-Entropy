#pragma once
#include <cuda_runtime_api.h>

namespace ae::cuda {
struct Routes {
    int ids[8];
    float weights[8];
};

void broadcast(float* residual,int* position,int pos,cudaStream_t);
void norm4(const float* x,const float* gamma,float* out,cudaStream_t,int n=1);
void inject_norm4(float* h,const float* update,const float* low,const float* gamma,float* out,cudaStream_t,int n);
// Store normalized half inputs and the four FP32 RMS scales for reconstruction.
void norm4_half(float* h,const float* update,const float* low,const float* gamma,void* out,float* scales,cudaStream_t,int n);
// Transpose groups of 4 x 32 columns for mix_q8_packed. Output must be 16-byte aligned.
// Spare blocks can warm the next projection while the RMS rows run.
void norm4_packed(const float* h,const float* gamma,float* out,cudaStream_t,int n,
                  const void* next=nullptr,int bytes=0);
void inject_norm4_packed(float* h,const float* update,const float* low,const float* gamma,float* out,
                         cudaStream_t,int n,const void* next,int bytes);
// Write the two halves of [n,4,E|H] directly. Each embedding is shared by
// all four streams, while each hidden stream has independent RMS weights.
void pair_hidden(const float* x,const float* gamma,float* pair,cudaStream_t,int n);
void pair_embedding(const float* x,const float* gamma,float* pair,cudaStream_t,int n);
void pair_half(const float* h,const float* hn,const float* e,const float* en,void* pair,cudaStream_t,int n);
// Two [4,2048] scratch rows hold the running bias and the last uncorrected
// forecast in the RMS coordinates used by pair_hidden.
void adjust_draft(float* forecast,float* history,cudaStream_t);
void observe_draft(const float* target,float* history,cudaStream_t);
// Store 256 activated values in packed or low. For pitch 260, also replace
// low[256..259] per row with the injection coefficients used by inject and merge.
// Optionally sum five contiguous FP32 panels in order before activation.
void activate_hc(float* low,cudaStream_t,int n=1,float* packed=nullptr,int pitch=260,const float* parts=nullptr);
void mix(const float* norm,const float* gate,float* x,cudaStream_t,int n=1);
// Fused 256-to-8192 FP32 projection and four-stream mix, including short final tiles.
void mix_columns(const float* weights,const float* packed,const float* norm,float* out,cudaStream_t,int n);
bool half_mix_supported();
// Activate low[n,260] into n*256 half values, then mix complete 128-row
// tiles using the FP32 residual and RMS scales instead of a second panel.
void mix_half(const void* weights,float* low,const float* residual,const float* gamma,const float* scales,
              float* out,void* scratch,cudaStream_t,int n);
void inject(float* residual,const float* y,const float* low,cudaStream_t,int n=1);
void apply_ple(float* h,const float* key,const float* value,const float* nk,const float* nq,
               const float* nc,const void* conv,float* history,const int* position,cudaStream_t);
// Optional undo[n,8192] records each overwritten slot before its update.
// To retain k rows, restore up to nine entries starting at undo[k] into
// the ring starting at (start+k)%9, with start taken from position if set.
// Optional scratch[n,4,2] stores prefill gates and scales in FP32.
void apply_ple_batch(float* h,const float* key,const float* value,const float* nk,const float* nq,
                     const float* nc,const void* conv,float* history,int start,int n,cudaStream_t,
                     const int* position=nullptr,float* undo=nullptr,float* scratch=nullptr);
void route(const float* logits,Routes* top,cudaStream_t,int n=1);
// Stable expert groups of eight distinct picks per row. Scratch reuses router logits (n*256 floats).
// offsets[257] slices order[8*n], whose entries are original row*8 + rank.
void group_routes(const Routes* top,int n,int* offsets,int* order,void* scratch,cudaStream_t);
void swiglu(float* gate,const float* up,int count,cudaStream_t);
void merge_update(float* x,const float* shared,const float* score,
                  const float* routed,const Routes* top,cudaStream_t,int n);
void merge(float* h,const float* low,const float* shared,const float* score,
           const float* routed,const Routes* top,cudaStream_t,int n=1);
}
