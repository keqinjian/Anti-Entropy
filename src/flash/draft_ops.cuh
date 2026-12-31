#pragma once
#include "kernels.cuh"

namespace ae::flash::gpu {

// Inputs and outputs are [rows,2560] and [rows,4*2560]. The draft FC uses
// one RMS across all four hidden streams. Both normalizations can run in place.
void draft_norm(cudaStream_t,const float* emb,const float* hidden,const float* gamma_e,
                const float* gamma_h,float* en,float* hn,int rows);

// Broadcast the projected embedding to each stream. residual may alias fc_h.
void draft_merge(cudaStream_t,const float* fc_e,const float* fc_h,float* residual,int rows);

// The RT input has four independent Q8 projections per token. Preserve
// their 16-lane reduction and add the embedding at the final store.
void draft_hidden(cudaStream_t,Matrix fc_h,const float* hidden,const float* fc_e,float* residual,int rows);

// Copy the selected vocabulary rows without dequantizing or changing their order.
void draft_head(cudaStream_t,Matrix full,const int* vocab,int count,Byte* dest);

// In-place Q6 vocabulary layout, shared by the target and both RT heads.
void pack_head(cudaStream_t,Byte* weights,int count);
void split_head(cudaStream_t,Byte* weights,int count,float2* norms);
// Only the first keep logits in rank order are exact. The last entry of
// a sampled prefix is the tie witness, not another sampling candidate.
void screen_head(cudaStream_t,Matrix,const float2* norms,const float* x,float* scores,
                 int rows,int* ids,float* temp,float* scratch,int keep);
void packed_head(cudaStream_t,Matrix,const float* x,float* y,int rows);

// Read selected Q6 rows directly. The fixed vocabulary returns compact
// scores in pack order. The guided proposal writes a masked full row.
inline constexpr int guide_prefix=6144,guide_ways=8;
void indexed_head(cudaStream_t,Matrix full,const int* ids,int count,const float* hidden,float* scores);
void guided_head(cudaStream_t,Matrix full,const float* prior,const float* hidden,float* scores);

// One row -> one device token ID. A null vocabulary selects the full head.
// Optional device scratch holds 256 floats for the parallel greedy reduction.
void draft_pick(cudaStream_t,const float* logits,const int* vocab,int count,int* id,float* scratch,float* upper);

} // namespace ae::flash::gpu
