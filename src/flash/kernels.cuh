#pragma once
#include "codec/kv.hpp"
#include "routing.hpp"
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstddef>

namespace ae::cuda { class Dense; }
namespace ae::flash::gpu {
using Byte=std::uint8_t;
enum class Code { BF16, Q8, Q6, Q5, Q4, Q2, IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S, Q4_0, Q8x4, Q6Head, Q6Split, BF16x8 };
struct Tables {
    Byte iq2s[1024*8],iq3s[512*4],iq3xxs[256*4];
    std::int8_t iq4[16];
    double roots[64];
};

struct Matrix {
    Code code;
    int cols,out,stride;
    const Byte* weights;
    const float* retained=nullptr;
};

// Each slot packs [gate | up | down], in the original compressed formats.
// Picks hold device addresses for this batch only. All users of one expert
// share its slot, including repeated selections within a prefill window.
inline constexpr int group_rows=8;
inline constexpr int tile_min_picks=64;
struct Route {
    const Byte* slot;
    int first,count;
    float gain[group_rows];
    int pick[group_rows];
};
struct GroupShape {
    int wide, half, tail; // Counts of 32, 16 and 1..8 row groups.
};
struct RouteBatch {
    Route* data=nullptr;
    // The first 2*tiles groups form 16-row tiles. The first 4*wide also form 32-row tiles.
    int groups=0,tiles=0,wide=0;
    const GroupShape* device=nullptr;
    bool paired=false;
    bool striped=false;
    bool down_packet=false;
    bool tensor=false,volta=false;
    float* row_scales=nullptr;
};

bool has_iq_pairs();
bool has_iq_mma();
bool has_volta_mma();
void prepare_packed_output();
int prepare_attention();
void pack_rank(cudaStream_t,Byte* weights,int rows);
// Reorder compressed Gate and Up in place only in a complete permanent bank.
bool stripe_experts(cudaStream_t,Code,Byte* base,std::size_t stride);
void stripe_down(cudaStream_t,Byte* down,std::size_t stride);

// Reuse the end of the gate scratch until the final scatter retires.
RouteBatch group(cudaStream_t,const float* logits,Route*,const Byte* const* directory,
                 int rows,float* scratch,const double* roots=nullptr);
void expand_ple(cudaStream_t,const Tables*,const Byte*,float*,int n);
void apply_ple(cudaStream_t,float* residual,float* key,const float* value,const float* history,
               const float* norms,int pos,int n,const double* roots=nullptr);
bool expand_panel(cudaStream_t,const Tables*,Matrix,int first,int rows,float* panel);
bool project_fixed(cuda::Dense&,const Tables*,Matrix,const float* x,float* out,int n,int pitch,void* wide);
bool project_panel(cuda::Dense&,const Tables*,Matrix,const float* x,float* out,int n,int pitch);
// A complete directory lets decode identify shared experts before either multiply.
RouteBatch route(cudaStream_t,const float* logits,Route* out,const Byte* const* directory,
                 int rows=1,bool paired=false);
void project(cudaStream_t,const Tables*,Matrix,const float* x,float* y,int count,int pitch=0,bool pair=false,
             float* scratch=nullptr);
void expert(cudaStream_t,const Tables*,Matrix gate,Matrix up,Matrix down,
            const float* x,float* hidden,float* tmp,float* y,int count,
            RouteBatch batch={},bool pair=false,bool resident=false);
void swiglu(cudaStream_t,float* gate,const float* up,int count);
void preserve_tail(cudaStream_t,const float* raw,float* tail,int pos,const int* cursor);
void combine(cudaStream_t,const float* routed,const float* shared,
             const float* gains,float* residual,const float* inject,int active,int rows);
// Entire residual layers remain device-side between the PLE gather and
// the final vocabulary read. One recurrent state belongs to this sequence.
struct Branch {
    Matrix down,up,inject;
    const float* norm;
};
bool recurrent_inputs(cudaStream_t,const Tables*,Matrix qkv,Matrix z,Matrix beta,Matrix alpha,
                      const float* x,float* qkvz,float* ba,int n);
bool attention_inputs(cudaStream_t,const Tables*,Matrix q,Matrix k,Matrix v,
                      const float* x,float* query,float* key,float* value,int n);
void mix(cudaStream_t,cuda::Dense&,const Tables*,Branch,float* residual,float* norm,float* low,
         float* gate,float* inject,float* x,int rows,bool parallel=false,bool pair_mix=false,
         const float* previous=nullptr,bool iq_prefill=false);
// For compressed histories key and value point at the packed planes.
// Each fresh projection contains rows * kv FP32 elements from row zero.
void attention(cudaStream_t,float* q,float* key,float* value,const int* selected,float* output,
               const float* qnorm,const float* knorm,int pos,int rows,const int* cursor=nullptr,
               float* scratch=nullptr,bool share_keys=false,int window_bytes=0,
               KvStorage storage=KvStorage::f32,const float* fresh_k=nullptr,const float* fresh_v=nullptr);
// The RT draft uses all previous cells. Long histories reduce one
// numerically stable softmax partial per head and 2,048 positions.
inline constexpr unsigned draft_span=2048;
inline constexpr unsigned draft_partials(unsigned context) {
    return context>draft_span ? (context+draft_span-1)/draft_span*24*(256+2) : 0;
}
void draft_attention(cudaStream_t,float* q,float* key,float* value,float* output,
                     const float* qnorm,const float* knorm,int pos,int rows,float* partials,
                     float* scratch,unsigned scratch_floats);
} // namespace ae::flash::gpu
