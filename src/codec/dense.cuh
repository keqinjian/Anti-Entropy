#pragma once
#include "backends/memory.hpp"
#include "codec/matrix_path.cuh"
#include "codec/matvec.cuh"
#include "codec/panel_grid.hpp"
#include <algorithm>
#include <memory>

namespace ae::cuda {

struct Routes;
inline constexpr std::size_t iq_mma_expert_bytes=4096*136;
void pack_iq_mma(Encoding type,const void* source,void* panel,cudaStream_t s,int experts=256);
int routed_tensor_target();
inline bool routed_tensor_supported() { return routed_tensor_target()>=80; }
// Disjoint FP32 matrices, with four-element aligned rows.
void copy_rows(const float* src,float* dst,const int* index,int width,int n,cudaStream_t);

// Borrowed on the same stream as Dense. Both Q6 layouts can consume
// integer limbs. Native GGUF and cache slots also support an FP16 tile.
struct ExpertPath {
    void* scratch=nullptr;
    RoutedMath math=RoutedMath::fp32;
    int l2_bytes=0;
    void grouped_raw(const void* w,const float* x,float* y,int k,int m,int routes,
                     const int* offsets,const int* order,const int* slots,int divisor,cudaStream_t) const;
    void iq_gate_up(Encoding,const void* gate,const void* up,const float* x,float* y,int n,
                    const int* offsets,const int* order,cudaStream_t,
                    const void* gate_panel=nullptr,const void* up_panel=nullptr) const;
    // Call Gate, Up, Down in order. Gate and Up use the same output.
    void iq_projection(Encoding,int p,const void* w,const float* x,float* y,int n,
                       const int* offsets,const int* order,const int* slots,int stride,cudaStream_t) const;
    void slot_projection(int p,const void* w,const float* x,float* y,int n,const Routes*,
                         const int* offsets,const int* order,const int* slots,cudaStream_t) const;
    void gate(const void* g,const void* u,const float* x,float* h,float* tmp,int n,
              const Routes*,const int* offsets,const int* order,cudaStream_t) const;
    // Deliver the delayed FFN update in channel slices when the working set fits.
    bool down_update(Encoding,const void* w,const float* h,float* routed,int n,const Routes*,
                     const int* offsets,const int* order,float* x,const float* shared,
                     const float* score,cudaStream_t) const;
    void down(const void* w,const float* h,float* y,int n,const Routes*,
              const int* offsets,const int* order,cudaStream_t) const;
};

// The expansion slab is shared by projections on one stream. Oversized
// matrices advance by output channels, leaving the input and pitch intact.
class Dense {
    static constexpr size_t tile=96ull<<20, work=4ull<<20;
    struct Backend;
    Buffer owned_;
    const Buffer& storage_;
    std::unique_ptr<Backend> backend_;
    cudaStream_t stream_;
    int reference_;
    bool half_mix_=false;
    bool own_panel_=false;
    bool& window_panel_=own_panel_;
    void init(MatrixProfile);
    struct Block32 {
        int4* codes;
        float2* scales;
        float2* offsets;
        void* input;
    };
    Block32 block32(int m,int n,bool affine,void* wide) const;
    void product32(Block32,const float*,float*,int m,int n,int pitch) const;
public:
    static constexpr size_t bytes=tile+work, max_elements=tile/sizeof(float);
    // Optional reference device coordinates FP32 reductions across sibling
    // architectures. Descriptors are validated on the executing device.
    Dense(cudaStream_t,bool enabled,int reference_device=-1,MatrixProfile profile={});
    // Bind different recipes to the owner's scratch and stream. The two
    // views execute in stream order and never retain a temporary panel.
    Dense(const Dense& owner,MatrixProfile);
    Dense(const Dense&)=delete;
    ~Dense();
    bool enabled() const { return backend_!=nullptr; }
    // Only during model upload, before the first projection consumes the slab.
    std::byte* upload_scratch() const { return storage_.data(); }
    bool half_mix() const { return half_mix_; }
    // The shared HC mixer can be enabled independently of Q8x4 tail projections.
    void enable_resident_tiles(Dense& prefix);
    void enable_volta_tail();
    bool block_mixer() const;
    // Precision views share the owner's stream and current window shape.
    // A panel split from a full window must not select a short-tail recipe.
    struct PanelScope {
        bool& active;
        bool prior;
        explicit PanelScope(Dense& dense):active(dense.window_panel_),prior(active) { active=true; }
        PanelScope(const PanelScope&)=delete;
        ~PanelScope() { active=prior; }
    };
    // Can complete FP32 panels be processed independently?
    bool independent_panels(int rows) const;
    // Full tiles can share temporary FP16 views until the next use of the slab.
    const void* borrow_half(Encoding,const void* packed,int count,int offset) const;

    ExpertPath experts(Encoding bank,int n,RoutedMath request) const;
    MatrixPath path(Encoding,int cols,int rows,int n,bool retained=false) const;
    // A retained panel uses the same layout as the ephemeral projection.
    // Its lifetime belongs to the weight arena. Decode always reads src.
    // Short FP32 views are single-panel alternatives to retained half weights.
    void retain(Encoding,const void*,void*,int cols,int rows,cudaStream_t,bool short_fp32=false) const;
    // A separate integer panel keeps short FP32 calls on the original source.
    void retain_q8_digits(const void* q8x4,void* dest,int cols,int rows) const;
    // Borrow until the next projection, only when the reference recipe
    // uses a single FP32 reduction along K and one column-major panel.
    const float* unsplit_columns(Encoding,const void*,int cols,int rows,int n,const void* retained,
                                 const float* short_fp32=nullptr) const;
    // A combined gate/up projection consumes its two FP32 sums in place.
    bool gate_up_q8(const void* gate,const void* up,const float* x,float* y,int cols,int rows,int n) const;
    // In a sequence of complete mixer panels, pass the down weights once.
    // Subsequent panels reuse the slab until another Dense operation.
    bool mix_down_q8(const void* down,const float* x,float* low,float* packed) const;
    // A short panel uses original Q8 weights and the caller's stream.
    bool short_panel(Encoding,const void*,const float*,float*,int cols,int rows,int n,cudaStream_t) const;
    bool multiply(Encoding,const void*,const float*,float*,int cols,int rows,int n,
                  int pitch=0,const void* retained=nullptr,const float* short_fp32=nullptr) const;
    // Both row-major inputs are already packed as a single FP16 plane.
    void multiply_half(const void* weights,const void* input,float* output,int cols,int rows,int n) const;
    static constexpr int fixed_min_rows=64;
    // Flash prefill. A null Q6 input reuses the immediately preceding
    // Q6 activation with identical K and token count. Beyond 4096 rows
    // lend a retired matrix of at least n*cols floats for the digit planes.
    bool multiply_fixed(Encoding,const void*,const float*,float*,int cols,int rows,int n,
                        int pitch=0,void* wide=nullptr,const void* q8_digits=nullptr) const;
    // Flash K=2560. Pack one signed byte per weight, with a shared scale
    // and optional additive constant per 32 channels.
    template<class Pack>
    bool project32(const float* x,float* y,int m,int n,int pitch,bool affine,void* wide,Pack pack) const {
        const auto panel=block32(m,n,affine,wide);
        if (!panel.codes) return false;
        pack(stream_,panel.codes,panel.scales,panel.offsets);
        product32(panel,x,y,m,n,pitch ? pitch : m);
        return true;
    }

    // Model-specific codecs produce a row-major FP32 tile on our stream.
    // F32 consumes it in place, leaving the caller's output free for GEMM.
    template<class Materialize>
    bool panels(const float* x,float* y,int cols,int rows,int n,int pitch,int row_limit,
                const float* retained,Materialize emit) const {
        if (!enabled() || n<32 || rows<64) return false;
        const auto grid=codec::PanelGrid::fit(cols,rows,max_elements,row_limit);
        return codec::project(grid,cols,retained,storage_.data<float>(),
            [&](int first,int count,float* dst) { return emit(stream_,first,count,dst); },
            [&](int first,int count,const float* view) {
                return multiply(Encoding::F32,view,x,y+first,cols,count,n,pitch ? pitch : rows);
            });
    }
};
}
