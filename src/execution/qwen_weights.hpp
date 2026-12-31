#pragma once
#include "backends/memory.hpp"
#include "core/binary_file.hpp"
#include "execution/qwen.hpp"
#include "codec/batch.cuh"
#include "codec/winner.cuh"
#include "codec/dense.cuh"
#include "planner/inspect.hpp"
#include <array>
#include <exception>
#include <functional>
#include <memory>
#include <span>

namespace ae::qwen {
inline constexpr uint64_t host_reserve=256*MiB; // tokenizer, row cache, staging, logits and sampler
inline constexpr int vocab=248320, blocks=40, width=2048;
inline constexpr int mixer_panel_rows=1024;
inline constexpr uint64_t expert_bytes=210ull*2048*512/256; // One Q6_K projection
inline constexpr uint64_t bundle_bytes=3*8*expert_bytes;
inline constexpr uint64_t layer_bytes=3*256*expert_bytes;
inline constexpr size_t history_count=3*8192, state_count=32*128*128;
inline constexpr size_t ple_history_count=9*8192;

struct Segment {
    int begin=0,end=blocks;
    bool owns(int i) const { return i>=begin && i<end; }
    bool drafts(const Request& r) const { return end==blocks && r.mtp; }
};

// MTP verifies several rows on the GPU. Give the entire CPU pool to prefill.
inline unsigned cpu_decode_slots(const Request& req) {
    return req.mtp && req.codec_policy==CodecPolicy::mapped ? 0 : req.cpu_experts;
}

struct Layout {
    Segment segment;
    int resident=blocks;  // first layer requiring streaming
    unsigned slots=0,upload_slots=0,file_readers=1;
    unsigned work_slots=0,down_slots=0; // full experts, then individual Down projections
    unsigned host_slots=0,gate_slots=0; // CPU quota and transient decode slots on the owning stage
    unsigned staging_workers=0; // Dedicated readers share the expert worker budget.
    size_t row_slab=0; // PLE upload, then sparse CPU input/output
    bool borrows_workspace() const { return work_slots || down_slots; }
    unsigned preload=0;  // complete Q6_K layers initially in reusable slots
    unsigned adaptive=0; // number of reusable per-layer panels
    // The final panels revert to native order on their own.
    // Spread the persistent slots over the other layers to avoid duplicates.
    int seed_end() const { return segment.end-int(adaptive); }
    unsigned seed_per_layer() const {
        const int depth=seed_end()-resident;
        return adaptive && depth>0 ? (slots-256*adaptive)/depth : 0;
    }
    bool elastic=false, overlap=false;
    uint64_t input_tile=0,input_backing=0; // optional file-backed token input
    uint64_t map_bytes=0,mapped_input=0; // pinned, not part of the expert payload
    bool indexed=false, input=false;
    uint64_t disk_weights=0,load_pinned=0;
    uint64_t cache_bytes() const { return slots*3*expert_bytes; }
    uint64_t weights=0, host_weights=0, workspace=0, transfer=0, pinned=0;
    uint64_t device_total() const { return weights+workspace+transfer+cache_bytes()+projection_bytes; }
    bool q6x4=false;
    uint64_t projection_bytes=0;
    struct Projection { const Tensor* tensor; uint64_t bytes; bool short_fp32=false; };
    std::vector<Projection> projections;
    struct VerifyMixer { int layer; bool ffn; };
    std::vector<VerifyMixer> verify_mixers;
    // The two planes contain all Q8 bytes. Only their norm table is extra.
    static constexpr uint64_t screen_bytes=uint64_t(vocab)*sizeof(float2);
    bool screen=false;
    unsigned stage_input(const Model&,const Request&,uint64_t cap,uint64_t ram,uint64_t pin);
    void promote_experts(unsigned count);
    void retain_projections(const Model&,uint64_t room,const Request&,int sm,unsigned reads=0);
    std::string select_codec(const Model&,const Request&,int sm,uint64_t cap,unsigned cores);
};

// Aligned bytes of all block tensors, including only the indexer variant
// requested by this context. Shared input and tail tensors live outside
// the layer sums because the final stage may also need draft embeddings.
class WeightIndex {
    std::array<uint64_t,blocks+1> prefix{};
    uint64_t embedding=0,tail=0;
    bool indexed;
public:
    WeightIndex(const Model&,bool indexed);
    unsigned map_input(Layout&,uint64_t cap,uint64_t host_budget) const;
    uint64_t size(Segment seg,const Request& req) const {
        return prefix[seg.end]-prefix[seg.begin]+(seg.begin==0 || seg.drafts(req) ? embedding : 0)+
               (seg.end==blocks ? tail : 0);
    }
    Layout layout(uint64_t cap,uint64_t ram,uint64_t pinned,uint64_t work,
                  const Request&,Segment) const;
};

// Absolute layer boundaries also govern retained weights, helper partitions
// and audit replays. The default profile describes the owning (tail) backend.
struct PrefillSchedule {
    int expert_start,half_start;
    cuda::RoutedMath expert;
    int two_digit_start=blocks+1;
    int half_min_rows=0;
    bool compressed_q8=false;

    constexpr cuda::MatrixProfile at(int layer) const {
        const auto dense=layer>=half_start ? MatmulMode::fast : MatmulMode::strict;
        const auto routed=layer<expert_start ? cuda::RoutedMath::fp32 :
                          layer<two_digit_start ? expert : cuda::RoutedMath::i8x2;
        return {dense,routed,half_min_rows,compressed_q8 && layer<half_start};
    }
};

constexpr PrefillSchedule prefill_schedule(MatmulMode mode) {
    using enum cuda::RoutedMath;
    constexpr int never=blocks+1;
    switch (mode) {
        case MatmulMode::fast:         return {0,0,i8};
        case MatmulMode::compensated:  return {0,never,i8x3};
        case MatmulMode::compensated4: return {0,never,i8x4};
        case MatmulMode::tail3:        return {0,blocks-12,i8x3};
        case MatmulMode::staged:       return {blocks/2,blocks-12,i8x3};
        // Keep the first half untouched. Switch the two projections
        // together in the second half, subject to the backend's row limits.
        case MatmulMode::cascade:      return {blocks/2,blocks/2,i8x2};
        // Keep the first two attention cycles in FP32. Spend three
        // digits through mid-depth while dense panels switch at cycle 5.
        case MatmulMode::progressive:  return {8,16,i8x3,blocks/2};
        // On short tiles the routed path already uses FP32. Give the
        // dense projections the same protection, regardless of cache size.
        case MatmulMode::tiled:
        case MatmulMode::guarded:      return {1,16,i8x3,16,1024,true};
        case MatmulMode::strict:       return {never,never,fp32};
        case MatmulMode::flash_iq:     throw std::invalid_argument("flash-iq requires Flash Next");
    }
    throw std::invalid_argument("unknown prefill schedule");
}

constexpr cuda::MatrixProfile prefill_math(MatmulMode mode,int layer=blocks) {
    return prefill_schedule(mode).at(layer);
}

struct Matrix {
    const std::byte* data{};
    cuda::Encoding format{};
    int cols{},rows{};
    const cuda::Dense* dense=nullptr;
    const std::byte* expanded=nullptr;
    const float* short_fp32=nullptr;

    // A borrowed panel remains valid until the next use of the dense slab.
    const void* half_view(int n,int offset=0) const {
        if (!dense || dense->path(format,cols,rows,n,expanded!=nullptr).layout!=cuda::Layout::half)
            return nullptr;
        return expanded ? expanded : dense->borrow_half(format,data,cols*rows,offset);
    }

    void operator()(const float* in,float* out,cudaStream_t s,int n=1) const {
        if (n>=2 && n<=4 && format==cuda::Encoding::Q8x4 && cols==4096 && rows==2048 &&
            cuda::verify_q8_output(data,in,out,s,n)) return;
        if (n>=32 && dense && dense->multiply(format,data,in,out,cols,rows,n,0,expanded,short_fp32)) return;
        if (n>=4 && n<=16 && rows>=8192 && dense && dense->short_panel(format,data,in,out,cols,rows,n,s)) return;
        cuda::matmul(format,data,in,out,cols,rows,n,s);
    }
};
// Only the vocabulary head has a progressive representation. The rest
// of the engine never sees a new quantization or another matrix mode.
struct Vocabulary : Matrix {
    bool split=false;
    void operator()(const float* x,float* y,cudaStream_t s,int n=1) const {
        if (split) cuda::bounded::full(data,x,y,rows,n,s);
        else Matrix::operator()(x,y,s,n);
    }
    void draft(const float* x,cuda::DraftGuides guides,float* y,int n,cudaStream_t s) const {
        (split?cuda::draft_split_q8:cuda::draft_q8)(data,x,guides,y,rows,n,s);
    }
};
struct Mixer {
    const float* norm;
    Matrix down,up;
    int hc_candidate=cuda::hc_candidate::automatic;
    const void* verify_panel=nullptr;
};
struct Gdn { Matrix qkvz, ba; const float *conv,*decay,*bias,*norm; };
struct Qsa {
    Matrix q,k,v; const float *nq,*nk;
    Matrix iq,ik; const float *inq,*ink;
};
struct Layer {
    Mixer attn,ffn;
    Gdn recurrent{};
    Qsa attention{};
    Matrix projection,router,shared_router;
    std::array<Matrix,3> experts,shared; // gate, up, down
};
struct Ple { Matrix k,v; const float *nk,*nq,*nc; const void* conv; };

class Weights {
    using Readers=std::array<BinaryFile*,4>;
    struct Range { Readers files{}; uint64_t offset{}; };
    std::array<std::array<Range,3>,blocks> ranges_{};
    std::vector<std::unique_ptr<BinaryFile>> files_;
    std::unique_ptr<cuda::Dense> prefix_;
    cuda::Buffer gpu_;
    cuda::Pinned locked_;
    std::unique_ptr<std::byte[]> ram_;
    struct InputWindow {
        BinaryFile file;
        const uint64_t offset,stride;
        cuda::Event consumed;
        std::vector<int> order;
        InputWindow(const std::filesystem::path&,const Tensor&,size_t bytes);
    };
    std::unique_ptr<InputWindow> input_window_;
public:
    cuda::Buffer expert_bank;
    double upload_gbps=0;
    Matrix input;
    Vocabulary output;
    Ple ple;
    Mixer head;
    std::array<Layer,blocks> layers;

    void read(int layer,int projection,int id,std::byte* dst,unsigned lane=0) const;
    void read_input(std::span<const int> ids,float* dst,int* tokens,cudaStream_t stream);
    void enable_resident_tiles(cuda::Dense& dense);
    struct Cancelled : std::exception {
        const char* what() const noexcept override { return "weight loading cancelled"; }
    };
    Weights(const Model&,const Layout&,int gpu,const std::function<bool()>& cancelled,
            const cuda::Dense* dense=nullptr,MatmulMode mode=MatmulMode::strict);
};
}
