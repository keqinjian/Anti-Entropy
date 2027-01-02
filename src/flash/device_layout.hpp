#pragma once

#include "device.hpp"
#include "slots.hpp"
#include "kernels.cuh"
#include "matrix.hpp"
#include "backends/distribution.cuh"
#include "backends/gdn.cuh"
#include "backends/qsa.cuh"
#include "backends/workspace.hpp"
#include "codec/dense.cuh"
#include <charconv>

// The planner prices the same physical layer intervals and buffer layouts
// that the loader will bind. No device allocation or launch belongs here.
namespace ae::flash::detail::layout {
using gpu::Matrix;
using gpu::Code;

constexpr auto route_count(unsigned rows) { return group_limit(rows*active,gpu::group_rows); }
constexpr auto route_size(unsigned rows) { return route_count(rows)*sizeof(gpu::Route); }
constexpr int heads=48, inner=heads*128, channels=inner+2*16*128;
constexpr int kv=512, stack=4*width, rank=320;
constexpr int index_width=cuda::qsa_pool_width;
// After the last projection, each row has an idle mixer input buffer.
static_assert(cuda::rank_bytes<=stack*sizeof(float) && vocabulary<=cuda::rank_vocab);

// Reserve space outside the weight arena for a captured stage and its
// instantiated kernels, in addition to the ordinary driver headroom.
inline std::uint64_t graph_bytes(const qwen::Plan& p) {
    return p.graph ? 8*MiB*(1+p.mtp) : 0;
}

inline std::uint64_t outside_arena(const qwen::Plan& p) {
    return graph_bytes(p)+(p.sgemm ? cuda::Dense::bytes : 0);
}

constexpr std::size_t index_tail_bytes=3*index_width*sizeof(float);
constexpr auto tape_bytes=(sizeof(cuda::GdnUpdate35)+255)&~std::size_t(255);
static_assert(full_context==cuda::qsa_dense_limit && full_context==kv_prefix);
struct DeltaState {
    float history[3*channels],memory[inner*128],conv[4*channels],decay[heads],bias[heads],norm[128];
};
struct State {
    float norms[layers*2+1][stack],qnorm[12][256],knorm[12][256];
    float iqnorm[12][index_width],iknorm[12][index_width];
    gpu::Tables tables;
    const Byte* directory[layers][experts];
    int cursor;
};

struct Range {
    unsigned begin,end;
    bool contains(unsigned i) const { return begin<=i && i<end; }
    unsigned full() const { return end/4-begin/4; }
    unsigned recurrent() const { return end-begin-full(); }
    unsigned delta(unsigned i) const { return (i-i/4)-(begin-begin/4); }
};

struct VerificationSpace {
    std::size_t tape, index;
    std::size_t bytes() const { return tape+index; }
};

inline VerificationSpace verification_space(Range range,const qwen::Plan& p) {
    return {range.recurrent()*tape_bytes*p.mtp,
            p.mtp==2 && p.context>full_context ? range.full()*index_tail_bytes : 0};
}

// Both copies of a mirrored layer use its global attention ordinal. The
// prefix is in float-sized words, including any protected rows and scales.
struct KvBanks {
    std::array<KvStorage,layers/4> format{};
    std::array<std::size_t,layers/4+1> offset{};

    explicit KvBanks(const qwen::Plan& p) {
        for (unsigned i=0;i<format.size();++i) {
            format[i]=p.kv_storage(i);
            offset[i+1]=offset[i]+2*kv_extent(format[i],p.context);
        }
    }
    std::size_t words(Range r) const { return offset[r.end/4]-offset[r.begin/4]; }
};

// The rear card also holds the prefill overlap before its decode boundary.
inline Range weight_range(const qwen::Plan& p,const qwen::StageInfo& info) {
    return {info.begin && p.flash_prefill_split ? p.flash_prefill_split : unsigned(info.begin),unsigned(info.end)};
}

// Only mutable, already live state must be journalled. New KV rows sit
// beyond the committed prefix and are overwritten after a miss.
inline std::size_t preview_bytes(Range range,unsigned context) {
    return range.recurrent()*(offsetof(DeltaState,conv)+2*sizeof(cuda::GdnUpdate35))+
           (context>full_context ? 2*range.full()*index_tail_bytes : 0);
}

TailSpace kv_space(Range range,unsigned context,KvStorage storage,auto bytes) {
    const auto words=kv_words(storage);
    TailSpace space{2*range.full(),context,words*sizeof(float),range.end-range.begin,bytes};
    space.padding=(kv_extent(storage,context)-std::size_t(context)*words)*sizeof(float);
    return space;
}

struct Scratch {
    State* state;
    DeltaState* delta;
    float *history,*residual,*mixed,*inject,*input,*output;
    float *qkvz,*ba,*scores,*gdn,*shared,*routed,*gains;
    float *pools,*tails;
    int* selected;
    gpu::Route* routes;
    std::size_t bytes=0;

    Scratch(unsigned context,Range range,unsigned n,const KvBanks& banks,std::byte* base=nullptr) {
        WorkspaceCursor take{base,bytes};
        take(state,1);
        take(delta,range.recurrent());
        take(history,banks.words(range));
        const auto rows=range.full() ? pool_rows(context) : 0;
        take(pools,range.full()*rows*index_width);
        take(tails,rows ? range.full()*3*index_width : 0);
        take(residual,n*stack);
        take(mixed,n*width);
        take(inject,n*4);
        take(input,n*stack);
        take(output,std::max(vocabulary,n*active*hidden));
        // HC uses qkvz for FP32 gates or up to three BF16 input planes.
        static_assert(3*stack<=2*(channels+inner));
        // Attention data is dead before the shared and routed FFNs start.
        auto phase=take.phases();
        phase([&](auto alloc) {
            alloc(qkvz,n*(channels+inner));
            alloc(ba,n*2*heads);
            auto mixer=alloc.phases();
            mixer([&](auto a) {
                a(scores,std::min<unsigned>(n,cuda::qsa_score_rows)*rows);
                a(selected,rows ? n*cuda::qsa_selected : 0);
            });
            mixer([&](auto a) { a(gdn,cuda::gdn_scratch_rows(n)*cuda::gdn_flash_prefill_floats); });
        });
        phase([&](auto alloc) {
            alloc(shared,n*width);
            alloc(routed,n*active*width);
            alloc(gains,n);
            alloc(routes,route_count(n));
        });
    }
};

inline Code encoding(const Tensor& t) {
    static constexpr std::pair<std::string_view,Code> formats[]={
        {"BF16",Code::BF16}, {"Q8_0",Code::Q8}, {"Q6_K",Code::Q6},
        {"Q5_K",Code::Q5}, {"Q4_K",Code::Q4}, {"Q2_0",Code::Q2},
        {"IQ4_XS",Code::IQ4_XS}, {"IQ4_NL",Code::IQ4_NL},
        {"IQ3_S",Code::IQ3_S}, {"IQ3_XXS",Code::IQ3_XXS}, {"IQ2_S",Code::IQ2_S}
    };
    for (auto [name,kind]:formats) if (t.type==name) return kind;
    throw std::invalid_argument(t.name+": unsupported Flash CUDA format "+t.type);
}

inline Matrix describe(const Tensor& t,const Byte* w=nullptr) {
    const auto& format=codec(t);
    const auto in=t.dims[0], out=t.dims.size()==1 ? 1 : t.dims[1];
    const auto stride=in/format.width*format.bytes;
    if (in%format.width || t.bytes!=stride*out*(t.dims.size()==3 ? experts : 1))
        throw std::invalid_argument(t.name+": misaligned compressed rows");
    return {encoding(t),int(in),int(out),int(stride),w};
}

struct Triple {
    const Tensor &gate,&up,&down;
    std::uint64_t bytes() const { return (gate.bytes+up.bytes+down.bytes)/experts; }
};

inline Triple weights(const Container& part,unsigned layer,bool shared) {
    auto get=[&](const char* name,unsigned cols,unsigned out)->const Tensor& {
        const auto& t=part.at("blk."+std::to_string(layer)+".ffn_"+name+
                              (shared ? "_shexp.weight" : "_exps.weight"));
        std::vector<std::uint64_t> shape{cols,out};
        if (!shared) shape.push_back(experts);
        if (t.dims!=shape) throw std::invalid_argument(t.name+": wrong expert geometry");
        return t;
    };
    return {get("gate",width,hidden),get("up",width,hidden),get("down",hidden,width)};
}

// Matrix columns belong to their transformer block. The final HC and
// vocabulary projection stay on the last card, next to their input.
inline unsigned owner(const Tensor& t) {
    if (!t.name.starts_with("blk.")) return layers-1;
    const char* end=t.name.data()+t.name.size();
    unsigned layer;
    const auto [ptr,ec]=std::from_chars(t.name.data()+4,end,layer);
    if (ec!=std::errc{} || ptr==end || *ptr!='.' || layer>=layers)
        throw std::invalid_argument("invalid Flash layer "+t.name);
    return layer;
}

inline bool resident(const Tensor& t,unsigned context) {
    return Accelerator::owns(t) &&
           (context>full_context || t.name.find(".indexer.")==std::string::npos);
}
} // namespace ae::flash::detail::layout
