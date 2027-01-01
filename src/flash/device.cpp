#include "device.hpp"
#include "device_draft.hpp"
#include "decode_timing.hpp"
#include "core/load_progress.hpp"
#include "planner/stage_cost.hpp"
#include "planner/vram.hpp"
#include "slots.hpp"
#include "panel_plan.hpp"
#include "matrix.hpp"
#include "kernels.cuh"
#include "backends/memory.hpp"
#include "backends/upload_timing.hpp"
#include "backends/workspace.hpp"
#include "codec/batch.cuh"
#include "codec/dense.cuh"
#include "codec/transfer.hpp"
#include "host_dispatch.hpp"
#include "backends/gdn.cuh"
#include "backends/distribution.cuh"
#include "backends/greedy.cuh"
#include "backends/qsa.cuh"
#include "core/binary_file.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace ae::flash::detail {
namespace {
using cuda::check;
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
constexpr std::uint64_t graph_reserve=8*MiB;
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
Range weight_range(const qwen::Plan& p,const qwen::StageInfo& info) {
    return {info.begin && p.flash_prefill_split ? p.flash_prefill_split : unsigned(info.begin),unsigned(info.end)};
}

// Only mutable, already live state must be journalled. New KV rows sit
// beyond the committed prefix and are overwritten after a miss.
std::size_t preview_bytes(Range range,unsigned context) {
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

Code encoding(const Tensor& t) {
    static constexpr std::pair<std::string_view,Code> formats[]={
        {"BF16",Code::BF16}, {"Q8_0",Code::Q8}, {"Q6_K",Code::Q6},
        {"Q5_K",Code::Q5}, {"Q4_K",Code::Q4}, {"Q2_0",Code::Q2},
        {"IQ4_XS",Code::IQ4_XS}, {"IQ4_NL",Code::IQ4_NL},
        {"IQ3_S",Code::IQ3_S}, {"IQ3_XXS",Code::IQ3_XXS}, {"IQ2_S",Code::IQ2_S}
    };
    for (auto [name,kind]:formats) if (t.type==name) return kind;
    throw std::invalid_argument(t.name+": unsupported Flash CUDA format "+t.type);
}

Matrix describe(const Tensor& t,const Byte* w=nullptr) {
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

Triple weights(const Container& part,unsigned layer,bool shared) {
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

struct Matrices { Matrix gate,up,down; };
struct Block {
    Matrix q,k,v,iq,ik;           // full attention
    Matrix qkv,z,beta,alpha;       // recurrent
    Matrix out,router,gain;
    Matrices shared;
    const void* fixed_out=nullptr;
};

struct Cache {
    const Triple routed;
    const Matrices maps;
    Byte* base;
    unsigned permanent,borrowed=0;
    std::vector<Byte*> tails,scratch;
    ExpertSlots slots;
    using HostBank=codec::HostExperts<experts>;
    std::unique_ptr<HostBank> host;
    std::vector<const Byte*> directory;
    bool striped=false;
    bool down_packet=false;

    Cache(Triple t,Byte* data,unsigned count,CodecPolicy mode):routed(t),
        maps{describe(t.gate),describe(t.up),describe(t.down)},base(data),permanent(count),slots(count,mode) {}

    Byte* address(unsigned slot) const {
        if (slot<permanent) return base+slot*routed.bytes();
        const auto i=slot-permanent;
        return i<borrowed ? tails[i] : scratch[i-borrowed];
    }

    void resize(unsigned pages,unsigned extra) {
        // Keep the common prefix. Changing the tail count also changes
        // the logical IDs of the scratch slots that follow it.
        if (pages!=borrowed) {
            slots.resize(permanent+std::min(pages,borrowed));
            directory.clear();
        }
        borrowed=pages;
        slots.resize(std::min(experts,permanent+borrowed+extra));
        if (!slots.all_fit()) directory.clear();
    }
};

void upload(void* dst,const void* src,std::size_t n,cudaStream_t stream) {
    check(cudaMemcpyAsync(dst,src,n,cudaMemcpyHostToDevice,stream));
}
} // namespace

bool Accelerator::owns(const Tensor& t) {
    return t.name!="token_embd.weight" && t.type!="F32" && t.type!="F16" &&
           t.dims.size()<=2;
}

namespace {
// Matrix columns belong to their transformer block. The final HC and
// vocabulary projection stay on the last card, next to their input.
unsigned owner(const Tensor& t) {
    if (!t.name.starts_with("blk.")) return layers-1;
    const char* end=t.name.data()+t.name.size();
    unsigned layer;
    const auto [ptr,ec]=std::from_chars(t.name.data()+4,end,layer);
    if (ec!=std::errc{} || ptr==end || *ptr!='.' || layer>=layers)
        throw std::invalid_argument("invalid Flash layer "+t.name);
    return layer;
}

bool resident(const Tensor& t,unsigned context) {
    return Accelerator::owns(t) &&
           (context>full_context || t.name.find(".indexer.")==std::string::npos);
}

struct Costs {
    std::uint64_t weights=0, stripe=0;
};

struct DeviceBudget {
    std::uint64_t bytes;
    unsigned fp32;
    int sm;
};

// Two adjacent waves pair the owner's front with the guest's tail,
// then the guest's front with the owner's tail.
std::array<unsigned,2> duet_splits(unsigned owner,unsigned guest,std::span<const DeviceBudget> gpu) {
    if (gpu[0].sm!=gpu[1].sm) return {};
    // Two-row graphs scale only partly with SM count. PLE + eager layer
    // and the output + RT head are priced in local graph-layer times.
    const double ratio=(1.+double(gpu[0].fp32)/gpu[1].fp32)*.5;
    auto wave=[&](unsigned front,unsigned tail) {
        return std::max(front+3.5,(layers-tail+7.)*ratio);
    };
    // Move at most the owner's trailing GDN layers. No long-lived KV
    // or index group has to cross devices when a second writer joins.
    auto cost=[&](unsigned cut) { return wave(cut,guest)+wave(guest,cut); };
    const auto floor=std::max(guest,owner-owner%4);
    auto cut=owner;
    while (cut>floor && cost(cut-1)<cost(cut)) --cut;
    if (cost(cut)>=.97*2*wave(owner,owner)) return {};
    return {cut==owner ? 0 : cut,guest};
}

// Estimate only the visible price of expert transfers. A cold tile and
// subsequent tiles have the same projection shapes, but move different
// numbers of bytes. Do not charge again for work hidden by GPU execution.
struct Sample {
    double first, steady, decode, read_us_per_byte, steady_fraction, decode_fraction;
    double layers;

    planner::StageCost estimate(unsigned depth,std::uint64_t cold,std::uint64_t tail,
                                bool pipeline,double repeats) const {
        const auto scale=depth/layers;
        const double wave=steady*scale+cold*steady_fraction*read_us_per_byte;
        const double serial=(first+decode)*scale+tail*decode_fraction*read_us_per_byte;
        return pipeline ? planner::StageCost{serial,wave}
                        : planner::StageCost{serial+repeats*wave,0};
    }
};

struct Deficit { std::uint64_t prompt,decode; };

Deficit deficit(const qwen::StageInfo& stage,const TailSpace& space,unsigned used) {
    const auto free=std::min<std::uint64_t>(stage.kv_loan_slots,space.available(used));
    const auto missing=experts-stage.slots-free;
    return {missing*space.stripe,(missing-std::min<std::uint64_t>(missing,stage.decode_extra_slots))*space.stripe};
}

Sample calibrate(const Profile::Stage& s,double repeats,Deficit gap) {
    const double warm=s.repeat.us/repeats;
    const double bytes=s.repeat.expert_bytes/repeats;
    const auto price=s.first.expert_bytes>bytes && s.first.us>warm
        ? std::min((s.first.us-warm)/(s.first.expert_bytes-bytes),s.first.us/s.first.expert_bytes)
        : 0.;
    // At a full bank the first touch is compulsory. Only subsequent misses
    // are candidates for removal when the next layout provides more slots.
    const auto pressure=gap.prompt ? std::min(1.,bytes/gap.prompt) : 1.;
    const double active=gap.decode ? std::min(1.,double(s.decode.expert_bytes)/gap.decode) : 0.;
    return {s.first.us,std::max(0.,warm-price*pressure*gap.prompt),
            std::max(0.,s.decode.us-price*active*gap.decode),price,pressure,active,
            double(s.layout.end-s.layout.begin)};
}

bool split_layers(qwen::Plan& p,std::span<const DeviceBudget> budgets,
                  const std::array<Costs,layers>& costs,const Limits& limits,unsigned split,
                  const Profile* prior) {
    const unsigned count=unsigned(budgets.size());
    const KvBanks banks(p);
    const bool pipeline=p.prefill_buffer_bytes!=0;
    // Prefix sums allow arbitrary contiguous intervals at constant cost.
    std::array<Costs,layers+1> sum{};
    for (unsigned i=0;i<layers;++i)
        sum[i+1]={sum[i].weights+costs[i].weights,sum[i].stripe+costs[i].stripe};
    auto stripe=[&](unsigned a,unsigned b) { return sum[b].stripe-sum[a].stripe; };
    auto space=[&](unsigned a,unsigned b) {
        return kv_space({a,b},p.context,p.kv_storage(),[&](unsigned i){return costs[a+i].stripe;});
    };

    const bool stream=pipeline && p.window>=full_context;
    double repeats=stream ? 1. : 0.;
    std::vector<Sample> samples;
    if (prior) {
        if (p.window!=prior->window || prior->prompt<2*p.window)
            throw std::invalid_argument("Flash calibration needs two complete prefill windows");
        repeats=double(prior->prompt-p.window)/p.window;
        int cursor=0;
        for (const auto& s:prior->stages) {
            const auto& l=s.layout;
            if (l.device!=limits.gpus[samples.size()] || l.begin!=cursor || l.end<=cursor ||
                l.end>int(layers) || l.slots>experts || l.kv_loan_slots>experts-l.slots ||
                s.first.rows!=p.window || s.repeat.rows!=prior->prompt-p.window)
                throw std::invalid_argument("Flash profile does not cover the requested GPU sequence");
            const auto gap=deficit(l,space(l.begin,l.end),prior->prompt);
            samples.push_back(calibrate(s,repeats,gap));
            cursor=l.end;
        }
        if (cursor!=layers) throw std::invalid_argument("incomplete Flash profile");
    }
    auto fit=[&](unsigned i,unsigned a,unsigned b)->std::optional<qwen::StageInfo> {
        if (i==0 && split && b!=split) return {};
        const Range range{a,b};
        const auto scratch=Scratch(p.context,range,p.window,banks).bytes;
        const auto base=sum[b].weights-sum[a].weights+scratch+(p.sgemm?cuda::Dense::bytes:0)+
                        (p.graph ? graph_reserve*(1+p.mtp) : 0);
        const auto unit=stripe(a,b);
        if (base+active*unit>budgets[i].bytes) return {};
        const auto slots=std::min<std::uint64_t>(experts,(budgets[i].bytes-base)/unit);
        if (p.graph && slots<experts) return {};
        // All mixed banks use a resident graph. Only uniform streaming
        // plans need scratch and unused KV rows for additional experts.
        if (slots==experts)
            return qwen::StageInfo{limits.gpus[i],int(a),int(b),base+slots*unit,experts,p.graph,true};
        const auto unused=scratch-Scratch(p.context,range,1,banks).bytes;
        const auto loan=std::min<std::uint64_t>(experts-slots,unused/unit);
        const auto tail=std::min(experts-slots,space(a,b).available(1));
        return qwen::StageInfo{limits.gpus[i],int(a),int(b),base+slots*unit,
                               unsigned(slots),p.graph,true,unsigned(loan),unsigned(tail)};
    };
    // A calibrated trace already includes the exposed decode time. Only
    // apply the phase prior to an uncalibrated, fully resident chain.
    const bool phased=phase_policy(p.codec_policy) && p.graph && !prior;
    const auto demand=planner::Waves::for_goal(p.goal,pipeline);
    auto path=planner::partition(layers,count,phased ? demand.weight() : repeats,[&](unsigned i,unsigned a,unsigned b)
            ->std::optional<planner::StageCost> {
        auto stage=fit(i,a,b);
        if (!stage) return {};
        const auto unit=stripe(a,b);
        if (prior) {
            const auto gap=deficit(*stage,space(a,b),prior->prompt);
            return samples[i].estimate(b-a,gap.prompt,gap.decode,pipeline,repeats);
        }
        // Without timings preserve the dimensionless hardware heuristic:
        // balance the slowest wave, or price cold compressed slots in serial.
        const auto missing=experts-stage->slots;
        const double depth=double(b-a)/budgets[i].fp32;
        if (phased) return demand.stage(depth,depth);
        const auto capacity=unit*stage->slots+budgets[i].bytes-stage->bytes;
        const double pressure=double(unit)/std::min(capacity,experts*unit);
        return planner::StageCost{stream ? 0. : double(missing*missing*unit),depth*pressure};
    });
    if (path.ends.empty()) return false;
    // The cold pipeline and interleaved writers may use the replica.
    // Solo decode and all checkpoints use the ordinary ownership cut.
    unsigned mirror=0;
    if (phase_policy(p.codec_policy) && p.graph && !split && count==2 && pipeline &&
        p.prefix_cache && p.goal==Goal::balanced) {
        const bool timed=prior && prior->stages[0].decode.rows && prior->stages[1].decode.rows;
        auto rates=[&](unsigned i) {
            const double unit=1./budgets[i].fp32;
            if (!prior) return planner::PhaseTimes{unit,unit};
            const auto& s=prior->stages[i];
            const double depth=s.layout.end-s.layout.begin;
            return planner::PhaseTimes{s.repeat.us/s.repeat.rows/depth,
                                       timed ? s.decode.us/s.decode.rows/depth : unit};
        };
        auto cuts=[&](unsigned extra) {
            return planner::replica_cuts(layers+extra,rates(0),rates(1),[&](unsigned cut) {
                return cut>=extra+2 && fit(0,0,cut-extra) && fit(1,cut-extra,layers);
            });
        };
        auto [cold,hot]=cuts(0);
        const auto readers=limits.cores/count;
        if (cold && readers && !prior && p.sgemm && p.window>=2048 && p.codec_policy==CodecPolicy::phase &&
            budgets[0].sm==budgets[1].sm) {
            // Estimate transfers and PLE projections at three layer times.
            // Gate and convolution cost four on one CPU, shared by the team.
            const auto extra=3u+4u/readers;
            const auto adjusted=cuts(extra).cold;
            if (adjusted && adjusted<cold+extra) {
                // Preserve the number of mirrored layers. Both cards still
                // pass the same memory checks, including all expert slots.
                const auto shift=cold+extra-adjusted;
                // With compensated projections and routed MMA, the rear
                // stage also carries the full vocabulary and RT preparation.
                // Share the uncalibrated imbalance, keeping the owner fixed.
                const auto overlap=p.matmul==MatmulMode::flash_iq && p.mtp==2 ? shift/2 : 0;
                hot-=shift;
                cold=std::min(cold-shift+overlap,hot-1);
            }
        }
        if (cold) {
            p.flash_prefill_split=mirror=cold;
            p.kv_replica_begin=cold/4;
            p.kv_replica_end=hot/4;
            path.ends.front()=hot;
            if (!prior && p.mtp) p.flash_duet_splits=duet_splits(hot,cold,budgets);
            p.flash_preload_bytes+=experts*stripe(cold,hot);
        }
    }
    p.slots=p.decode_extra_slots=experts;
    for (unsigned i=0,a=0;i<count;++i) {
        const auto begin=i && mirror ? mirror : a;
        auto stage=*fit(i,begin,path.ends[i]);
        stage.sm=unsigned(budgets[i].sm);
        stage.iq_prefill=p.matmul==MatmulMode::flash_iq && (stage.sm>=80 || stage.sm==70);
        const auto physical=stripe(begin,path.ends[i]);
        p.expert_cache_bytes+=stage.slots*physical;
        p.expert_full_bytes+=experts*physical;
        stage.begin=int(a);
        stage.cold_bytes=(experts-stage.slots)*stripe(a,path.ends[i]);
        p.stages.push_back(stage);
        p.device_bytes+=stage.bytes;
        p.slots=std::min(p.slots,stage.slots);
        p.decode_extra_slots=std::min(p.decode_extra_slots,stage.decode_extra_slots);
        a=path.ends[i];
    }
    return true;
}

// Every suffix competes against the actual per-device caps. An aggregate
// deficit cannot tell whether the affected attention layers fit on their GPU.
bool adaptive_layout(qwen::Plan& p,auto place) {
    struct Choice { unsigned half,i8; double risk; };
    static const auto choices=[] {
        std::vector<Choice> all;
        for (unsigned i8=0;i8<=layers/4;++i8)
            for (unsigned half=0;half+i8<=layers/4;++half)
                all.push_back({half,i8,planner::kv_risk(layers/4,half,i8)});
        std::ranges::stable_sort(all,{},&Choice::risk);
        return all;
    }();
    for (const auto& choice:choices) {
        p.kv_half_layers=choice.half;
        p.kv_i8_layers=choice.i8;
        // The tail device can run out of space even when total capacity
        // looks sufficient. Price a protected prefix on the actual cut.
        if (choice.i8 && p.context>kv_prefix) {
            p.kv_prefix8=true;
            // The earliest compressed layers use FP16. Keep the full
            // dense window exact there too before funding derived panels.
            if (choice.half && p.matmul==MatmulMode::flash_iq) {
                p.kv_prefix16=true;
                if (place()) return true;
                p.kv_prefix16=false;
            }
            if (place()) return true;
        }
        p.kv_prefix8=false;
        if (place()) return true;
    }
    return false;
}
} // namespace

void Accelerator::plan(const Container& part,const Host& host,const Limits& limits,qwen::Plan& p,unsigned split,
                       bool wave,const Profile* prior,const DraftPack* draft,qwen::KvFormat format) {
    const unsigned count=unsigned(limits.gpus.size());
    std::vector<DeviceBudget> budgets;
    for (unsigned i=0;i<count;++i) {
        const auto id=limits.gpus[i];
        const auto it=std::ranges::find(host.devices,id,&Device::ordinal);
        if (it==host.devices.end() || std::find(limits.gpus.begin(),limits.gpus.begin()+i,id)!=limits.gpus.begin()+i)
            throw std::invalid_argument("unavailable or duplicate Flash GPU");
        const auto bytes=gpu_budget(*it,limits.caps.empty()?UINT64_MAX:limits.caps.at(i),limits.reserve);
        const auto lanes=it->sm>=86 ? 128u : 64u;
        budgets.push_back({bytes,lanes*std::max(1,it->sms),it->sm});
    }
    // Volta can hold the three-row tape and 72 KiB output tile. Opt in
    // only for a resident Ada -> Volta graph, leaving auto at one proposal.
    const bool mixed_rt=!p.adaptive_mtp && p.mtp==2 && p.graph && p.prefix_cache &&
                        p.codec_policy==CodecPolicy::phase && gpu::has_iq_pairs();
    if (count==2 && budgets[0].sm==89 && (budgets[1].sm==89 || (budgets[1].sm==70 && mixed_rt)))
        p.flash_rt_max_proposals=2;
    if (p.adaptive_mtp) p.mtp=std::min(p.mtp,p.flash_rt_max_proposals);
    if (p.mtp>p.flash_rt_max_proposals)
        throw std::invalid_argument("Flash --mtp 2 requires dual SM89 or resident SM89 + SM70 with --codec-policy phase");
    std::array<Costs,layers> cost{};
    std::uint64_t largest=0;
    for (const auto& t:part.tensors) if (resident(t,p.context)) {
        describe(t);
        cost[owner(t)].weights+=t.bytes;
        if (trunk(t,p.context)) p.host_weights-=t.bytes;
        else p.disk_weights-=t.bytes;
    }
    for (unsigned l=0;l<layers;++l) {
        const auto bank=weights(part,l,false);
        describe(bank.gate);
        describe(bank.up);
        describe(bank.down);
        cost[l].stripe=bank.bytes();
        p.expert_h2d+=(1+p.mtp)*active*bank.bytes();
        largest=std::max(largest,bank.bytes());
    }
    if (draft) {
        p.flash_draft_bytes=DraftLayer(*draft,describe(part.at("output.weight")),p).bytes;
        cost.back().weights+=p.flash_draft_bytes;
        for (unsigned l=0;l<layers;++l) {
            const auto extra=l%4!=3 ? tape_bytes*p.mtp :
                             (p.mtp==2 && p.context>full_context ? index_tail_bytes : 0);
            cost[l].weights+=extra;
            p.flash_draft_bytes+=extra;
        }
        p.workspace+=draft->vocab.size()*sizeof(int)+std::min(p.context,draft_tile)*width*sizeof(float);
        p.workspace+=stack*sizeof(float)*p.mtp;
    }
    const auto pinned=2*std::min<std::uint64_t>(limits.pinned/(2*count),32*MiB);
    if (pinned<2*largest+route_size(1))
        throw std::invalid_argument("Flash needs at least --pinned-mib "+
            std::to_string(((2*largest+route_size(1))*count+MiB-1)/MiB)+" for expert staging");
    p.pinned=p.pinned_peak=pinned*count;
    p.workspace-=(36*(3*channels+inner*128)+12*history_floats(p.context,p.kv_storage()))*sizeof(float);
    p.workspace+=p.pinned;
    if (p.graph) p.workspace+=count*graph_reserve*(1+p.mtp);
    for (;p.window>p.mtp;p.window/=2) {
        if (pinned<2*largest+route_size(p.window)) continue;
        const auto host_tile=p.window*((2*stack+2*width+count*experts)*sizeof(float)+16*90);
        const auto ring=std::uint64_t(count-1)*p.window*stack*sizeof(float);
        const auto room=std::min(host.free_ram,limits.ram);
        const auto used=p.workspace+p.host_weights+host_tile;
        if (used>room) continue;
        p.prefill_buffer_bytes=wave && used+ring<=room ? ring : 0;
        const auto place=[&] { return split_layers(p,budgets,cost,limits,split,prior); };
        if (format==qwen::KvFormat::adaptive) {
            if (!adaptive_layout(p,place)) continue;
            const auto full=2*p.kv_layers*kv_extent(KvStorage::f32,p.context);
            p.per_lane_bytes-=(full-KvBanks(p).offset.back())*sizeof(float);
        } else if (format==qwen::KvFormat::fit || format==qwen::KvFormat::fit_i8) {
            // Each graph cut must fit all experts. Try the least aggressive
            // representation at this window before reducing the batch size.
            const auto attempt=[&](KvStorage storage) {
                p.kv_half_layers=storage==KvStorage::f16 ? p.kv_layers : 0;
                p.kv_prefix8=storage==KvStorage::prefix8;
                p.kv_i8_layers=p.kv_prefix8 ? p.kv_layers : 0;
                return place();
            };
            const bool narrow=format==qwen::KvFormat::fit_i8 &&
                kv_extent(KvStorage::prefix8,p.context)<kv_extent(KvStorage::f16,p.context);
            if (!attempt(KvStorage::f32) && !attempt(KvStorage::f16) &&
                !(narrow && attempt(KvStorage::prefix8))) continue;
            const auto saved=history_floats(p.context)-history_floats(p.context,p.kv_storage());
            p.per_lane_bytes-=p.kv_layers*saved*sizeof(float);
        } else if (!place()) continue;
        if (p.graph) {
            // A persistent engine can warm its bank at load. One-shot
            // runs fill directories during the first prefill, overlapping
            // the compulsory reads with already available expert work.
            if (p.prefix_cache) {
                p.resident=layers;
                // Only the resident expert layout is shared across devices.
                // Triple-row tapes, output panels and ahead stay independent.
                p.flash_packed_experts=p.mtp && p.codec_policy==CodecPolicy::phase && gpu::has_iq_pairs();
                for (const auto& c:cost) p.flash_preload_bytes+=experts*c.stripe;
            }
            p.expert_h2d=0;
        }
        if (p.flash_ahead) {
            // The journal reuses the idle end of the prefill arena. Size
            // against the actual tile, including any reduction during fit.
            const Range front{0,unsigned(p.stages.front().end)};
            const KvBanks banks(p);
            if (!p.flash_packed_experts || p.resident!=layers || p.mtp!=2 ||
                front.end<=preview_layers || DecodeTiming::enabled() ||
                Scratch(p.context,front,3,banks).bytes+preview_bytes(front,p.context)>
                    Scratch(p.context,front,p.window,banks).bytes)
                throw std::invalid_argument("Flash ahead needs a resident two-GPU RT plan, more than 21 front layers "
                                            "and enough free prefill scratch for rollback");
        }
        if (p.codec_policy!=CodecPolicy::baseline) {
            std::uint64_t suggested=0;
            unsigned panels=0,integer_panels=0;
            const bool prepare=p.sgemm && (!phase_policy(p.codec_policy) || p.goal!=Goal::decode);
            for (unsigned i=0;i<count && prepare;++i) {
                auto& stage=p.stages[i];
                const auto spare=budgets[i].bytes-stage.bytes;
                for (const auto& view:retained_panels(part,p,stage,spare)) {
                    const auto bytes=view.bytes();
                    ++panels;
                    integer_panels+=view.q8_digits;
                    suggested+=bytes;
                    if (codec::changes_layout(p.codec_policy)) {
                        stage.bytes+=bytes;
                        p.device_bytes+=bytes;
                        p.projection_cache_bytes+=bytes;
                    }
                }
            }
            const auto formats=integer_panels ? " panels including "+std::to_string(integer_panels)+" Q8 digit panels"
                                               : " FP32 panels";
            p.codec_decision=(p.codec_policy==CodecPolicy::observe ? "recommend " : "retain ")+
                std::to_string(panels)+formats+" ("+std::to_string(suggested)+
                " bytes) after expert placement, "+
                (p.slots==experts ? "all experts resident" :
                 codec::changes_residency(p.codec_policy) ? "reuse-aware eviction" : "baseline eviction");
            if (p.flash_prefill_split)
                p.codec_decision+=", cold cut "+std::to_string(p.flash_prefill_split)+
                                  ", decode cut "+std::to_string(p.stages.front().end);
            if (p.codec_policy==CodecPolicy::phase_fused)
                p.codec_decision+=", experimental FP32 prefill (different reductions and exp)";
        }
        p.workspace+=host_tile+p.prefill_buffer_bytes;
        return;
    }
    if (p.graph) throw std::runtime_error("Flash graph needs permanent slots for all 512 experts per layer");
    throw std::runtime_error("Flash resource budgets cannot fit the requested layers, context and experts");
}

// Distribute the spare host grant across streamed layers only, after
// checkpoint, PLE, transfer ring and workspace placement. A slot is a
// compressed expert, with the layer's own formats and byte sizes.
void Accelerator::place_experts(const Container& part,qwen::Plan& p,std::uint64_t ram,std::uint64_t pinned) {
    std::uint64_t stripe=0;
    for (const auto& stage:p.stages) if (stage.slots<experts)
        for (int i=stage.begin;i<stage.end;++i) stripe+=weights(part,i,false).bytes();
    if (!stripe) return;
    const auto slots=unsigned(std::min<std::uint64_t>(ram/stripe,experts));
    if (!slots) return;
    const auto direct=unsigned(std::min<std::uint64_t>(pinned/stripe,slots));
    for (auto& stage:p.stages) if (stage.slots<experts) {
        stage.host_slots=slots;
        stage.pinned_slots=direct;
        stage.host_cache_bytes=stage.cold_bytes/(experts-stage.slots)*slots;
    }
    p.mapped_weights=direct*stripe;
    p.host_weights+=(slots-direct)*stripe;
    p.disk_weights-=slots*stripe;
    p.pinned+=p.mapped_weights;
    p.pinned_peak=p.pinned;
    p.workspace+=p.mapped_weights;
    p.codec_decision+=", "+std::to_string(slots)+" packed host slots/layer ("+
                      std::to_string(direct)+" direct)";
}

struct Accelerator::Stage {
    const int device;
    const Range range;   // physically allocated, including any mirror
    const Range owned;   // canonical checkpoint and decode coordinates
    const Range prefill; // only selected on a new multi-tile prompt
    const Container& part;
    Workers& workers;
    std::vector<std::unique_ptr<BinaryFile>> files;
    cuda::Buffer arena;
    const KvBanks banks;
    Scratch work;
    const std::size_t prompt_bytes;
    unsigned rows,pages=0;
    TailSpace space{};
    State* s;
    const unsigned context,proposals;
    std::array<gpu::Branch,layers*2+1> branches{};
    std::array<Block,layers> blocks{};
    Matrix head{};
    std::optional<DraftLayer> draft;
    Floats scores;
    std::vector<Pick> selected;
    Worklist worklist;
    std::unique_ptr<HostDispatch> dispatch;
    cuda::UploadTiming upload_timing;
    const std::size_t route_bytes,slab;
    cuda::Pinned staging;
    gpu::Route* routes;
    cuda::Stream stream,copies;
    cuda::Dense dense;
    cuda::Event consumed[2],retired,fork,join;
    cuda::Event filled;
    DecodeTiming timing;
    unsigned timing_first=0;
    const bool record;
    const bool parallel_decode,phased,fused;
    const bool packed_experts,packed_verify,pin_decode;
    const bool iq_prefill;
    const int attention_bytes;
    const bool volta;
    // The second lane occupies the retired end of prefill scratch. Its
    // tensors are never lent out as cache slots (resident graph only).
    struct Peer {
        unsigned capacity=0;
        std::size_t bytes=0;
        DeltaState* delta=nullptr;
        float *history=nullptr,*pools=nullptr,*tails=nullptr,*keys=nullptr,*values=nullptr,*primary=nullptr,*trial=nullptr;
        cuda::GdnUpdate35* tape=nullptr;

        Peer()=default;
        Peer(unsigned n,Range range,unsigned proposals,std::byte* base=nullptr):capacity(n) {
            WorkspaceCursor take{base,bytes};
            take(delta,range.recurrent());
            take(tape,range.recurrent()*proposals);
            take(history,std::size_t(range.full())*2*kv*n);
            if (n>full_context) {
                take(pools,range.full()*pool_rows(n)*index_width);
                take(tails,range.full()*3*index_width);
                if (proposals==2) take(trial,range.full()*3*index_width);
            }
            if (range.end==layers) {
                take(keys,kv*n);
                take(values,kv*n);
                take(primary,stack);
            }
        }
    } peer;
    bool guest=false;

    float* key_plane(unsigned attention) const {
        // The guest is FP32-only and has its own, usually shorter, capacity.
        const auto first=range.begin/4;
        const auto offset=guest ? std::size_t(attention-first)*2*kv*peer.capacity
                                : banks.offset[attention]-banks.offset[first];
        return work.history+offset;
    }

    // Canonical layer spans only. IDs and the PLE ring stay on the host.
    std::size_t local_bytes(unsigned pos) const {
        const auto index=context>full_context ? std::size_t(pos/4+pos%4)*index_width : 0;
        auto history=owned.full()*index;
        for (unsigned i=owned.begin/4;i<owned.end/4;++i) history+=2*kv_extent(banks.format[i],pos);
        const auto rt=draft && pos ? stack+std::size_t(pos-1)*2*kv : 0;
        return owned.recurrent()*offsetof(DeltaState,conv)+(history+rt)*sizeof(float);
    }

    // Keep separate captures by width. Each belongs to a
    // specific layer range and (for the guest) a scratch layout.
    struct Replay {
        std::array<std::optional<cuda::Graph>,3> graphs;
        unsigned key=~0u;
    } decode,verify,verify_three;
    bool preview=false;
    bool triple=false;
    unsigned verify_pos=0;
    float* index_trial=nullptr;
    cuda::GdnUpdate35* tape=nullptr;
    bool pair=false;
    unsigned turn=0;
    std::unordered_map<const Tensor*,Matrix> fixed;
    std::vector<Cache> cache;

    Byte* next() {
        consumed[turn%2].wait();
        return staging.data<Byte>()+route_bytes+(turn%2)*slab;
    }
    void release() { consumed[turn++%2].record(stream); }

    void load(BinaryFile& file,std::uint64_t offset,Byte* dst,std::uint64_t size,Crew group={}) {
        for (std::uint64_t begin=0;begin<size;begin+=slab) {
            const auto bytes=std::min<std::uint64_t>(slab,size-begin);
            auto* tmp=next();
            // Only the main shard has a private cursor for each reader.
            if (group.end && bytes>=4*MiB) {
                const auto count=std::min(4u,group.end-group.begin);
                workers.run([&](unsigned i) {
                    const auto lane=i-group.begin;
                    const auto lo=bytes*lane/count,hi=bytes*(lane+1)/count;
                    files[i]->read(offset+begin+lo,tmp+lo,hi-lo);
                },{group.begin,group.begin+count});
            } else file.read(offset+begin,tmp,bytes);
            upload_timing.measure(bytes,stream,[&]{ upload(dst+begin,tmp,bytes,stream); });
            release();
        }
    }

    Stage(const Container& c,const qwen::Plan& p,const qwen::StageInfo& info,Workers& pool,Crew team,
          const DraftPack* pack,const std::function<bool()>& reclaim):
        device(info.device),
        range(weight_range(p,info)),
        owned{unsigned(info.begin),unsigned(info.end)},
        prefill{range.begin,!info.begin && p.flash_prefill_split ? p.flash_prefill_split : range.end},
        part(c),workers(pool),arena(info.bytes-(p.sgemm?cuda::Dense::bytes:0)-
                                   (info.graph ? graph_reserve*(1+p.mtp) : 0)),
        banks(p),work(p.context,range,p.window,banks,arena.data()),prompt_bytes(work.bytes),rows(p.window),
        s(work.state),context(p.context),proposals(p.mtp),
        scores(p.window*experts*sizeof(float)>(p.pinned-p.mapped_weights)/p.stages.size() ? p.window*experts : 0),
        selected(p.window*active),
        worklist(std::max(p.window*active,experts)),route_bytes(route_size(p.window)),
        slab(((p.pinned-p.mapped_weights)/p.stages.size()-route_bytes)/2),staging(2*slab+route_bytes),
        routes(staging.data<gpu::Route>()),dense(stream,p.sgemm,-1,
            {info.iq_prefill && info.sm==70
                ? MatmulMode::compensated : MatmulMode::strict}),record(info.graph),
        parallel_decode(p.flash_parallel_decode || p.resident==layers),
        phased(phase_policy(p.codec_policy)),fused(p.codec_policy==CodecPolicy::phase_fused),
        packed_experts(p.flash_packed_experts),packed_verify(packed_verification(p)),
        // A fully resident graph lends its upload slab to the cursor and
        // verification rows, even on devices without packed IQ kernels.
        pin_decode(p.graph && p.resident==layers && p.mtp && p.prefix_cache &&
                   route_bytes+2*slab>=256+3*(stack+width)*sizeof(float)),
        iq_prefill(info.iq_prefill && info.sm>=80),
        attention_bytes(p.window>=512 ? gpu::prepare_attention() : 0),
        volta(info.iq_prefill && info.sm==70) {
        if (volta && !gpu::has_volta_mma())
            throw std::runtime_error("Flash Boost on Volta requires a build including SM70");
        if (iq_prefill && !gpu::has_iq_mma())
            throw std::runtime_error("Flash Boost needs SM80+ IQ kernels on the accelerated stage");
        if (p.cpu_gate_slots) {
            dispatch=std::make_unique<HostDispatch>(p.cpu_gate_slots,p.cpu_gate_workers);
            upload_timing.enabled=planner::ExpertRates::automatic();
        }
        for (unsigned i=0;i<pool.size();++i) files.push_back(std::make_unique<BinaryFile>(part.path));
        gpu::Tables tables;
        std::memcpy(tables.iq2s,grid::iq2s.data(),sizeof(tables.iq2s));
        std::memcpy(tables.iq3s,grid::iq3s.data(),sizeof(tables.iq3s));
        std::memcpy(tables.iq3xxs,grid::iq3xxs.data(),sizeof(tables.iq3xxs));
        std::copy_n(grid::iq4,16,tables.iq4);
        for (unsigned k=0;k<64;++k) tables.roots[k]=std::exp2(double(k)/64);
        upload(&s->tables,&tables,sizeof(tables),stream);

        auto* ptr=arena.data<Byte>()+work.bytes;
        if (pack) {
            tape=reinterpret_cast<cuda::GdnUpdate35*>(ptr);
            ptr+=tape_bytes*range.recurrent()*proposals;
            if (proposals==2 && context>full_context && range.full()) {
                index_trial=reinterpret_cast<float*>(ptr);
                ptr+=range.full()*index_tail_bytes;
            }
        }
        if (pack && range.end==layers) {
            draft.emplace(*pack,describe(part.at("output.weight")),p,reinterpret_cast<std::byte*>(ptr));
            ptr+=draft->bytes;
        }
        std::vector<const Tensor*> tensors;
        for (const auto& t:part.tensors) if (resident(t,p.context) && range.contains(owner(t)))
            tensors.push_back(&t);
        std::ranges::sort(tensors,{},&Tensor::offset);
        // Both RT and the verifier consume this layout. The token map
        // addresses original vocabulary IDs, regardless of the tape depth.
        const bool pack_head=packed_experts && draft && !draft->subhead;
        const bool pack_rank=packed_verify &&
            reinterpret_cast<std::uintptr_t>(ptr)%16==0 &&
            std::ranges::all_of(tensors,[](const Tensor* t) { return t->bytes%16==0; });
        if (packed_verify) gpu::prepare_packed_output();
        for (const auto* t:tensors) {
            auto m=describe(*t,ptr);
            load(*files[0],t->offset,ptr,t->bytes,reclaim ? team : Crew{});
            if (packed_verify && m.code==Code::Q8 && m.cols==inner && m.out==width &&
                (t->name.ends_with(".ssm_out.weight") || t->name.ends_with(".attn_output.weight")) &&
                reinterpret_cast<std::uintptr_t>(ptr)%8==0) {
                cuda::pack_q8_tiles(ptr,inner*width/2048,stream);
                m.code=Code::Q8x4;
            }
            if (pack_head && t->name=="output.weight" && m.code==Code::Q6 && m.cols==width &&
                m.out==vocabulary && reinterpret_cast<std::uintptr_t>(ptr)%4==0) {
                static_assert(vocabulary%8==0 && width==2560);
                if (draft->head_norms && reinterpret_cast<std::uintptr_t>(ptr)%16==0) {
                    gpu::split_head(stream,ptr,vocabulary,draft->head_norms);
                    m.code=Code::Q6Split;
                } else {
                    gpu::pack_head(stream,ptr,vocabulary);
                    m.code=Code::Q6Head;
                }
            }
            if (pack_rank && m.code==Code::BF16 && m.cols==stack && (m.out==rank || m.out==4)) {
                gpu::pack_rank(stream,ptr,m.out);
                m.code=Code::BF16x8;
            }
            fixed.emplace(t,m);
            ptr+=t->bytes;
        }
        cache.reserve(range.end-range.begin);
        for (unsigned i=range.begin;i<range.end;++i) {
            const auto bank=weights(part,i,false);
            cache.emplace_back(bank,ptr,info.slots,p.codec_policy);
            ptr+=info.slots*bank.bytes();
            if (info.host_slots)
                cache.back().host=std::make_unique<Cache::HostBank>(info.host_slots,info.pinned_slots,bank.bytes());
            if (p.resident==layers) {
                auto& layer=cache.back();
                if (reclaim && team.begin && reclaim()) team={};
                prepare_directory(i,layer,unsigned(slab/bank.bytes()),team,experts);
                const auto& m=layer.maps;
                if (packed_experts && layer.permanent==experts && m.gate.code==m.up.code) {
                    layer.striped=gpu::stripe_experts(stream,m.gate.code,layer.base,bank.bytes());
                    const bool raw_xs=iq_prefill && m.gate.code==Code::IQ4_XS;
                    if ((layer.striped || raw_xs) && m.down.code==Code::IQ4_NL) {
                        const auto offset=m.gate.stride*m.gate.out+m.up.stride*m.up.out;
                        gpu::stripe_down(stream,layer.base+offset,bank.bytes());
                        layer.down_packet=true;
                    }
                }
            }
            load_progress::layers(device,range.begin,range.end,i+1-range.begin);
        }
        if (p.projection_cache_bytes) {
            const auto bytes=info.bytes-cuda::Dense::bytes-(record ? graph_reserve*(1+p.mtp) : 0);
            const auto free=bytes-std::size_t(ptr-arena.data<Byte>());
            for (const auto& view:retained_panels(part,p,info,free)) {
                auto& m=fixed.at(view.tensor);
                if (view.q8_digits) {
                    if (m.code==Code::Q8x4 && reinterpret_cast<std::uintptr_t>(ptr)%16==0) {
                        dense.retain_q8_digits(m.weights,ptr,m.cols,m.out);
                        blocks[view.layer].fixed_out=ptr;
                    }
                } else {
                    auto* panel=reinterpret_cast<float*>(ptr);
                    if (const auto enc=dense_format(m.code))
                        dense.retain(*enc,m.weights,panel,m.cols,m.out,stream);
                    else if (!gpu::expand_panel(stream,&s->tables,m,0,m.out,panel))
                        throw std::logic_error("unsupported retained Flash panel");
                    m.retained=panel;
                }
                ptr+=view.bytes();
            }
        }
        init();
        if (draft) {
            auto& d=*draft;
            BinaryFile dense_file(pack->dense.path),expert_file(pack->experts.path);
            load(dense_file,0,d.dense,d.dense_bytes);
            load(expert_file,0,d.bank,d.expert_bytes);
            auto** dir=reinterpret_cast<const Byte**>(next());
            for (unsigned i=0;i<experts;++i) dir[i]=d.bank+i*pack->experts.stride;
            upload(d.directory,dir,experts*sizeof(Byte*),stream);
            release();
            if (d.vocab) {
                upload(d.vocab,pack->vocab.data(),pack->vocab.size()*sizeof(int),stream);
                if (d.subhead) gpu::draft_head(stream,head,d.vocab,d.head.out,d.subhead);
            } else d.head=head;
        }
        // Grow both loans backwards. A shorter follow-up can use part of
        // the prefill scratch without losing the addresses of earlier loans.
        auto size=[&](unsigned i){return cache[i].routed.bytes();};
        space=info.kv_loan_slots ? kv_space(range,context,p.kv_storage(),size)
                                 : TailSpace(0,context,0,range.end-range.begin,size);
        for (unsigned j=0;j<info.kv_loan_slots;++j) {
            for (unsigned g=0;g<space.planes;++g) {
                auto* row=reinterpret_cast<Byte*>(work.history)+space.offset(j,g);
                for (unsigned i=g;i<cache.size();i+=space.planes) {
                    cache[i].tails.push_back(row);
                    row+=cache[i].routed.bytes();
                }
            }
        }
        for (unsigned j=1;j<=info.decode_extra_slots;++j) {
            auto* row=arena.data<Byte>()+prompt_bytes-j*space.stripe;
            for (auto& bank:cache) {
                bank.scratch.push_back(row);
                row+=bank.routed.bytes();
            }
        }
        stream.wait();
        if (dispatch) dispatch->calibrate(upload_timing.finish());
    }

    ~Stage() {
        cudaSetDevice(device);
        cudaStreamSynchronize(stream);
        cudaStreamSynchronize(copies);
    }

    void activate() const { check(cudaSetDevice(device)); }

    void bind_peer() {
        work.delta=peer.delta;
        work.history=peer.history;
        work.pools=peer.pools;
        work.tails=peer.tails;
    }

    void select_lane(bool second) {
        pair=triple=false;
        if (guest==second) return;
        if (draft) draft->guide_rows=0;
        guest=second;
        if (guest) bind_peer();
        else work=Scratch(context,range,rows,banks,arena.data());
    }

    Range active_range(unsigned split) const {
        if (!split) return owned;
        return owned.begin ? Range{split,owned.end} : Range{0,split};
    }

    cuda::Graph& replay_graph(unsigned split,unsigned piece) {
        // Guest and owner alternate every wave. Preserve separate captures,
        // and invalidate the guest capture on capacity or row-count changes.
        auto& slot=guest ? decode : triple ? verify_three : pair ? verify : decode;
        const auto shape=(guest ? 4*peer.capacity+unsigned(pair)+unsigned(triple) : 0u)+unsigned(preview && triple);
        const auto key=shape*(layers+1)+split;
        if (slot.key!=key) {
            for (auto& graph:slot.graphs) graph.reset();
            slot.key=key;
        }
        auto& graph=slot.graphs[piece];
        if (!graph) graph.emplace();
        return *graph;
    }

    cuda::GdnUpdate35* journal() const {
        if (guest) return peer.tape;
        return tape;
    }

    float* trial() const { return guest ? peer.trial : index_trial; }

    // Save the front after row zero, before either draft update is committed.
    void preview_copy(bool restore) {
        activate();
        // A surviving guest may still own the end of the prefill arena.
        auto* saved=arena.data<Byte>()+prompt_bytes-peer.bytes-preview_bytes(range,context);
        auto copy=[&](void* live,std::size_t bytes,std::size_t rows=1,std::size_t pitch=0) {
            if (!pitch) pitch=bytes;
            if (restore) check(cudaMemcpy2DAsync(live,pitch,saved,bytes,bytes,rows,cudaMemcpyDeviceToDevice,stream));
            else check(cudaMemcpy2DAsync(saved,bytes,live,pitch,bytes,rows,cudaMemcpyDeviceToDevice,stream));
            saved+=rows*bytes;
        };
        copy(work.delta,offsetof(DeltaState,conv),range.recurrent(),sizeof(DeltaState));
        copy(journal(),2*range.recurrent()*sizeof(cuda::GdnUpdate35));
        if (trial()) {
            copy(work.tails,range.full()*index_tail_bytes);
            copy(trial(),range.full()*index_tail_bytes);
        }
    }

    void prepare(unsigned count,unsigned pos,bool resume=false) {
        if (draft) draft->guide_rows=0;
        pair=count>1;
        triple=count==3;
        verify_pos=pos;
        if (!triple) return;
        // On resumption the earlier front has already written provisional
        // keys. Only a new step starts by copying the committed pool tail.
        if (!resume && range.full() && trial()) {
            activate();
            check(cudaMemcpyAsync(trial(),work.tails,range.full()*index_tail_bytes,
                                  cudaMemcpyDeviceToDevice,stream));
        }
    }

    void finish(unsigned accepted,unsigned split=0) {
        const auto steps=triple ? 3u : 2u;
        // Restrict this lane's guide to the committed prefix. Its last
        // row produced the current token, including on full rejection.
        if (draft && draft->guide_rows) draft->guide_rows=1+accepted;
        pair=triple=false;
        const auto live=active_range(split);
        if (steps==3 && trial() && live.full()) {
            // At most three new raw keys, each accepted prefix can finish
            // one 4-token pool. Retain only the new unpooled suffix.
            const unsigned count=1+accepted,remain=(verify_pos+count)%4;
            const auto copy=std::min(count,remain);
            if (copy) {
                activate();
                const auto local=live.begin/4-range.begin/4;
                check(cudaMemcpy2DAsync(work.tails+(3*local+remain-copy)*index_width,index_tail_bytes,
                                        trial()+(3*local+count-copy)*index_width,index_tail_bytes,
                                        copy*index_width*sizeof(float),live.full(),cudaMemcpyDeviceToDevice,stream));
            }
        }
        if (!accepted) return;
        activate();
        // Commit the chosen prefix of this request's tape, in order.
        const auto recurrent=range.delta(live.end);
        for (unsigned i=range.delta(live.begin);i<recurrent;i+=8) {
            cuda::GdnPrefix prefix{};
            const auto count=std::min(8u,recurrent-i);
            for (unsigned j=0;j<count;++j) {
                prefix.history[j]=work.delta[i+j].history;
                prefix.accepted[j]=int(accepted);
            }
            cuda::gdn_commit(prefix,journal()+i*(steps-1),1,count,steps,stream);
        }
        check(cudaGetLastError());
    }

    // Preserve the convolution and normalization coefficients after the
    // sequence-dependent fields of each recurrent layer.
    void clear_recurrent(unsigned first=0) {
        const auto count=range.recurrent()-first;
        if (count) check(cudaMemset2DAsync(work.delta+first,sizeof(DeltaState),0,
                                           offsetof(DeltaState,conv),count,stream));
    }

    // Each tile retires both queues before the next one can claim KV.
    // A PLE projection only changes scratch shape, never the KV frontier.
    void choose_view(unsigned n,unsigned end=0) {
        const auto next=end ? unsigned(std::min<std::uint64_t>(cache.front().tails.size(),
            space.available(end))) : pages;
        if (rows==n && pages==next) return;
        if (rows!=n) work=Scratch(context,range,n,banks,arena.data());
        if (guest) bind_peer();
        rows=n;
        pages=next;
        const auto loan=unsigned((prompt_bytes-work.bytes)/space.stripe);
        for (auto& bank:cache) bank.resize(pages,loan);
    }

    // Slabs are reusable at transfer completion, independently of the
    // compute fence that protects each group of recycled device slots.
    void transfer(const Cache& layer,std::span<const Miss> batch,Crew team) {
        // One-token misses rarely cover the cost of a stream hand-off.
        auto& queue=rows==1 ? stream : copies;
        const auto bytes=layer.routed.bytes();
        auto* data=staging.data<Byte>()+route_bytes+(turn%2)*slab;
        // A decode miss can occupy three readers even when just one
        // expert is absent. Each projection has a disjoint packed slice.
        const auto& [gate,up,down]=layer.routed;
        const Tensor* maps[]={&gate,&up,&down};
        const std::uint64_t offset[]={0,gate.bytes/experts,(gate.bytes+up.bytes)/experts};
        codec::ExpertSource src[experts];
        unsigned read[experts],reads=0;
        bool staged=false;
        for (unsigned i=0;i<batch.size();++i) {
            auto* scratch=data+i*bytes;
            src[i]=layer.host ? layer.host->acquire(batch[i].id,scratch)
                              : codec::ExpertSource{scratch,nullptr,false,false};
            if (src[i].needs_fill()) read[reads++]=i;
            staged|=!src[i].direct;
        }
        auto send=[&](bool prepared) {
            timing.stage.open(StageTiming::dma,queue);
            codec::send_experts({src,batch.size()},bytes,prepared,
                [&](size_t i){return layer.address(batch[i].slot);},
                [&](Byte* dst,const Byte* p,size_t size){upload(dst,p,size,queue);});
            timing.stage.close(queue);
        };
        if (reads<batch.size()) send(false);
        try {
            timing.stage.prepare();
            if (reads && staged) consumed[turn%2].wait();
            timing.stage.available();
            if (reads) workers.jobs(reads*3,[&](unsigned worker,unsigned job){
                const auto i=read[job/3],part=job%3;
                const auto& t=*maps[part];
                src[i].fill(offset[part],t.bytes/experts,[&](Byte* dst,std::size_t size) {
                    files[worker]->read(t.offset+batch[i].id*size,dst,size);
                });
            },team);
        } catch (...) {
            if (layer.host) for (unsigned j=0;j<reads;++j)
                if (!src[read[j]].hit) layer.host->admission.discard(batch[read[j]].id);
            // Direct hits were queued before the first file read. Keep
            // their host slots alive through the failed batch, too.
            if (reads<batch.size()) queue.wait();
            throw;
        }
        timing.stage.prepared();
        if (reads) send(true);
        // Direct page fills have a distinct destination. Do not wait on
        // or rotate a reusable slab unless this transfer really uses it.
        auto& ready=staged ? consumed[turn++%2] : filled;
        ready.record(queue);
        if (rows>1) {
            timing.stage.open(StageTiming::copy_wait,stream);
            ready.after(stream);
            timing.stage.close(stream);
        }
    }

    void fill(const Cache& layer,std::span<const Miss> batch,Crew team) {
        // During decode, start DMA after the first two missing experts.
        // Read the next pair in parallel and keep just one kernel batch.
        while (!batch.empty()) {
            const auto n=rows==1 ? std::min<std::size_t>(2,batch.size()) : batch.size();
            transfer(layer,batch.first(n),team);
            batch=batch.subspan(n);
        }
    }

    void read(float* dst,const float* src,unsigned n) {
        check(cudaGetLastError());
        check(cudaMemcpyAsync(dst,src,n*sizeof(float),cudaMemcpyDeviceToHost,stream));
        timing.mark(stream,DecodeTiming::d2h);
        timing.wait(stream);
    }

    void put(const std::string& name,float* dst,std::size_t bytes) {
        const auto& t=part.at(name);
        if (t.type!="F32" || t.bytes!=bytes)
            throw std::invalid_argument(t.name+": unexpected Flash vector");
        auto* tmp=next();
        files[0]->read(t.offset,tmp,bytes);
        upload(dst,tmp,bytes,stream);
        release();
    }

    Matrix mat(const std::string& name,int input,int output) const {
        const auto& t=part.at(name+".weight");
        const auto m=fixed.at(&t);
        if (m.cols!=input || m.out!=output)
            throw std::invalid_argument(t.name+": unexpected Flash matrix");
        return m;
    }

    void branch(unsigned slot,const std::string& name,bool last=false) {
        auto& b=branches[slot];
        b.down=mat(name+"_down",stack,rank);
        b.up=mat(name+"_up",rank,stack);
        if (!last) b.inject=mat(name+"_inject",stack,4);
        put(name+"_norm.weight",s->norms[slot],sizeof(s->norms[slot]));
        b.norm=s->norms[slot];
    }

    void init() {
        if (range.recurrent()) check(cudaMemsetAsync(work.delta,0,range.recurrent()*sizeof(DeltaState),stream));
        for (unsigned l=range.begin;l<range.end;++l) {
            const auto p="blk."+std::to_string(l)+".";
            branch(l*2,p+"hc_attn");
            branch(l*2+1,p+"hc_ffn");
            // Resolve shapes and device addresses once. The decode loop
            // only visits contiguous descriptors and live slot metadata.
            auto& b=blocks[l];
            b.router=mat(p+"ffn_gate_inp",width,experts);
            b.gain=mat(p+"ffn_gate_inp_shexp",width,1);
            const auto shared=weights(part,l,true);
            b.shared={fixed.at(&shared.gate),fixed.at(&shared.up),fixed.at(&shared.down)};
            if (l%4==3) {
                if (context>full_context) {
                    b.iq=mat(p+"indexer.q_proj",width,4*index_width);
                    b.ik=mat(p+"indexer.k_proj",width,index_width);
                    put(p+"indexer.q_norm.weight",s->iqnorm[l/4],index_width*sizeof(float));
                    put(p+"indexer.k_norm.weight",s->iknorm[l/4],index_width*sizeof(float));
                }
                b.q=mat(p+"attn_q",width,2*inner);
                b.k=mat(p+"attn_k",width,kv);
                b.v=mat(p+"attn_v",width,kv);
                b.out=mat(p+"attn_output",inner,width);
                put(p+"attn_q_norm.weight",s->qnorm[l/4],256*sizeof(float));
                put(p+"attn_k_norm.weight",s->knorm[l/4],256*sizeof(float));
            } else {
                b.qkv=mat(p+"attn_qkv",width,channels);
                b.z=mat(p+"attn_gate",width,inner);
                b.beta=mat(p+"ssm_beta",width,heads);
                b.alpha=mat(p+"ssm_alpha",width,heads);
                b.out=mat(p+"ssm_out",inner,width);
                auto& state=work.delta[range.delta(l)];
                put(p+"ssm_conv1d.weight",state.conv,sizeof(state.conv));
                put(p+"ssm_dt.bias",state.bias,sizeof(state.bias));
                put(p+"ssm_a",state.decay,sizeof(state.decay));
                put(p+"ssm_norm.weight",state.norm,sizeof(state.norm));
            }
        }
        if (range.end==layers) {
            branch(2*layers,"output_hc",true);
            head=mat("output",width,vocabulary);
        }
    }

    void mix(unsigned slot,float* residual,unsigned n,bool last=false,const float* previous=nullptr) {
        // work.qkvz holds three BF16 digits of each input during large Boost tiles.
        static_assert(3*stack<=2*(channels+inner));
        gpu::mix(stream,dense,&s->tables,branches[slot],residual,work.input,work.output,work.qkvz,
                 last ? nullptr : work.inject,work.mixed,n,pair || (parallel_decode && n==1),packed_experts,
                 previous,iq_prefill);
    }

    static std::optional<cuda::Encoding> dense_format(Code code) {
        using E=cuda::Encoding;
        switch (code) {
        case Code::Q6: return E::Q6_K;
        case Code::Q8: return E::Q8_0;
        case Code::Q8x4: return E::Q8x4;
        case Code::BF16: return E::BF16;
        default: return {};
        }
    }

    // Keep the recurrent QKV and Z views interleaved, including when
    // one weight panel is larger than the shared FP32 expansion buffer.
    void project(Matrix m,const float* input,float* out,int n,int pitch=0) {
        if (n>=32 && dense.enabled()) {
            if (m.code==Code::BF16x8 && gpu::project_panel(dense,&s->tables,m,input,out,n,pitch)) return;
            if (const auto type=dense_format(m.code);
                type && dense.multiply(*type,m.weights,input,out,m.cols,m.out,n,pitch,m.retained)) return;
        }
        // Readout and attention inputs have retired their low-rank output.
        // The final attention projection has instead retired the QKV slab.
        float* scratch=nullptr;
        if (triple && packed_experts && n==3) {
            static_assert(vocabulary>=4*width && 3*(channels+inner)>=4*inner);
            if (input==work.mixed && out!=work.output) scratch=work.output;
            if (input==work.input && out==work.output) scratch=work.qkvz;
        }
        gpu::project(stream,&s->tables,m,input,out,n,pitch,pair,scratch);
    }

    bool host_math() const { return packed_host_math(packed_experts); }

    bool local_ple(unsigned n) const {
        return (fused || host_math()) && !owned.begin && prefill.end>=2 && n>=128;
    }

    void panel(Matrix m,const float* input,float* output,int n,int pitch=0) {
        if (n>=128 && dense.enabled() && !dense_format(m.code) &&
            gpu::project_panel(dense,&s->tables,m,input,output,n,pitch)) return;
        project(m,input,output,n,pitch);
    }

    void attend(unsigned layer,unsigned n,unsigned pos,const int* cursor,qwen::Completion& stats) {
        const auto& b=blocks[layer];
        const bool digits=iq_prefill && n>=cuda::Dense::fixed_min_rows && n<=8192;
        // For wide windows keep encoded activations in the expired mixer
        // input, then borrow the retired QKV slab for the output projection.
        static_assert(stack>=width && channels+inner>=inner);
        auto* wide=n>4096 ? work.input : nullptr;
        int encoded=0;
        unsigned group256=0,group32=0;
        static_assert(4*index_width<inner && heads<inner);
        auto linear=[&](Matrix m,float* output,int pitch=0) {
            if (digits && m.out>=inner) {
                // Consecutive projections share their input only if they
                // agree on how many features use the same exponent.
                const int group=m.code==Code::Q6 ? 256 : 32;
                const auto* x=encoded==group ? nullptr : work.mixed;
                const bool done=group==256
                    ? dense.multiply_fixed(cuda::Encoding::Q6_K,m.weights,x,output,m.cols,m.out,n,pitch,wide)
                    : gpu::project_fixed(dense,&s->tables,m,x,output,n,pitch,wide);
                if (done) {
                    ++(group==256 ? group256 : group32);
                    encoded=group;
                    return;
                }
            }
            encoded=0;
            panel(m,work.mixed,output,n,pitch);
        };
        // Verification rows share an input tile and a weight decode.
        // The two-row path keeps the original GGUF projection formats.
        const bool joint=pair && packed_experts;
        const bool full=layer%4==3;
        if (full) {
            const int l=layer/4;
            const auto local=l-range.begin/4;
            const auto capacity=guest ? peer.capacity : context;
            const auto storage=banks.format[l];
            const auto pitch=kv_extent(storage,capacity);
            float* keys=key_plane(l);
            float* values=keys+pitch;
            const bool overlap=joint && capacity>full_context;
            if (capacity>full_context) {
                // During verification the mixer norm is dead until attention.
                // Q/K/V only need the first 4*width floats of output for the
                // activation transpose. Give selection the remaining slab.
                static_assert(5*index_width<=stack && vocabulary>=4*width+3*cuda::qsa_partial_floats);
                auto& queue=overlap ? copies : stream;
                auto* scan=work.output+(overlap ? 4*width : 0);
                auto* iq=overlap ? work.input : work.qkvz;
                auto* ik=iq+n*4*index_width;
                if (overlap) {
                    fork.record(stream);
                    fork.after(queue);
                    gpu::project(queue,&s->tables,b.iq,work.mixed,iq,n,0,true,triple ? scan : nullptr);
                    gpu::project(queue,&s->tables,b.ik,work.mixed,ik,n,0,true,triple ? scan : nullptr);
                } else {
                    linear(b.iq,iq);
                    linear(b.ik,ik);
                }
                cuda::QsaIndex index{iq,ik,s->iqnorm[l],s->iknorm[l],
                    work.pools+local*pool_rows(capacity)*index_width,work.tails+local*3*index_width,
                    work.scores,work.selected,int(capacity)};
                if (triple) index.tail=trial()+local*3*index_width;
                if (pair || (parallel_decode && n==1)) index.partials=scan;
                cuda::qsa_select(index,pos,n,queue,cursor);
                if (triple) check(cudaMemcpyAsync(index.tail,ik,index_tail_bytes,cudaMemcpyDeviceToDevice,queue));
                else if (pair) gpu::preserve_tail(queue,ik,index.tail,pos,cursor);
                if (overlap) join.record(queue);
                timing.mark(stream,DecodeTiming::index);
            }
            static_assert(2*inner+2*kv<=channels+inner);
            const bool staged_kv=cursor || storage!=KvStorage::f32;
            auto* k=staged_kv ? work.qkvz+n*2*inner : keys+kv*pos;
            auto* v=staged_kv ? work.qkvz+n*(2*inner+kv) : values+kv*pos;
            if (!(joint && gpu::attention_inputs(stream,&s->tables,b.q,b.k,b.v,
                       work.mixed,work.qkvz,k,v,n))) {
                linear(b.q,work.qkvz);
                linear(b.k,k);
                linear(b.v,v);
            }
            if (overlap) join.after(stream);
            timing.mark(stream,DecodeTiming::projection);
            gpu::attention(stream,work.qkvz,keys,values,work.selected,work.input,
                           s->qnorm[l],s->knorm[l],pos,n,cursor,
                           pair || (n==1 && parallel_decode) ? work.output : nullptr,packed_verify && triple,attention_bytes,
                           storage,k,v);
            timing.mark(stream,DecodeTiming::attention);
        } else {
            // Project directly into Q16 | K16 | V48 | Z48 and beta48 |
            // alpha48, the layout consumed by the shared GDN kernel.
            if (!(joint && gpu::recurrent_inputs(stream,&s->tables,b.qkv,b.z,b.beta,b.alpha,
                       work.mixed,work.qkvz,work.ba,n))) {
                linear(b.qkv,work.qkvz,channels+inner);
                linear(b.z,work.qkvz+channels,channels+inner);
                linear(b.beta,work.ba,2*heads);
                linear(b.alpha,work.ba+heads,2*heads);
            }
            timing.mark(stream,DecodeTiming::projection);
            auto& state=work.delta[range.delta(layer)];
            cuda::gdn_flash(work.qkvz,work.ba,state.conv,state.decay,state.bias,state.norm,
                            state.history,state.memory,work.input,n,stream,work.gdn,
                            pair ? journal()+range.delta(layer)*(triple ? 2 : 1) : nullptr);
            timing.mark(stream,DecodeTiming::gdn);
        }
        if (!digits || b.out.code!=Code::Q8x4 ||
            !dense.multiply_fixed(cuda::Encoding::Q8x4,b.out.weights,work.input,work.output,
                                  inner,width,n,0,wide ? work.qkvz : nullptr,b.fixed_out))
            project(b.out,work.input,work.output,n);
        else ++group32;
        unsigned paired=0;
        if (volta && n>=128 && pos<stats.prompt_tokens) {
            auto count=[&](const Matrix& m) {
                if (const auto enc=dense_format(m.code))
                    paired+=dense.path(*enc,m.cols,m.out,n,m.retained!=nullptr).layout==cuda::Layout::pair;
            };
            if (full) { count(b.q); count(b.k); count(b.v); }
            else { count(b.qkv); count(b.z); }
            count(b.out);
        }
        note_projections(stats,pos,n,layer,layer+1,group256,group32,paired);
        timing.mark(stream,DecodeTiming::projection);
    }

    // A full bank can eventually stop sending scores to the host during
    // decode. Finish a nearly complete directory during a large prefill.
    // Never populate a directory that depends on temporary scratch.
    // Eager caps speculative copies at 1/32 of the layer. Explicit graph
    // requests need a complete directory and charge all remaining bytes.
    unsigned prepare_directory(unsigned layer,Cache& bank,unsigned stripe,Crew team,unsigned limit=experts/32) {
        if (bank.permanent+bank.borrowed<experts || !bank.directory.empty()) return 0;
        std::array<Pick,experts> missing;
        unsigned n=0;
        for (unsigned e=0;e<experts;++e) {
            if (bank.slots.lookup(e)>=0) continue;
            if (n==limit) return 0;
            missing[n++]={e,1};
        }
        if (n) bank.slots.schedule(worklist,std::span(missing).first(n),stripe,
            [&](auto,auto misses,bool){fill(bank,misses,team);});
        bank.directory.resize(experts);
        for (unsigned e=0;e<experts;++e) bank.directory[e]=bank.address(bank.slots.lookup(e));
        upload(s->directory[layer],bank.directory.data(),sizeof(s->directory[layer]),stream);
        return n;
    }

    unsigned staged(unsigned layer,unsigned n,Crew team,float* router,qwen::Completion& stats) {
        auto& bank=cache[layer-range.begin];
        timing.stage.enter(layer,stats.host_experts);
        timing.wait(retired);
        timing.stage.routed();
        auto route=[&](unsigned begin,unsigned end) {
            for (auto i=begin;i<end;++i) select(router+i*experts,selected.data()+i*active);
        };
        if (n<32) route(0,n);
        else workers.chunks(n,route,team);
        const auto picks=std::span(selected).first(n*active);
        const auto& r=bank.routed;
        size_t reserved=0;
        if ((n>=32 || (n==1 && dispatch)) && !bank.slots.all_fit()) {
            std::array<unsigned,experts> cold{};
            for (auto p:picks)
                if (bank.slots.lookup(p.expert)<0) ++cold[p.expert];
            if (n>=32) {
                stats.host_experts.demand.record(cold,r.bytes());
                if (bank.host) bank.host->admission.begin(cold,n);
            }
            const auto available=(team.end ? team.end : workers.size())-team.begin;
            if (bank.host && dispatch && available>dispatch->threads)
                reserved=dispatch->prepare(*bank.host,cold,picks,worklist.next,work.mixed,
                    staging.data<Byte>()+route_bytes+2*slab,slab-r.bytes(),stats.host_experts,r.bytes(),available);
        }
        const auto& [gate,up,down]=bank.maps;
        unsigned offset=0,needed=0;
        const auto limit=unsigned((slab-reserved)/r.bytes());
        const bool pipeline=bank.host && n>=32 && !bank.slots.all_fit();
        const auto stripe=pipeline ? bank.slots.stripe_width(limit) : limit;
        // Reuse the idle resident-graph events here. A newer record on
        // the same stream also covers the last reader of an older slot.
        cuda::Event* done[]={&fork,&join};
        std::array<unsigned,experts> last{};
        unsigned wave=0,waited=0;
        auto readers=team;
        std::atomic<bool> returned{false};
        auto submit=[&](auto jobs,auto misses,bool retire) {
            // All rows in one group that select this slot can share one decode
            // of each compressed weight. Keep their original rank indices.
            unsigned groups=0,tiles=0,wide=0;
            // Even a short prompt may fill several tiles for a hot expert.
            // Group by actual dispatch size. Each 32-row tile also forms
            // two contiguous 16-row tiles for Down.
            auto join=[&](unsigned end,unsigned span,unsigned& count) {
                if (end<2*span*(count+1)) return false;
                auto* src=routes+offset+end-2*span;
                if (src->slot!=src[span].slot || src->first+int(span*gpu::group_rows)!=src[span].first)
                    return false;
                auto* dst=routes+offset+2*span*count++;
                if (dst!=src)
                    for (unsigned j=0;j<2*span;++j) std::swap(dst[j],src[j]);
                return true;
            };
            for (unsigned i=0;i<jobs.size();) {
                const auto slot=jobs[i].slot;
                auto& route=routes[offset+groups++];
                route={bank.address(slot),int(i),0,{},{}};
                do {
                    const auto p=jobs[i++].pick;
                    route.pick[route.count]=int(p);
                    route.gain[route.count++]=selected[p].weight;
                } while (route.count<gpu::group_rows && i<jobs.size() && jobs[i].slot==slot);
                if (jobs.size()>=gpu::tile_min_picks && route.count==gpu::group_rows && join(groups,1,tiles))
                    join(2*tiles,2,wide);
            }
            upload(work.routes+offset,routes+offset,groups*sizeof(gpu::Route),stream);
            if (pipeline && !misses.empty()) {
                ++wave;
                unsigned prior=0;
                for (auto m:misses) prior=std::max(prior,std::exchange(last[m.slot],wave));
                if (prior>waited) {
                    done[prior%2]->after(copies);
                    waited=prior;
                }
            }
            // The host leader is still joined by split(). Its remaining
            // helpers can already prepare the next batch of file reads.
            if (reserved && returned.load(std::memory_order_acquire)) readers.begin=team.begin+1;
            fill(bank,misses,readers);
            gpu::RouteBatch batch{work.routes+offset,int(groups),int(tiles),int(wide)};
            batch.striped=bank.striped;
            batch.down_packet=bank.down_packet;
            timing.stage.open(StageTiming::gpu,stream);
            gpu::expert(stream,&s->tables,gate,up,down,work.mixed,work.input,work.output,work.routed,
                        int(jobs.size()),batch);
            timing.stage.close(stream);
            if (pipeline && !misses.empty()) done[wave%2]->record(stream);
            else if (retire && n>1) {
                retired.record(stream);
                retired.after(copies);
            }
            offset+=groups;
            needed+=unsigned(misses.size());
        };
        if (reserved) {
            dispatch->split(workers,team,*bank.host,[&](Crew io) {
                readers=io;
                bank.slots.schedule(worklist,picks,stripe,submit,dispatch->bypass.data());
                timing.stage.open(StageTiming::cpu_join,stream);
            },[&](Crew compute) {
                activate();
                timing.stage.compute();
                dispatch->compute(workers,compute,r,picks,files);
                timing.stage.computed();
                returned.store(true,std::memory_order_release);
            });
            timing.stage.close(stream);
            dispatch->finish(work.routed,stream,copies,n==1);
        } else bank.slots.schedule(worklist,picks,stripe,submit);
        if (record) needed+=prepare_directory(layer,bank,stripe,team,experts);
        else if (n>=1024 && dense.enabled()) needed+=prepare_directory(layer,bank,stripe,team);
        timing.stage.leave(stats.host_experts,needed,r.bytes());
        return needed;
    }

    void run(unsigned layer,unsigned n,qwen::Completion& stats,Crew team) {
        const auto& b=blocks[layer];
        auto& bank=cache[layer-range.begin];
        constexpr unsigned direct_rows=4, panel_rows=64;
        const bool direct=(n==1 || pair || (fused && n<=direct_rows)) && !bank.directory.empty();
        const auto& maps=bank.maps;
        const auto supported=[](Code c) {
            return c==Code::IQ2_S || c==Code::IQ3_S || c==Code::IQ3_XXS || c==Code::IQ4_XS;
        };
        const bool compatible=supported(maps.gate.code) && supported(maps.up.code) &&
                              (maps.down.code==Code::IQ4_NL || maps.down.code==Code::Q2);
        const bool match=host_math();
        // Short appends can group on device when the router matches host
        // math. Keep their FP32 experts and the existing IQ audit boundary.
        const bool grouped=!direct && ((match && n>1) || (fused && n>=panel_rows)) &&
                           !bank.directory.empty() && compatible;
        const bool panels=(iq_prefill || volta) && grouped && n>=panel_rows;
        gpu::RouteBatch groups;
        const bool overlap=record && direct;
        if (overlap) {
            // All experts are resident. Reuse the idle copy stream to
            // run the shared FFN beside routing and the selected experts.
            fork.record(stream);
            fork.after(copies);
        }
        // Keep the discrete expert decision on the original FP32 product.
        // Volta's compensated GEMM is reserved for continuous projections.
        if (panels && !volta) panel(b.router,work.mixed,work.output,n);
        else gpu::project(stream,&s->tables,b.router,work.mixed,work.output,n,0,pair,
                          triple && packed_experts ? work.input : nullptr);
        if (direct) {
            const bool paired=overlap && phased && (n==2 || triple) && compatible && maps.gate.code==maps.up.code;
            groups=gpu::route(stream,work.output,work.routes,s->directory[layer],n,paired);
        }

        // The next D2H follows all prior users of the pinned route/slab
        // arena, including cold slots streamed on the copy queue.
        float* router=scores.empty() ? staging.data<float>() : scores.data();
        if (grouped) {
            groups=gpu::group(stream,work.output,work.routes,s->directory[layer],n,
                              work.input+n*active*hidden,match ? s->tables.roots : nullptr);
        } else if (!direct) {
            check(cudaMemcpyAsync(router,work.output,n*experts*sizeof(float),cudaMemcpyDeviceToHost,stream));
            retired.record(stream);
        }
        timing.mark(stream,DecodeTiming::router);

        // Keep both shared projections beyond the routed hidden rows
        // when the streams run concurrently. No extra allocation.
        static_assert((active+2)*hidden<=stack);
        auto& queue=overlap ? copies : stream;
        auto* gate=overlap ? work.input+n*active*hidden : work.input;
        auto* temp=overlap ? gate+n*hidden : work.output;
        gpu::project(queue,&s->tables,b.gain,work.mixed,work.gains,n,0,pair);
        if ((fused || panels) && n>=128 && dense.enabled() && !overlap) {
            // Shared experts see every row, even when the routed ones are sparse.
            panel(b.shared.gate,work.mixed,gate,n);
            panel(b.shared.up,work.mixed,temp,n);
            gpu::swiglu(stream,gate,temp,n*hidden);
            panel(b.shared.down,gate,work.shared,n);
        } else {
            gpu::expert(queue,&s->tables,b.shared.gate,b.shared.up,b.shared.down,
                        work.mixed,gate,temp,work.shared,n,{},pair);
        }
        if (overlap) join.record(queue);
        timing.mark(stream,DecodeTiming::shared);

        if (grouped || direct) {
            ++stats.expert_device_layers;
            groups.striped=bank.striped;
            groups.down_packet=bank.down_packet;
            // The compensated path takes a complete pair. IQ4_XS and Q2_0
            // stay in GGUF order. All other inputs need their resident layout.
            groups.tensor=iq_prefill && panels && (bank.striped || (maps.gate.code==Code::IQ4_XS && maps.up.code==maps.gate.code)) &&
                          (bank.down_packet || maps.down.code==Code::Q2);
            // Volta handles the striped gate pair independently of the down format.
            groups.volta=volta && panels && bank.striped;
            groups.tensor|=groups.volta;
            static const bool audit_iq=std::getenv("AE_FLASH_IQ_AUDIT")!=nullptr;
            if (audit_iq && groups.device && n>=panel_rows)
                std::fprintf(stderr,"ae.flash.iq,%u,%d\n",n,groups.tensor ? 3 : 0);
            gpu::expert(stream,&s->tables,maps.gate,maps.up,maps.down,work.mixed,work.input,work.output,work.routed,
                        n*active,groups,false,overlap);
            if (groups.tensor) {
                stats.prefill_experts.flash_iq+=n;
                if (!groups.volta || bank.down_packet) stats.flash_iq_down_rows+=n;
            }
        } else {
            const auto needed=staged(layer,n,team,router,stats);
            if (needed) ++stats.expert_misses;
            stats.expert_bytes+=needed*bank.routed.bytes();
            if (bank.host) stats.expert_host_hits+=std::exchange(bank.host->hits,0);
        }
        ++stats.expert_layers;
        timing.mark(stream,DecodeTiming::routed);
        if (overlap) join.after(stream);
        gpu::combine(stream,work.routed,work.shared,work.gains,work.residual,work.inject,active,n);
    }

    void compute(unsigned i,unsigned n,unsigned pos,qwen::Completion& stats,Crew team,
                 const int* cursor=nullptr) {
        mix(i*2,work.residual,n);
        timing.mark(stream,DecodeTiming::hc);
        attend(i,n,pos,cursor,stats);
        mix(i*2+1,work.residual,n,false,work.inject);
        timing.mark(stream,DecodeTiming::hc);
        run(i,n,stats,team);
        timing.mark(stream,DecodeTiming::merge);
    }

    // All experts live at stable addresses. Only the residual and cursor
    // change between launches, including after a checkpoint restore.
    unsigned replay(unsigned first,unsigned pos,qwen::Completion& stats,unsigned split) {
        // Partition the existing front graph. All pieces use the same
        // input, cursor and journal, with no intermediate host transfer.
        const bool pieces=preview && triple && !split;
        const unsigned piece=pieces ? unsigned(first>=preview_gate)+unsigned(first>=preview_layers) : 0;
        const auto end=!pieces || piece==2 ? active_range(split).end : piece ? preview_layers : preview_gate;
        if (piece) activate();
        auto& graph=replay_graph(split,piece);
        if (!graph) {
            qwen::Completion captured;
            timing.capturing=true;
            graph.record(stream,[&] {
                for (unsigned i=first;i<end;++i) compute(i,triple ? 3 : pair ? 2 : 1,0,captured,{},&s->cursor);
            });
            timing.capturing=false;
        }
        // This stage retired its previous step before the pinned route
        // buffer is reused. The graph never requests a host route.
        if (!piece) {
            *staging.data<int>()=int(pos);
            upload(&s->cursor,staging.data<int>(),sizeof(int),stream);
        }
        graph.launch(stream);
        timing.mark(stream,DecodeTiming::graph);
        // Short graph tails never enter the fixed path. Charge each launch, not capture.
        note_projections(stats,pos,rows,first,end);
        stats.expert_device_layers+=end-first;
        stats.expert_layers+=end-first;
        return end;
    }
};

Accelerator::Accelerator(const Container& c,const qwen::Plan& p,Workers& pool,const DraftPack* draft)
    : handoff_(p.handoff),stages_(p.stages.size()) {
    require_cuda_host();
    if (load_progress::enabled) for (const auto& stage:p.stages) {
        const auto range=weight_range(p,stage);
        load_progress::layers(stage.device,range.begin,range.end);
    }
    auto load=[&](unsigned i,Crew team,const std::function<bool()>& reclaim={}) {
        const auto& stage=p.stages[i];
        check(cudaSetDevice(stage.device));
        stages_[i]=std::make_unique<Stage>(c,p,stage,pool,team,draft,reclaim);
        std::fill(owners_.begin()+stage.begin,owners_.begin()+stage.end,stages_[i].get());
    };
    // Each stage has its own file handles, pinned slabs and copy queue.
    // The longer primary can take over the secondary's readers as soon
    // as its last transfer retires, without changing the execution split.
    if (p.flash_prefill_split && p.resident==layers && stages_.size()==2 && pool.size()>=2)
        pool.load_pair(load);
    else if (p.flash_prefill_split && pool.size()>=stages_.size()) pool.partition(unsigned(stages_.size()),load);
    else for (unsigned i=0;i<stages_.size();++i) load(i,{});
}
Accelerator::~Accelerator()=default;

void Accelerator::reset() {
    for (auto& device:stages_) {
        auto& a=*device;
        if (a.draft) a.draft->guide_rows=0;
        a.pair=a.triple=false;
        a.activate();
        a.clear_recurrent();
    }
}

std::byte* Accelerator::checkpoint(std::byte* host,unsigned position,CheckpointOp op,unsigned completed,
                             unsigned last_row,CheckpointRows rows) {
    const bool partial=completed<layers;
    if (partial && (completed<2 || completed>=stages_.front()->range.end))
        throw std::logic_error("Flash layer checkpoint must follow PLE and precede the first hand-off");
    const bool local=rows.local_rows!=0;
    if (local && (partial || rows.begin || rows.end!=position || rows.in_place || rows.mirrored ||
                  rows.stage>=0 || !fits_visitor(rows.local_rows,position)))
        throw std::logic_error("Flash visitor lost its checkpoint span");
    std::span devices(stages_);
    if (rows.stage>=0) devices=devices.subspan(rows.stage,1);
    for (auto& device:devices) {
        auto& a=*device;
        a.activate();
        if (op==CheckpointOp::restore) a.pair=a.triple=false;
        if (op==CheckpointOp::restore && a.draft) a.draft->guide_rows=0;
        if (partial && a.range.begin) {
            if (op==CheckpointOp::restore) a.clear_recurrent();
            continue;
        }
        const auto live=partial ? Range{0,completed} : rows.mirrored ? a.prefill : a.owned;
        // Reclaim both K/V and scratch loans before overwriting guest slots.
        if (op==CheckpointOp::restore) a.choose_view(partial ? position : 1,position);
        else if (partial) check(cudaGetLastError());
        // The peer stays bound to the end of the arena across the handoff.
        // Keep the original host span reserved in case the visitor grows.
        auto* end=local ? a.arena.data<std::byte>()+a.prompt_bytes-a.peer.bytes : nullptr;
        auto* cursor=local ? end-a.local_bytes(position) : host;
        // Keep the full host pitch. A growing guest can force the untouched
        // suffix to be saved later without moving any of the earlier rows.
        auto copy=[&](void* data,std::size_t pitch,std::size_t width,unsigned height,
                      std::size_t unit=0,unsigned group=1,KvStorage storage=KvStorage::f32) {
            if (unit && rows.in_place) return; // Committed K/V and complete index groups remain live.
            auto limit=[&](unsigned n) {
                // Packed KV spans have a variable first window. Index groups
                // and the RT cache have their own uniform strides.
                return std::min(width,group ? (n/group)*unit : kv_extent(storage,n)*sizeof(float));
            };
            const auto offset=unit ? limit(rows.begin) : rows.begin ? width : 0;
            const auto bytes=(unit ? limit(rows.end) : width)-offset;
            if (local && width*height>std::size_t(end-cursor))
                throw std::logic_error("Flash checkpoint exceeds its reserved span");
            if (bytes && height) {
                auto* gpu=static_cast<std::byte*>(data)+offset;
                if (op==CheckpointOp::restore)
                    check(cudaMemcpy2DAsync(gpu,pitch,cursor+offset,width,bytes,height,
                                            local ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice,a.stream));
                else
                    check(cudaMemcpy2DAsync(cursor+offset,width,gpu,pitch,bytes,height,
                                            local ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost,a.stream));
            }
            cursor+=width*height;
            host+=width*height;
        };
        // Keep immutable convolution coefficients and unused K/V capacity
        // out of the host copy. An incomplete group needs up to three keys.
        auto& w=a.work;
        constexpr auto row=kv*sizeof(float),key=index_width*sizeof(float);
        const auto pitch=a.guest ? a.peer.capacity : a.context;
        auto transfer_range=[&](Range part) {
            const Range skip{a.range.begin,part.begin};
            copy(w.delta+skip.recurrent(),sizeof(DeltaState),offsetof(DeltaState,conv),part.recurrent());
            // Keep the single 2D copy for every contiguous run of equal pitches.
            for (unsigned i=part.begin/4;i<part.end/4;) {
                const auto storage=a.banks.format[i];
                unsigned next=i+1;
                while (next<part.end/4 && a.banks.format[next]==storage) ++next;
                copy(a.key_plane(i),kv_extent(storage,pitch)*sizeof(float),kv_extent(storage,position)*sizeof(float),
                     2*(next-i),sizeof(float),0,storage);
                i=next;
            }
            if (pitch>full_context) {
                copy(w.pools+skip.full()*pool_rows(pitch)*index_width,pool_rows(pitch)*key,(position/4)*key,part.full(),key,4);
                copy(w.tails+skip.full()*3*index_width,3*key,(position%4)*key,part.full());
            }
        };
        // A reusable mark has three logical segments in layer order.
        // The middle segment can belong to either card at capture time.
        const auto cut=a.range.begin ? a.owned.begin : a.prefill.end;
        if (rows.in_place && live.begin<cut && cut<live.end) {
            transfer_range({live.begin,cut});
            transfer_range({cut,live.end});
        } else transfer_range(live);
        if (partial) {
            constexpr auto stride=stack*sizeof(float);
            copy(w.residual,stride,stride,position);
            // Later layers start at token zero and overwrite their own K/V.
            if (op==CheckpointOp::restore) a.clear_recurrent(live.recurrent());
        } else if (a.draft && position) {
            // Draft cell t binds hidden[t] to token[t+1]. Its successor
            // has not been consumed yet for the last committed hidden row.
            const auto index=op==CheckpointOp::save ? last_row : 0;
            copy(w.residual+index*stack,stack*sizeof(float),stack*sizeof(float),1);
            if (a.guest) {
                copy(a.peer.keys,pitch*row,(position-1)*row,1,row);
                copy(a.peer.values,pitch*row,(position-1)*row,1,row);
            } else copy(a.draft->keys,pitch*row,(position-1)*row,2,row);
        }
    }
    // Each device owns a disjoint span. Publish the checkpoint (or its
    // restored position) only after every participating stream retires.
    for (auto& device:devices) {
        device->activate();
        device->stream.wait();
    }
    if (partial && op==CheckpointOp::restore) stages_.front()->activate();
    return host;
}

bool Accelerator::ple(std::span<const std::uint8_t> packed,unsigned pos,unsigned n,
                      PleProjections& host,float* history,const float* kn,const float* qn,
                      const float* cn,const float* conv) {
    auto& a=*owners_[1];
    // In a one-layer first stage, the next card owns both projections.
    a.activate();
    a.choose_view(n);
    auto& w=a.work;
    auto& stream=a.stream;
    // No new allocation. The packed embedding dies before the nine history
    // rows and three norms borrow the output buffer.
    static_assert(vocabulary>=16*stack);
    static_assert(active*hidden*sizeof(float)>=16*90);
    upload(w.output,packed.data(),packed.size(),stream);
    gpu::expand_ple(stream,&a.s->tables,reinterpret_cast<const Byte*>(w.output),w.mixed,n);
    a.project(a.mat("blk.1.ple_key",width,stack),w.mixed,w.input,n);
    a.project(a.mat("blk.1.ple_value",width,width),w.mixed,w.qkvz,n);
    if (!a.local_ple(n)) {
        // Both projections use the same exact IQ4_NL expansion. Keep the
        // CPU sigmoid and convolution, including their original rounding.
        host.key.resize(n*stack);
        host.value.resize(n*width);
        auto* key=a.pin_decode && a.pair && n<=3 ? a.staging.data<float>()+64 : host.key.data();
        auto* value=key==host.key.data() ? host.value.data() : key+n*stack;
        check(cudaMemcpyAsync(key,w.input,n*stack*sizeof(float),cudaMemcpyDeviceToHost,stream));
        a.read(value,w.qkvz,n*width);
        if (key!=host.key.data()) {
            std::copy_n(key,n*stack,host.key.data());
            std::copy_n(value,n*width,host.value.data());
        }
        return false;
    }
    constexpr auto row=stack*sizeof(float);
    auto* norms=w.output+9*stack;
    upload(w.output,history,9*row,stream);
    upload(norms,kn,row,stream);
    upload(norms+stack,qn,row,stream);
    upload(norms+2*stack,cn,row,stream);
    upload(norms+3*stack,conv,4*row,stream);
    gpu::apply_ple(stream,w.residual,w.input,w.qkvz,w.output,norms,pos,n,
                   a.fused ? nullptr : a.s->tables.roots);
    // Keep the CPU ring authoritative for decode, checkpoints and rejection.
    const auto first=(pos+n)%9;
    const auto* tail=w.input+(n-9)*stack;
    check(cudaMemcpyAsync(history+first*stack,tail,(9-first)*row,cudaMemcpyDeviceToHost,stream));
    if (first) check(cudaMemcpyAsync(history,tail+(9-first)*stack,first*row,cudaMemcpyDeviceToHost,stream));
    a.timing.mark(stream,DecodeTiming::ple);
    return true;
}

void Accelerator::project(const Tensor& t,unsigned n,const float* x,float* y) {
    auto& a=*owners_[owner(t)];
    a.activate();
    a.choose_view(n);
    const auto matrix=a.fixed.at(&t);
    auto& work=a.work;
    upload(work.input,x,n*matrix.cols*sizeof(float),a.stream);
    // PLE keys span all residual streams. The QKV tile is free before
    // attention starts, so ordinary projection outputs need only FFN size.
    static_assert(channels+inner>=stack);
    a.project(matrix,work.input,work.qkvz,n);
    a.read(y,work.qkvz,n*matrix.out);
}

unsigned Accelerator::layer(unsigned stage,unsigned i,unsigned pos,std::span<float> residual,
                            qwen::Completion& stats,Crew team,unsigned split) {
    auto& a=*stages_[stage];
    const auto active=a.active_range(split);
    // After a layer restore the full tile is already resident on this device.
    const unsigned n=residual.empty() ? a.rows : unsigned(residual.size()/stack);
    const bool first=i==active.begin;
    if (first) {
        a.activate();
        a.choose_view(n,pos+n);
    } else if (n!=a.rows) {
        throw std::logic_error("Flash residual row count differs from the active workspace");
    }
    auto& work=a.work;
    // A one-row first prompt has not populated its directories yet.
    // A joining prompt's last tile can be one row. The scheduler may
    // retire only a few layers of that tile before resuming the owner.
    const bool graph_range=(!split && !a.guest) || pos>=stats.prompt_tokens;
    const bool replay=graph_range && (n==1 || a.pair) && i>0 && a.record && !a.cache.back().directory.empty();
    // Keep the tail graph's upload alive until the verification head
    // retires. Its same-stream result copy can reuse the pinned input.
    const bool defer=first && replay && active.end==layers && a.pair && a.pin_decode && !DecodeTiming::wall();
    // At a stage boundary hand off the original FP32 residual. The same
    // host buffer also carries embeddings and the layer-1 PLE gather.
    if (first || (i==1 && !a.local_ple(n))) {
        a.timing_first=i;
        a.timing.begin(a.stream,n,a.pair,pos);
        auto* source=residual.data();
        if (defer) {
            source=a.staging.data<float>()+64;
            std::copy_n(residual.data(),residual.size(),source);
        }
        upload(work.residual,source,residual.size_bytes(),a.stream);
        a.timing.mark(a.stream,DecodeTiming::h2d);
    }
    const auto next=replay ? a.replay(i,pos,stats,split) : i+1;
    if (!replay) a.compute(i,n,pos,stats,team);
    const bool last=next==active.end;
    if (!i && a.local_ple(n)) return next;
    // Reserve the first cache line for the graph cursor. The resident
    // graph never uses the pinned upload slab while handing off a result.
    const bool download=i==0 || (last && next<layers);
    const bool pinned=(a.preview && a.triple && !a.guest && !split) || (a.pin_decode && a.pair && n<=3);
    auto* out=download && pinned ? a.staging.data<float>()+64 : residual.data();
    if (download) {
        check(cudaMemcpyAsync(out,work.residual,residual.size_bytes(),cudaMemcpyDeviceToHost,a.stream));
        a.timing.mark(a.stream,DecodeTiming::d2h);
    }
    if (i==0 || (last && !defer)) {
        check(cudaGetLastError());
        a.timing.wait(a.stream);
        if (out!=residual.data()) std::copy_n(out,residual.size(),residual.data());
        a.timing.finish(a.device,i ? a.timing_first : 0u,next);
    }
    return next;
}

// Keep the original projection plans across different GPU architectures.
bool Accelerator::same_architecture() const {
    auto sm=[](int device) {
        cudaDeviceProp p;
        check(cudaGetDeviceProperties(&p,device));
        return std::pair{p.major,p.minor};
    };
    return sm(stages_.front()->device)==sm(stages_.back()->device);
}

// Only live state moves between replicas. Use the normal cut for
// all checkpoints, even if a paired decode used a smaller front.
void Accelerator::commit_mirror(unsigned position,qwen::Completion& stats,unsigned split,bool to_tail) {
    using Clock=std::chrono::steady_clock;
    const auto start=Clock::now();
    auto& tail=*stages_.back();
    auto& from=to_tail ? *stages_.front() : tail;
    auto& to=to_tail ? tail : *stages_.front();
    const Range shared{split ? split : tail.range.begin,tail.owned.begin};
    const Range src_skip{from.range.begin,shared.begin},dst_skip{to.range.begin,shared.begin};
    auto& src=from.work;
    auto& dst=to.work;
    const auto capacity=from.route_bytes+2*from.slab;
    codec::Handoff copy{{to.device,to.stream},{from.device,from.stream},from.staging.data(),capacity,handoff_};
    for (unsigned j=0;j<shared.recurrent();++j)
        copy.copy_bytes(dst.delta+dst_skip.recurrent()+j,src.delta+src_skip.recurrent()+j,offsetof(DeltaState,conv));
    const auto context=from.guest ? from.peer.capacity : from.context;
    for (unsigned i=shared.begin/4;i<shared.end/4;++i) {
        const auto storage=from.banks.format[i];
        const auto pitch=kv_extent(storage,context),used=kv_extent(storage,position);
        copy(to.key_plane(i),from.key_plane(i),used);
        copy(to.key_plane(i)+pitch,from.key_plane(i)+pitch,used);
    }
    if (context>full_context) for (unsigned j=0;j<shared.full();++j) {
        const auto keys=pool_rows(context)*index_width;
        copy(dst.pools+(dst_skip.full()+j)*keys,src.pools+(src_skip.full()+j)*keys,(position/4)*index_width);
        copy(dst.tails+(dst_skip.full()+j)*3*index_width,src.tails+(src_skip.full()+j)*3*index_width,
             (position%4)*index_width);
    }
    stats.prefill_relay.bytes+=copy.totals.bytes;
    stats.prefill_relay.wire+=copy.totals.wire;
    stats.prefill_relay.copy_ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

void Accelerator::start_pair(unsigned pos,bool three) {
    for (auto& stage:stages_) stage->prepare(three ? 3 : 2,pos);
}

bool Accelerator::can_draw() const {
    // Single-stream resident graphs do not lend retired prefill storage
    // to experts. The front rollback journal lives on a different GPU.
    const auto& a=*stages_.back();
    return a.record && !a.peer.capacity && !a.guest &&
           Scratch(a.context,a.range,1+a.proposals,a.banks).bytes+cuda::draw_bytes<=a.prompt_bytes;
}

void Accelerator::pair_logits(TargetRows& rows,const Sampler& sampler) {
    auto& a=*stages_.back();
    a.activate();
    auto& w=a.work;
    auto* scores=a.draft->scores;
    const auto n=a.triple ? 3u : 2u;
    auto* winners=(a.pin_decode || (can_preview() && a.triple && !a.guest)) && !rows.keep && rows.full.empty() ?
                  a.staging.data<int>()+64 : rows.winners;
    a.timing.begin(a.stream,n,true);
    a.mix(2*layers,w.residual,n,true);
    const bool greedy=rows.full.empty() && !rows.keep && !rows.draw.temperature;
    const auto keep=greedy ? 1u : rows.keep;
    // At K=20 the Q6 uncertainty admits more rows than dense projection
    // can afford. Include one tie witness on the small sampled path.
    if (rows.full.empty() && keep && keep<=5 && a.head.code==Code::Q6Split)
        gpu::screen_head(a.stream,a.head,a.draft->head_norms,w.mixed,scores,n,
                         reinterpret_cast<int*>(w.ba),w.output,w.input,int(keep));
    else a.project(a.head,w.mixed,scores,n);
    a.draft->guide_rows=greedy && a.draft->guided ? n : 0;
    if (!rows.full.empty()) {
        a.timing.mark(a.stream,DecodeTiming::head);
        check(cudaMemcpyAsync(rows.full.data(),scores,n*vocabulary*sizeof(float),cudaMemcpyDeviceToHost,a.stream));
    } else if (rows.keep) {
        const auto* top=cuda::rank_logits(scores,vocabulary,rows.keep,w.input,a.stream,n);
        a.timing.mark(a.stream,DecodeTiming::head);
        auto* dst=a.pin_decode ? a.staging.data<RankedToken>()+32 : rows.candidates.data();
        check(cudaMemcpyAsync(dst,top,n*rows.keep*sizeof(RankedToken),cudaMemcpyDeviceToHost,a.stream));
    } else {
        auto* ids=reinterpret_cast<int*>(w.ba);
        if (rows.draw.temperature) {
            auto rng=sampler.preview();
            auto* space=a.arena.data<Byte>()+a.prompt_bytes-cuda::draw_bytes;
            const auto& d=rows.draw;
            for (unsigned i=0;i<n;++i)
                cuda::sample_logits(scores+i*vocabulary,ids+i,vocabulary,
                                    {d.temperature,d.top_p,d.top_k,Sampler::uniform(rng)},space,a.stream);
        } else cuda::greedy(scores,ids,vocabulary,n,a.stream,w.input);
        a.timing.mark(a.stream,DecodeTiming::head);
        check(cudaMemcpyAsync(winners,ids,n*sizeof(int),cudaMemcpyDeviceToHost,a.stream));
    }
    a.timing.mark(a.stream,DecodeTiming::d2h);
    check(cudaGetLastError());
    a.timing.wait(a.stream);
    if (winners!=rows.winners) std::copy_n(winners,n,rows.winners);
    if (rows.keep && a.pin_decode)
        std::copy_n(a.staging.data<RankedToken>()+32,n*rows.keep,rows.candidates.data());
    a.timing.finish(a.device,layers,layers+1);
}

void Accelerator::finish_pair(unsigned accepted) {
    for (auto& stage:stages_) stage->finish(accepted);
}

bool Accelerator::can_preview() const { return stages_.front()->preview; }

bool Accelerator::fits_survivor() const {
    const auto& a=*stages_.front();
    return a.packed_verify && a.owned.end>preview_layers && !DecodeTiming::enabled() &&
           Scratch(a.context,a.range,3,a.banks).bytes+a.peer.bytes+preview_bytes(a.range,a.context)<=a.prompt_bytes;
}

void Accelerator::set_preview(bool enabled) {
    stages_.front()->preview=enabled;
}

void Accelerator::preview_front(unsigned pos,unsigned rows) {
    auto& a=*stages_.front();
    a.preview_copy(false);
    a.finish(rows-1);
    a.prepare(3,pos+rows);
}

void Accelerator::undo_front(unsigned pos,unsigned rows,unsigned accepted) {
    auto& a=*stages_.front();
    a.preview_copy(true);
    a.prepare(rows,pos,true);
    a.finish(accepted);
}

static unsigned peer_capacity(unsigned context,unsigned rows) {
    const auto floor=context>full_context ? full_context+1 : 1u;
    return std::min(context,(std::max(floor,rows)+1023)/1024*1024);
}

// Reserve for the largest live tile or a verification, whichever
// is wider. The peer's persistent state starts at the other end of the arena.
static std::size_t peer_room(unsigned context,Range range,std::size_t limit,unsigned tile,unsigned proposals,
                             const KvBanks& banks) {
    const auto live=Scratch(context,range,std::max(1+proposals,tile),banks).bytes;
    return limit>live ? limit-live : 0;
}

bool Accelerator::can_pair(const qwen::Plan& p,unsigned capacity,unsigned prefill_rows) {
    if (p.kv_storage()!=KvStorage::f32 || capacity>p.context) return false;
    const auto cap=peer_capacity(p.context,capacity);
    const KvBanks banks(p);
    for (const auto& info:p.stages) {
        const auto range=weight_range(p,info);
        const auto limit=Scratch(p.context,range,p.window,banks).bytes;
        if (Stage::Peer(cap,range,p.mtp).bytes>peer_room(p.context,range,limit,prefill_rows,p.mtp,banks)) return false;
    }
    return true;
}

DuetUsage Accelerator::reserve_peer(unsigned capacity,unsigned prefill_rows,unsigned owner_rows) {
    // Direct run_duet callers can skip the service's can_pair preflight.
    if (stages_.front()->banks.format.back()!=KvStorage::f32)
        throw std::invalid_argument("Flash duet requires FP32 KV");
    DuetUsage use;
    for (unsigned i=0;i<2;++i) {
        auto& a=*stages_[i];
        const auto cap=peer_capacity(a.context,capacity);
        const auto bytes=Stage::Peer(cap,a.range,a.proposals).bytes;
        const auto room=peer_room(a.context,a.range,a.prompt_bytes,std::max(prefill_rows,owner_rows),a.proposals,a.banks);
        // An early guest also borrows the owner's first residual. Keep its
        // original rows beyond both prompt workspaces until the guest emits.
        const auto saved=i ? 0 : std::size_t(owner_rows)*stack*sizeof(float);
        if (capacity>cap || bytes+saved>room)
            throw std::invalid_argument("Flash second request does not fit retired prefill space");
        use.capacity=cap;
        use.state_bytes[i]=bytes;
        use.free_scratch[i]=room;
    }
    for (unsigned i=0;i<2;++i) {
        auto& a=*stages_[i];
        a.peer=Stage::Peer(use.capacity,a.range,a.proposals,a.arena.data<std::byte>()+a.prompt_bytes-use.state_bytes[i]);
    }
    return use;
}

bool Accelerator::fits_visitor(unsigned rows,unsigned position) const {
    for (const auto& stage:stages_) {
        const auto& a=*stage;
        const auto room=peer_room(a.context,a.range,a.prompt_bytes,rows,a.proposals,a.banks);
        if (a.peer.bytes>room) return false;
        // A lone guest is promoted into the primary lane and releases its peer.
        if (position && (a.guest || !a.peer.capacity || a.local_bytes(position)>room-a.peer.bytes))
            return false;
    }
    return true;
}

// The input slab is dead between layers. Keep just the residual prefix
// that the other lane's prefill or decode step could overwrite.
void Accelerator::interleave_prefill(unsigned stage,unsigned depth,const std::function<void()>& step,
                                    unsigned loan_rows) {
    auto& a=*stages_[stage];
    a.activate();
    const auto rows=a.rows;
    const auto loan=std::max(1+a.proposals,loan_rows);
    const auto end=a.arena.data<std::byte>()+Scratch(a.context,a.range,loan,a.banks).bytes;
    auto* residual=reinterpret_cast<std::byte*>(a.work.residual);
    const auto bytes=std::min(rows*stack*sizeof(float),std::size_t(end-residual));
    // Even a one-row tail can overlap a full tile on the other device.
    // An owner step can overwrite the tail's whole input slab.
    auto* saved=std::max(end,reinterpret_cast<std::byte*>(a.work.input));
    if (saved+bytes>a.arena.data<std::byte>()+a.prompt_bytes-a.peer.bytes) {
        if (loan_rows) throw std::logic_error("Flash prefill lost its reserved residual");
        return;
    }
    check(cudaMemcpyAsync(saved,residual,bytes,cudaMemcpyDeviceToDevice,a.stream));
    a.timing.wait(a.stream);
    a.timing.finish(a.device,a.timing_first,depth);
    step();
    a.activate();
    a.choose_view(rows,rows);
    a.timing_first=depth;
    a.timing.begin(a.stream,rows);
    check(cudaMemcpyAsync(a.work.residual,saved,bytes,cudaMemcpyDeviceToDevice,a.stream));
}

void Accelerator::save_primary(unsigned row) {
    auto& a=*stages_.back();
    if (a.guest) throw std::logic_error("Flash primary hidden row is not active");
    a.activate();
    check(cudaMemcpyAsync(a.peer.primary,a.work.residual+row*stack,stack*sizeof(float),
                          cudaMemcpyDeviceToDevice,a.stream));
}

void Accelerator::select_peer(bool peer,bool restore) {
    for (auto& stage:stages_) {
        auto& a=*stage;
        a.activate();
        // Copy only immutable GDN coefficients. Reset initializes the
        // mutable prefix on the same stream before the guest's first layer.
        if (peer && a.range.recurrent()) check(cudaMemcpy2DAsync(
            a.peer.delta->conv,sizeof(DeltaState),a.work.delta->conv,sizeof(DeltaState),
            sizeof(DeltaState)-offsetof(DeltaState,conv),a.range.recurrent(),cudaMemcpyDeviceToDevice,a.stream));
        a.select_lane(peer);
        if (!peer) {
            // Only the live prefix's last residual is shared scratch. Its
            // GDN, K/V, draft cache and PLE have independent storage.
            if (restore && a.peer.primary)
                check(cudaMemcpyAsync(a.work.residual,a.peer.primary,stack*sizeof(float),
                                      cudaMemcpyDeviceToDevice,a.stream));
            // All auxiliary work joins this stream. Fence both devices
            // before returning either end of the loan to prefill.
            a.retired.record(a.stream);
        }
    }
    if (!peer) for (auto& stage:stages_) {
        stage->retired.wait();
        stage->peer={};
    }
}

void Accelerator::select_lane(unsigned stage,bool peer,unsigned rows,unsigned pos,bool resume) {
    stages_[stage]->select_lane(peer);
    stages_[stage]->prepare(rows,pos,resume);
}

void Accelerator::finish_lane(unsigned stage,unsigned accepted,unsigned split) {
    stages_[stage]->finish(accepted,split);
}

DraftPick Accelerator::draft(unsigned pos,unsigned row,std::span<const float> embeddings,DraftStep step) {
    const bool repair=step==DraftStep::repair;
    const bool propose=step!=DraftStep::consume && !repair;
    auto& a=*stages_.back();
    a.activate();
    auto& d=*a.draft;
    auto& w=a.work;
    const auto n=unsigned(embeddings.size()/width);
    const cudaStream_t stream=a.stream;
    const auto* tables=&a.s->tables;
    const bool follow=step==DraftStep::follow || step==DraftStep::shadow;
    const auto* hidden=follow ? d.residual : w.residual+row*stack;
    // Repair writes at most two rows in the RT prefill tile. Keep row
    // zero live for a shadow continuation across the target commit.
    auto* residual=d.residual+(repair && can_preview() ? stack : 0);
    // The resident tail can lend the end of its pinned decode block to
    // RT after the three target rows. A repair has no host result.
    const bool staged=a.pin_decode && (propose || repair);
    const float* source=embeddings.data();
    if (staged) {
        auto* slot=a.staging.data<float>()+64+3*stack;
        std::copy_n(source,embeddings.size(),slot);
        source=slot;
    }
    upload(w.mixed,source,embeddings.size_bytes(),stream);
    if (staged && repair) a.filled.record(stream);
    gpu::draft_norm(stream,w.mixed,hidden,d.norm_e,d.norm_h,w.mixed,w.input,n);
    auto input=[&](Matrix m,float* dst) {
        // Ordinary prefill uses a different reduction for two rows. A repair
        // shares the Q8 loads but keeps the single-token 32-lane FMA order.
        if (repair && n==2) gpu::project(stream,tables,m,w.mixed,dst,2,0,true);
        else a.project(m,w.mixed,dst,n);
    };
    input(d.fc_e,w.output);
    if ((propose || repair) && a.packed_verify) gpu::draft_hidden(stream,d.fc_h,w.input,w.output,residual,n);
    else {
        a.project(d.fc_h,w.input,residual,4*n);
        gpu::draft_merge(stream,w.output,residual,residual,n);
    }
    auto mix=[&](gpu::Branch branch,const float* previous=nullptr,bool final=false) {
        gpu::mix(stream,a.dense,tables,branch,residual,w.input,w.output,w.qkvz,
                 final ? nullptr : w.inject,w.mixed,n,true,false,previous);
    };
    mix(d.attention);
    auto* keys=a.guest ? a.peer.keys : d.keys;
    auto* values=a.guest ? a.peer.values : d.values;
    input(d.k,keys+pos*kv);
    input(d.v,values+pos*kv);
    if (propose) a.project(d.q,w.mixed,w.qkvz,1);
    // Proposals use one residual. The rest of the RT prefill tile is idle
    // until the next append, even while a second sequence owns the KV tail.
    const auto spare=(std::min(a.context,draft_tile)-n)*stack;
    const bool lend=propose && a.packed_verify && spare>vocabulary;
    gpu::draft_attention(stream,propose ? w.qkvz : nullptr,keys,values,w.input,
                         d.qnorm,d.knorm,pos,n,d.partials,lend ? d.residual+n*stack : w.output,
                         lend ? spare : a.packed_verify ? vocabulary : 0);
    if (!propose) {
        check(cudaGetLastError());
        // Release the host slot at DMA completion. The next draft or
        // checkpoint reads the repaired K/V on this same stream.
        if (staged) a.filled.wait();
        else a.stream.wait();
        return {};
    }
    a.project(d.o,w.input,w.output,1);
    mix(d.mlp,w.inject);
    a.project(d.router,w.mixed,w.output,1);
    gpu::route(stream,w.output,w.routes,d.directory);
    a.project(d.gain,w.mixed,w.gains,1);
    gpu::expert(stream,tables,d.shared[0],d.shared[1],d.shared[2],w.mixed,w.input,w.output,w.shared,1);
    gpu::expert(stream,tables,d.routed[0],d.routed[1],d.routed[2],w.mixed,w.input,w.output,w.routed,
                active,{w.routes,active});
    gpu::combine(stream,w.routed,w.shared,w.gains,residual,w.inject,active,1);
    mix(d.readout,nullptr,true);
    // Reuse only the target distribution which produced this committed token.
    const bool guided=d.guide_rows && pos==a.verify_pos+d.guide_rows-1+unsigned(follow) &&
                      d.guide(stream,a.head,w.mixed,w.output,d.guide_rows-1);
    if (follow) d.guide_rows=0;
    if (!guided) {
        if (d.vocab && !d.subhead) gpu::indexed_head(stream,a.head,d.vocab,d.head.out,w.mixed,w.output);
        else a.project(d.head,w.mixed,w.output,1);
    }
    // Fetch the bound with the existing token read. A small subhead has
    // no partition maxima and keeps the fixed proposal depth.
    auto* winner=reinterpret_cast<DraftPick*>(w.ba);
    const int count=guided ? a.head.out : d.head.out;
    const bool estimate=(step==DraftStep::estimate || step==DraftStep::shadow) && count>=cuda::greedy_parallel_min;
    gpu::draft_pick(stream,w.output,guided ? nullptr : d.vocab,count,&winner->token,w.input,estimate?&winner->upper:nullptr);
    DraftPick pick;
    check(cudaGetLastError());
    const auto bytes=estimate?sizeof(pick):sizeof(int);
    auto* out=a.pin_decode || (can_preview() && !a.guest) ? a.staging.data<DraftPick>()+32 : &pick;
    check(cudaMemcpyAsync(out,winner,bytes,cudaMemcpyDeviceToHost,stream));
    a.stream.wait();
    if (out!=&pick) std::memcpy(&pick,out,bytes);
    if (pick.token<0) throw std::domain_error("invalid Flash draft score");
    return pick;
}

Floats Accelerator::logits(unsigned n,int* greedy,std::span<RankedToken> ranked) {
    auto& a=*stages_.back();
    if (a.draft) a.draft->guide_rows=0;
    a.activate();
    auto& work=a.work;
    a.timing.begin(a.stream,n);
    a.mix(layers*2,work.residual+(n-1)*stack,1,true);
    gpu::project(a.stream,&a.s->tables,a.head,work.mixed,work.output,1);
    if (greedy || !ranked.empty()) {
        auto* id=reinterpret_cast<int*>(work.ba);
        RankedToken* top=nullptr;
        if (greedy) cuda::greedy(work.output,id,vocabulary,1,a.stream,work.input);
        else top=cuda::rank_logits(work.output,vocabulary,int(ranked.size()),work.input,a.stream);
        a.timing.mark(a.stream,DecodeTiming::head);
        check(cudaGetLastError());
        if (greedy) check(cudaMemcpyAsync(greedy,id,sizeof(int),cudaMemcpyDeviceToHost,a.stream));
        else check(cudaMemcpyAsync(ranked.data(),top,ranked.size_bytes(),cudaMemcpyDeviceToHost,a.stream));
        a.timing.mark(a.stream,DecodeTiming::d2h);
        a.timing.wait(a.stream);
        a.timing.finish(a.device,layers,layers+1);
        if (greedy && *greedy<0) throw std::domain_error(*greedy==-2 ? "invalid logit" : "no unmasked tokens");
        return {};
    }
    a.timing.mark(a.stream,DecodeTiming::head);
    Floats out(vocabulary);
    a.read(out.data(),work.output,vocabulary);
    a.timing.finish(a.device,layers,layers+1);
    return out;
}
} // namespace ae::flash::detail
