#include "device_layout.hpp"
#include "device_draft.hpp"
#include "decode_timing.hpp"
#include "panel_plan.hpp"
#include "planner/stage_cost.hpp"
#include "planner/device_caps.hpp"
#include "planner/vram.hpp"

namespace ae::flash::detail {
using namespace layout;

bool Accelerator::owns(const Tensor& t) {
    return t.name!="token_embd.weight" && t.type!="F32" && t.type!="F16" &&
           t.dims.size()<=2;
}

namespace {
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
        const auto base=sum[b].weights-sum[a].weights+scratch+outside_arena(p);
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
    if (count==2) {
        const auto peers=planner::flash_rt_peers(budgets[0].sm,gpu::has_iq_pairs());
        const auto peer=budgets[1].sm;
        const bool fixed=!p.adaptive_mtp && p.mtp==2 && p.graph && p.prefix_cache &&
                         p.codec_policy==CodecPolicy::phase;
        if (peer && (peer==peers.automatic || (fixed && peer==peers.fixed_phase)))
            p.flash_rt_max_proposals=2;
    }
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
            const auto extra=verification_space({l,l+1},p).bytes();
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
    p.workspace+=count*graph_bytes(p);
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
} // namespace ae::flash::detail
