#pragma once
#include "execution/document_marks.hpp"
#include "execution/sweep_space.hpp"
#include "backends/cpu_features.hpp"
#include "execution/qwen_mtp.hpp"
#include "execution/qwen_tap_layout.hpp"
#include "codec/matvec.cuh"
#include "codec/bunny_ops.hpp"
#include "codec/ple.hpp"
#include "core/resources.hpp"
#include "planner/stage_cost.hpp"
#include "planner/device_caps.hpp"
#include "planner/vram.hpp"
#include "execution/qwen_recovery.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <filesystem>

namespace ae::qwen {
inline constexpr unsigned max_window=4096;
inline constexpr size_t row_bytes=8192*sizeof(float);
inline unsigned verify_rows(const Request& req) { return 1+std::max(req.mtp,req.lookup); }

inline bool journal_solo(const Request& req) {
#ifdef AE_SOLO_JOURNAL
    return !req.replay && verify_rows(req)>1;
#else
    return false;
#endif
}

inline unsigned replay_rows(const Request& req) {
    return req.replay || journal_solo(req) ? 1 : verify_rows(req);
}

inline size_t rollback_bytes(const Request& req,const Context& state) {
    if (verify_rows(req)==1) return 0;
    if (journal_solo(req)) return JointTape(state,verify_rows(req),req.batch_verify).bytes;
    return req.batch_verify?std::max(state.recurrent_bytes,JointTape(state,verify_rows(req),true).bytes):state.recurrent_bytes;
}

// An isolated proposal uploads positions, shifted IDs and the new input ID.
inline constexpr unsigned draft_controls=7;
inline unsigned draft_pairs(const Request& req) {
    return req.mtp==2 && req.window>=draft_controls ? 2u : 0u;
}

// Each lane also owns one live residual outside this queue.
inline unsigned draft_queue(const Request& req) {
    if (req.mtp && req.batch_decode && req.parallel>1) return std::min(req.window,32u);
    return draft_pairs(req);
}

inline unsigned output_rows(const Request& req) {
    if (!req.batch_decode) return verify_rows(req);
    const unsigned target=req.batch_verify?std::min({req.parallel*verify_rows(req),max_joint_rows,req.window}):req.parallel;
    return std::max(target,verify_rows(req));
}

struct StageFootprint {
    uint64_t lane,pool,scratch,work;
};

// Cut selection and materialization must use the same exact byte counts.
// No device memory or weight bindings are needed to price an interval.
inline StageFootprint footprint(const Request& req,Segment seg,int sm,uint64_t draft_weights,KvPacking packing={}) {
    const Context state(req,seg,packing);
    const auto prior=seg.drafts(req)?row_bytes*(1+draft_queue(req)+int(req.prefix_cache)):0;
    const bool pooled=req.kv_pool_tokens!=0;
    auto lane=state.bytes+int(req.prefix_cache)*state.recurrent_bytes;
    if (prior) lane+=Mtp::workspace_bytes(req.context,2,pooled)-Mtp::workspace_bytes(req.context,1,pooled)+prior;
    const auto shared=Context::shared_bytes(req,seg);
    const auto rows=replay_rows(req);
    const auto work=Workspace(req.window,nullptr,output_rows(req),false,sm).bytes+shared+state.scratch_bytes+
        req.parallel*(state.bytes+int(req.prefix_cache)*state.recurrent_bytes)+
        (req.sgemm?cuda::Dense::bytes:0)+rollback_bytes(req,state)+RecoveryTape::bytes(state,rows)+
        (prior?draft_weights+Mtp::workspace_bytes(req.context,req.parallel,pooled)+req.parallel*prior:0);
    return {lane,shared,state.scratch_bytes,work};
}

struct Assignment {
    int device;
    Layout memory;
    bool graph, shared_branch;
    int sm;
    bool interleave=false;
    KvPacking packing{};
};

// A fit policy spends precision only if it removes all expert streaming.
// Exhaust the FP16 option before allowing the shortest possible INT8 suffix.
constexpr KvPacking fit_kv(unsigned layers,unsigned capacity,uint64_t deficit,bool allow_i8) {
    const uint64_t pair=2ull*capacity*sizeof(float);
    const auto half=pair*(kv_words(KvStorage::f32)-kv_words(KvStorage::f16));
    const auto extra=pair*(kv_words(KvStorage::f16)-kv_words(KvStorage::i8));
    if (deficit<=layers*half) return {unsigned((deficit+half-1)/half),0};
    deficit-=layers*half;
    if (!allow_i8 || deficit>layers*extra) return {};
    const auto i8=unsigned((deficit+extra-1)/extra);
    return {layers-i8,i8};
}

// Both policies use the same aligned capacity and physical layer ordering.
// Adaptive can trade more INT8 at the end for a longer FP32 prefix.
constexpr KvPacking residency_kv(KvFormat format,unsigned layers,unsigned capacity,uint64_t deficit,
                                 bool mixed_iq=false) {
    if (format!=KvFormat::adaptive) return fit_kv(layers,capacity,deficit,format==KvFormat::fit_i8);
    const auto choice=planner::choose_kv(layers,capacity,deficit);
    // If even all-INT8 cannot stop IQ streaming, keep the dense prefix exact.
    // One uniform tail pitch lets spare KV pages hold experts between reads.
    if (mixed_iq && deficit && !choice.half && !choice.i8 && capacity>kv_prefix)
        return {0,layers,true};
    return {choice.half,choice.i8,choice.prefix};
}

// A victim can come from any streamed layer. The compute bank has a
// uniform pitch, while each borrowed projection needs only its own maximum.
inline codec::LoanLayout packed_loan_layout(const Model& model,const Layout& mem) {
    unsigned gate=0,up=0,down=0;
    for (int i=mem.resident;i<mem.segment.end;++i) {
        const auto prefix="blk."+std::to_string(i)+".";
        auto bytes=[&](const char* name) { return unsigned(model.find(prefix+name).bytes/256); };
        gate=std::max(gate,bytes("ffn_gate_exps.weight"));
        up=std::max(up,bytes("ffn_up_exps.weight"));
        down=std::max(down,bytes("ffn_down_exps.weight"));
    }
    return {gate,gate+up,gate+up+down};
}

// Price stable workspace loans separately. KV loans expire as history grows.
inline void account_experts(Plan& plan,const Layout& mem) {
    if (mem.mixed) {
        const auto streamed=unsigned(mem.segment.end-mem.resident)*256;
        auto remaining=[&](unsigned slots) {
            return slots<streamed ? mem.host_weights*(streamed-slots)/streamed : uint64_t{0};
        };
        const auto cold=remaining(mem.slots);
        plan.expert_work_bytes+=cold-remaining(mem.slots+mem.work_slots);
        plan.stages.back().cold_bytes=cold;
        plan.expert_full_bytes+=mem.expert_total;
        plan.expert_cache_bytes+=mem.expert_total-cold;
        return;
    }
    const auto full=(mem.segment.end-mem.segment.begin)*layer_bytes;
    const auto fixed=(mem.resident-mem.segment.begin)*layer_bytes;
    const auto cached=std::min(full,fixed+3*expert_bytes*(mem.slots-mem.gate_slots));
    plan.stages.back().cold_bytes=full-cached;
    plan.expert_work_bytes+=std::min(full-cached,3*expert_bytes*mem.work_slots);
    plan.expert_full_bytes+=full;
    plan.expert_cache_bytes+=cached;
}

inline constexpr unsigned duplex_min=4;

// Host control rows stay live until the stage's stream completes.
struct BatchControl {
    std::array<int,max_verify_rows> replies;
    std::array<int,max_joint_rows> tokens,positions;
};

// The memory budget, tap buffers and proposer belong to the same plan.
struct DraftFiles {
    std::filesystem::path cuda,probe,taps;
    bool host_tables=false;
    bool device() const { return !cuda.empty(); }
    bool host() const { return !probe.empty() || !taps.empty(); }
};
DraftFiles draft_files();

// An auto request reserves a draft pair. Reuse four existing verification
// rows only when the resolved stage can also run the third split graph.
inline unsigned planned_mtp(const Request& r,const Assignment& a,const DraftFiles& draft) {
    const auto& m=a.memory;
    const bool third=r.mtp==2 && r.adaptive_mtp && !r.mtp_cost && !r.replay && r.parallel==1 &&
        r.window>=draft_controls+1 && verify_rows(r)>=4 && !draft.host() &&
        a.graph && r.matmul==MatmulMode::guarded && m.mixed && !m.map_bytes &&
        m.segment.begin==0 && m.segment.end==blocks && m.resident==blocks && !m.slots &&
        // Ada also records split proposal graphs without overlapping the shared branch.
        (m.overlap_verify(a.sm,r) || (a.sm==89 && !r.prefill_helper && stream_boost(r.matmul)));
    return r.mtp+unsigned(third);
}

struct ExecutionPlan {
    DraftFiles draft;
    Plan summary{};
    std::vector<Assignment> stages;
    std::vector<Assignment> helpers;
    int reduction_device=-1;
    bool sweep=false;
    uint64_t bridge=0;
};

// Reuse the input upload slab after PLE. Only enlarge it out of bytes
// left over once all compressed weights and DMA buffers are accounted for.
inline void grow_host_slab(Layout& stage,unsigned slots,uint64_t budget) {
    const size_t goal=std::min(4u,slots)*2*MiB;
    if (stage.row_slab>=goal || budget<stage.pinned+goal-stage.row_slab) return;
    stage.pinned+=goal-stage.row_slab;
    stage.row_slab=goal;
}

// One copy of each seeded expert remains available in RAM. Keep both
// sweep banks and any transient CPU slots free on first use.
inline void seed_slots(Layout& mem,const Request& req) {
    const int layers=mem.seed_end()-mem.resident;
    if (layers<=0 || !mem.elastic || mem.preload || mem.disk_weights) return;
    if (mem.adaptive) {
        mem.seed_per_layer=(mem.slots-256*mem.adaptive)/layers;
    } else if ((mem.map_bytes || mem.load_pinned) && req.window>=256 && stream_boost(req.matmul)) {
        const unsigned reserve=mem.gate_slots+(mem.overlap ? 512u : 256u);
        if (mem.slots>reserve) mem.seed_per_layer=std::min(256u,(mem.slots-reserve)/layers);
    }
}

// Prefer a direct input mapping. Without a draft head, a small staging
// tile can also serve the selected rows from ordinary RAM or the shard.
inline std::string elastic_input(Layout& mem,const WeightIndex& index,const Model& model,const Request& req,
                                 int sm,uint64_t cap,uint64_t ram,uint64_t pin,uint64_t table) {
    if (!mem.elastic || mem.mapped_input) return {};
    const bool sparse=sparse_input_boost(req);
    auto place=[&](Layout& bank) {
        if (sparse) if (auto n=index.map_input(bank,req,cap,ram,pin,table)) return n;
        return bank.stage_input(model,req,cap,ram,pin);
    };
    auto extra=place(mem);
    std::string note;
    if (!extra && sparse && !mem.disk_weights && !req.cpu_experts) {
        // A 630 MiB layer no longer needs its RAM mirror once fixed.
        // Try exchanging that mirror for the 515 MiB input table. Keep
        // the existing context sweep, double buffering and PLE allocation.
        const auto floor=std::max(mem.overlap?512u:256u,SweepSpace::slots_for(req.context,req.window));
        if (mem.slots<=floor) return {};
        auto trial=mem;
        trial.promote_experts(1);
        extra=place(trial);
        if (!extra || trial.slots<floor) return {};
        trial.q6x4=trial.q6x4 || sm==70 || sm>=80;
        mem=std::move(trial);
        note=mem.q6x4 ? ", fixed one more Q6x4 layer" : ", fixed one more Q6_K layer";
    }
    if (!extra) return {};
    note+=mem.mapped_input ? ", mapped input" : mem.host_input ? ", RAM input" : ", file input";
    return note+" adds "+std::to_string(extra)+" slots ("+std::to_string(mem.slots)+" total)";
}

// Full mapped backing is optional. When the user grants less pinned RAM,
// fix the smallest complete prefix needed to fit the remaining compressed
// layers. Keep at least 256 reusable slots and charge both map mirrors.
inline std::string map_experts(Layout& mem,const WeightIndex& index,const Request& req,
                               uint64_t cap,uint64_t ram,uint64_t pinned,uint64_t table,
                               bool host_gate=false) {
    const bool pooled=req.kv_pool_tokens && req.codec_policy==CodecPolicy::mapped &&
        req.residency==Residency::automatic && !req.batch_decode && !req.mtp && !req.lookup &&
        !req.prefill_helper && mem.segment.begin==0 && mem.segment.end==blocks;
    if ((req.parallel!=1 && !(pooled && req.matmul==MatmulMode::strict)) ||
        req.window<32 || !stream_math(req.matmul) ||
        req.dispatch==Dispatch::eager) return "unchanged: mapped needs graphs and one strict/guarded/staged lane or strict pooled lanes without drafts";

    const auto ceiling=codec::PullMap::bytes(blocks*256,mem.slots);
    // The backing itself is pinned. DMA can use it in place of both
    // staging stripes, even before the GPU starts managing the directory.
    // The first stage borrows the retired input slab. A streamed tail
    // has no PLE upload of its own, so charge a private slab to its cap.
    const size_t slab=host_gate && !mem.segment.owns(1) ? req.window*sizeof(Tile) : 0;
    // The loader retires before the host directory and runtime slabs are allocated.
    const auto runtime=mem.pinned-6*expert_bytes*mem.upload_slots+slab+ceiling;
    const auto overhead=std::max(runtime,mem.load_pinned+mem.mapped_input);
    const auto budget=std::min(pinned,ram-host_reserve);
    const unsigned depth=mem.segment.end-mem.resident;
    auto layers=budget>overhead ? std::min<uint64_t>(depth,(budget-overhead)/layer_bytes) : 0;
    // A long initial read visits almost every expert. Spend the surplus
    // slots on permanent panels, keeping two upload banks and map space.
    const bool adaptive=req.codec_policy==CodecPolicy::adaptive;
    // Every fixed layer also frees its host mirror. If that buys the entire
    // sparse embedding table, reserve the smallest such prefix while leaving
    // both DMA panels intact. Earlier stages have already spent their RAM.
    if (adaptive && req.goal!=Goal::decode && req.ple_source!=PleSource::file &&
        mem.segment.end==blocks && req.window>=512 && ram>table+host_reserve+overhead) {
        const auto mapped=std::min(layers,(ram-table-host_reserve-overhead)/layer_bytes);
        if (mem.slots>=(depth-mapped)*256+513) layers=mapped;
    }
    if (!adaptive && req.goal==Goal::prefill && req.window>=512 && mem.slots>512) {
        const auto panels=std::min(depth,(mem.slots-513)/256);
        layers=std::min<uint64_t>(layers,depth-panels);
    }
    const unsigned fixed=depth-unsigned(layers);
    if (mem.slots<fixed*256+256) return "unchanged: pinned RAM and VRAM cannot cover the expert bank";

    Layout next=mem;
    next.elastic=true;
    next.promote_experts(fixed);
    // Recompute after returning the pageable staging stripes. A map
    // covers every nonresident projection, including a fractional last GiB.
    next.host_weights=layers*layer_bytes;
    next.disk_weights=0;
    if (next.device_total()+ceiling>cap) --next.slots;
    if (next.slots<256) return "unchanged: no room for the mapped directory";
    next.map_bytes=codec::PullMap::bytes(blocks*256,next.slots);
    next.workspace+=next.map_bytes;
    next.pinned-=6*expert_bytes*next.upload_slots;
    next.upload_slots=0;
    next.pinned+=next.host_weights+next.map_bytes;
    next.overlap=next.slots>=512;
    next.q6x4=fixed!=0;
    // Borrow the tail of the mapped bank. A single panel can overlap
    // this layer's attention and routing with the incoming experts.
    if (adaptive && req.window>=512) next.adaptive=std::min(2u,next.slots/256);
    unsigned extra=0;
    // MTP gathers the selected token rows from this table. Its full
    // vocabulary projection uses the separate, device-resident output.
    if (!adaptive && !req.prefill_helper && depth==blocks && (!req.mtp || sparse_input_boost(req)))
        extra=index.map_input(next,req,cap,ram,pinned,table);
    // Host jobs borrow transient slots from the physical pitch. Count
    // the input table rebate before deciding how many sweep banks fit.
    if (host_gate) {
        next.host_slots=req.cpu_experts;
        next.gate_slots=cpu_decode_slots(req);
        if (next.slots<256+next.gate_slots) return "unchanged: no space for CPU gate slots";
        next.pinned+=slab;
        next.row_slab+=slab;
        if (!pooled) grow_host_slab(next,req.cpu_experts,budget);
        next.overlap=next.slots>=512+next.gate_slots;
    }
    mem=std::move(next);
    return std::to_string(fixed)+" fixed Q6x4 layers, "+
           (mem.adaptive ? std::to_string(mem.adaptive)+" temporary Q6x4, " : "")+std::to_string(mem.slots)+
           " Q6_K GPU lookup slots, "+std::to_string(mem.host_weights)+" mapped expert bytes"+
           (pooled ? ", shared KV tail" : "")+
           (extra ? ", mapped input adds "+std::to_string(extra)+" slots" : "");
}

// Only one cold prompt borrows the replica at a time. Its KV is contiguous.
// Page leases, prefix snapshots, speculative recovery and sampling all live
// on the primary, independent of the number of clients sharing it.
inline Request helper_request(const Request& req) {
    Request head;
    head.window=req.window;
    head.context=req.context;
    head.compact=req.compact;
    head.sgemm=req.sgemm;
    head.matmul=req.matmul;
    head.fast_attention=req.fast_attention;
    head.boost_prefix=req.boost_prefix;
    head.serial_attention=req.serial_attention;
    head.split=req.split;
    head.prefill_cuts=req.prefill_cuts;
    head.projection_cache=req.projection_cache;
    head.codec_policy=req.codec_policy;
    head.handoff=req.handoff;
    head.goal=req.goal;
    return head;
}

// A cold prompt walks the replicas in device order, then finishes on
// the primary. The primary still owns every layer for interactive decode.
inline void add_helpers(ExecutionPlan& result,const Model& model,const WeightIndex& index,
                        std::span<const Device* const> devices,const Limits& limits,
                        uint64_t host,const Request& req,const auto& effort) {
    auto& p=result.summary;
    if (p.resident!=blocks) throw std::runtime_error("prefill helper needs a fully resident primary");
    const unsigned count=unsigned(devices.size());
    auto budget=[&](unsigned i) { return gpu_budget(*devices[i],limits.caps[i],limits.reserve); };
    for (unsigned i=1;i<count;++i) {
        // Volta can replay the primary's FP32 prefix, but not its mixed panels.
        unsigned end=blocks;
        if (devices[i]->sm==70) {
            if (req.matmul==MatmulMode::tail3) end=prefill_schedule(req).half_start;
            if (req.matmul==MatmulMode::staged) end=prefill_schedule(req).expert_start;
        }
        p.helper_limits.push_back(end);
    }
    auto route=planner::partition(blocks,count,1,[&](unsigned stage,unsigned a,unsigned b)
          ->std::optional<planner::StageCost> {
        if (b<2 || (stage==0 && req.split && b!=req.split)) return {};
        if (stage<req.prefill_cuts.size() && b!=req.prefill_cuts[stage]) return {};
        const unsigned i=(stage+1)%count;
        const Segment segment{int(a),int(b)};
        if (i && b>p.helper_limits[stage]) return {};
        if (i && index.size(segment,req)+footprint(req,segment,devices[i]->sm,0).work>budget(i)) return {};
        // All weights needed by the last stage are already on the primary.
        return planner::StageCost{0.,effort(segment,*devices[i])};
    });
    if (route.ends.empty()) throw std::runtime_error("no resident prefill prefix in selected GPU order");

    if (req.codec_policy==CodecPolicy::phase && req.window==4096 &&
        req.sgemm && req.matmul==MatmulMode::strict && devices.front()->sm==89) {
        p.helper_floor=1024;
        p.codec_decision+=", adaptive relay tiles 1024..4096";
        if (std::ranges::any_of(devices,[](auto* gpu){ return gpu->sm==70; }))
            p.codec_decision+=", Volta reduction replay, remainder on primary";
    }
    int begin=0;
    for (unsigned i=1;i<count;++i) {
        const auto cap=budget(i);
        const auto& d=*devices[i];
        const Segment seg{begin,int(route.ends[i-1])};
        const auto shape=footprint(req,seg,d.sm,0);
        auto mem=index.layout(cap,host-p.pinned,limits.pinned-p.pinned,shape.work,req,seg);
        mem.q6x4=d.sm>=80 || (d.sm==70 && req.codec_policy==CodecPolicy::phase);
        if (req.projection_cache && req.window>=32) {
            mem.retain_projections(model,std::min(cap-mem.device_total(),req.projection_cache),req,d.sm);
        }
        const StageInfo info{d.ordinal,seg.begin,seg.end,mem.device_total(),0,false};
        if (i==1) p.prefill_helper=info;
        else p.extra_helpers.push_back(info);
        p.device_bytes+=mem.device_total();
        p.workspace+=shape.work;
        p.attention_scratch_bytes+=shape.scratch;
        p.projection_cache_bytes+=mem.projection_bytes;
        p.pinned_peak=std::max(p.pinned_peak,p.pinned+std::max(mem.load_pinned,mem.pinned));
        p.pinned+=mem.pinned;
        result.helpers.push_back({d.ordinal,std::move(mem),false,false,d.sm});
        begin=seg.end;
    }
}

inline constexpr unsigned max_stages=planner::max_qwen_stages;
using StageCuts=std::array<int,max_stages+1>;

// A helper owns a separate prefill route. Its primary keeps all 40 layers.
// Ordinary explicit stages always follow the grant order, including on two GPUs.
inline std::optional<StageCuts> fixed_stages(const Request& req,size_t count) {
    auto valid=[count](const auto& cuts) {
        return count>=2 && count<=max_stages && cuts.size()+1==count && cuts.front()>=2 && cuts.back()<blocks &&
               std::adjacent_find(cuts.begin(),cuts.end(),std::greater_equal<>{})==cuts.end();
    };
    if (req.split && (count!=2 || req.split<2 || req.split>=blocks))
        throw std::runtime_error("--split 2..39 requires two GPUs");
    if (!req.prefill_cuts.empty() && (!req.prefill_helper || req.split || !valid(req.prefill_cuts)))
        throw std::invalid_argument("provide one increasing --prefill-cut 2..39 per helper instead of --split");
    if (!req.stage_cuts.empty()) {
        if (req.prefill_helper || req.split || req.stream_owner)
            throw std::invalid_argument("--stage-cut conflicts with --prefill-helper, --split and --stream-owner");
        if (!valid(req.stage_cuts))
            throw std::invalid_argument("provide one increasing --stage-cut 2..39 per GPU except the last");
        StageCuts cuts{};
        std::copy(req.stage_cuts.begin(),req.stage_cuts.end(),cuts.begin()+1);
        cuts[count]=blocks;
        return cuts;
    }
    if (count==1 || req.prefill_helper) return StageCuts{0,blocks};
    if (req.split) return StageCuts{0,int(req.split),blocks};
    return {};
}

inline ExecutionPlan resolve(const Model& m,const Host& host,const Limits& limits,const Request& req) {
    const auto count=limits.gpus.size();
#ifndef AE_CUBLAS
    if (req.sgemm) throw std::runtime_error("SGEMM needs -DAE_CUBLAS=ON");
#endif
    if (req.fast_attention && (req.matmul!=MatmulMode::guarded ||
        std::any_of(host.devices.begin(),host.devices.end(),[](const auto& gpu){ return gpu.sm<80; })))
        throw std::invalid_argument("--boost-attention fast requires guarded Boost on SM80+ devices");
    if (req.boost_prefix<0 || req.boost_prefix>default_boost_prefix ||
        (req.boost_prefix!=default_boost_prefix && req.matmul!=MatmulMode::guarded))
        throw std::invalid_argument("--boost-prefix requires Qwen4 guarded Boost and 0..16 layers");
    if (req.matmul!=MatmulMode::strict && !req.sgemm)
        throw std::invalid_argument("experimental matrix modes require --sgemm");
    if (count<1 || count>max_stages || host.devices.size()!=count || limits.caps.size()!=count)
        throw std::runtime_error("select one to four available GPUs");
    const auto fixed=fixed_stages(req,count);
    const auto draft=draft_files();
    if ((draft.device() || draft.host()) && (count!=1 || req.parallel!=1 || req.prefill_helper))
        throw std::invalid_argument("DFlash2 needs a single GPU and one lane");
    if (draft.device() && (req.lookup<7 || req.replay))
        throw std::invalid_argument("DFlash2 CUDA needs --lookup 7 without replay");
    if (req.residency==Residency::prefix && count>1)
        throw std::runtime_error("prefix streaming is the single-GPU reference");
    if (req.adaptive_mtp && req.mtp!=2) throw std::runtime_error("adaptive MTP needs a two-draft budget");
    if (req.mtp>4 || req.lookup>=max_verify_rows || verify_rows(req)>req.window)
        throw std::runtime_error("choose mtp 0..4 and lookup 0..30 and leave room for the target row");
    if (req.lookup>8 && !journal_solo(req))
        throw std::runtime_error("lookup above 8 requires AE_SOLO_JOURNAL without --replay-reject");
    if (!req.parallel || req.parallel>8) throw std::runtime_error("parallel must be in 1..8");
    if (req.batch_decode && req.parallel>req.window)
        throw std::runtime_error("--batch-decode needs at least one window row per lane");
    if (req.batch_verify && (!req.batch_decode || req.parallel<2 || req.window<4 ||
                              req.replay || (!req.mtp && !req.lookup)))
        throw std::runtime_error("--batch-verify needs at least two batched lanes, a window >=4 and MTP or lookup, without replay");
    if (!req.prefill_slice || req.prefill_slice>512)
        throw std::runtime_error("prefill-slice must be in 1..512");
    if (req.projection_cache && !req.sgemm)
        throw std::invalid_argument("--projection-cache-mib requires --sgemm");
    if (req.cpu_experts>8) throw std::runtime_error("cpu-experts must be in 0..8");
    if (req.stream_owner && (req.stream_owner>2 || limits.gpus.size()!=2 || req.split || req.prefill_helper))
        throw std::invalid_argument("stream-owner needs two GPU grants and automatic layer cuts");
    if (!req.context || req.context>262144 || !req.window || req.window>max_window)
        throw std::runtime_error("context must be 1..262144 and window 1..4096");
    if (req.kv_format!=KvFormat::f32 && (count!=1 || req.parallel!=1 || req.context<=cuda::qsa_dense_limit ||
                             req.batch_decode || req.kv_pool_tokens || req.prefill_helper))
        throw std::runtime_error("Qwen4 compressed KV requires one GPU, one lane, context >2048 and private non-batched KV");
    if (req.kv_pool_tokens && (req.context<=cuda::qsa_dense_limit || req.parallel<2 ||
        req.kv_pool_tokens%cuda::qsa_page_tokens || req.kv_pool_tokens<req.context ||
        req.kv_pool_tokens>req.parallel*Context::page_capacity(req.context)))
        throw std::invalid_argument("--kv-pool-tokens requires multiple lanes, context >2048 and a multiple of 64 covering one to all lanes");

    std::array<const Device*,max_stages> devices{};
    for (size_t j=0;j<count;++j) {
        devices[j]=host.device(limits.gpus[j]);
        if (!devices[j]) throw std::runtime_error("requested GPU not available");
        if (!supports_matmul_mode(devices[j]->sm,req.matmul))
            throw std::invalid_argument("Pascal (SM60/61) requires --matmul strict; Tensor Core/Boost recipes are unsupported");
    }

    if (req.matmul==MatmulMode::tiled && (count!=1 || devices[0]->sm<80))
        throw std::invalid_argument("tiled is an experimental Qwen4 recipe for a single SM80+ device");
    if (req.prefill_helper) {
        const auto primary=planner::matrix_caps(devices[0]->sm);
        const bool phased=req.window==4096 && req.sgemm &&
                         (req.matmul==MatmulMode::strict || req.matmul==MatmulMode::tail3 ||
                          req.matmul==MatmulMode::staged) &&
                         req.codec_policy==CodecPolicy::phase;
        auto compatible=[&](auto* d) { return primary.accepts_helper(d->sm,phased); };
        if (count<2 || limits.cores<count || req.window<128 ||
            !std::all_of(devices.begin()+1,devices.begin()+count,compatible))
            throw std::invalid_argument("prefill helper needs 2..4 matching SM80+ devices or strict/mixed3-tail/staged phase SGEMM "
                                        "on SM89 with SM70 helpers (window 4096), one CPU core per GPU and window >=128");
    }
    const size_t depth=req.prefill_helper?1:count;

    // Keep the heuristic replaceable. It ranks feasible cuts, has no timing
    // claims, and never changes the user's capacity or precision contract.
    const bool stripe=depth==2 && req.batch_verify && req.adaptive_mtp &&
                      req.parallel>=duplex_min && req.window>=12 && req.dispatch!=Dispatch::eager;
    const auto schedule=prefill_schedule(req);
    const bool mixed=req.prefill_helper && req.window>=1024 &&
                     schedule.half_start>0 && schedule.half_start<blocks;
    // Count only eligible layers. Cold readers and the offline cut proposer
    // share the same prior even if the candidate moves a precision boundary.
    auto work=[&](int end) {
        const int half=mixed ? std::max(0,end-schedule.half_start) : 0;
        const int staged=mixed && schedule.expert_start ? std::max(0,end-schedule.expert_start) : 0;
        return end+0.25*(end/4)-0.25*half-0.10*staged;
    };
    auto effort=[&](Segment seg,const Device& d) {
        // Longer prompts fill a second, shifted attention history for MTP.
        // A middle stage receives and forwards one full residual.
        // Joint decoding adds draft generation and sampling at the tail.
        const double tail=stripe ? 6.0 : seg.drafts(req) && req.sgemm && req.window>=512 ? 2.0 : 0.5;
        const double extra=seg.end==blocks ? tail : seg.begin ? 0.5 : 0.0;
        const double weight=work(seg.end)-work(seg.begin)+extra;
        double scale=d.sm>=80 ? 1.6 : 1.;
        if (req.prefill_helper && d.sm==70) scale=mixed && req.matmul==MatmulMode::tail3 ? 0.60 : 0.68;
        return weight/(std::max(1,d.sms)*scale);
    };
    const auto bridge=2*(count-1)*req.window*row_bytes;
    const uint64_t host_cap=std::min(limits.ram,host.free_ram);
    if (limits.pinned<bridge || host_cap<bridge)
        throw std::runtime_error("inter-device bridge exceeds host or pinned budget");
    const WeightIndex index(m,req.context>cuda::qsa_dense_limit);
    if (index.mixed && (count!=1 || req.parallel!=1 || req.cpu_experts || req.batch_decode ||
                        req.prefill_helper || req.residency!=Residency::automatic ||
                        (req.codec_policy!=CodecPolicy::baseline && req.codec_policy!=CodecPolicy::mapped)))
        throw std::invalid_argument("UD-IQ3_XXS needs one GPU, one lane and the baseline or mapped codec");
    if (index.mixed && req.codec_policy==CodecPolicy::mapped && verify_rows(req)>codec::PullMap::max_rows)
        throw std::invalid_argument("mapped IQ experts require --lookup 0..2 and --mtp 0..2 or auto");
    const auto draft_weights=req.mtp ? Mtp::weight_bytes(m) : 0;
    const auto table=m.find("per_layer_token_embd.weight").bytes;
    auto candidate=[&](StageCuts cuts,bool reverse) {
        ExecutionPlan result;
        result.draft=draft;
        // A cheaper pipeline can start on the smaller GPU. Keep the FP32
        // reduction contract tied to the user's first GPU across those cuts.
        result.reduction_device=limits.gpus.front();
        auto& p=result.summary;
        p.mixed=index.mixed;
        p.variant=index.variant;
        p.graph=true;
        p.window=req.window;
        p.sgemm=req.sgemm;
        p.matmul=req.matmul;
        p.codec_policy=req.codec_policy;
        p.handoff=req.handoff;
        p.goal=req.goal;
        p.parallel=req.parallel;
        p.batch_decode=req.batch_decode;
        p.adaptive_mtp=req.adaptive_mtp;
        p.mtp_cost=req.mtp_cost;
        p.lookup=req.lookup;
        p.prefix_cache=req.prefix_cache;
        p.context=req.context;
        p.kv_pool_tokens=req.kv_pool_tokens;
        const auto physical=Context::physical_capacity(req);
        p.kv_capacity=physical*(req.kv_pool_tokens?1:req.parallel);
        p.ple_h2d=req.compact?sizeof(Tile):sizeof(Expanded);
        p.pinned=result.bridge=bridge;
        double peak=0,total=0;
        uint64_t spare[max_stages]{};
        double penalty=0;
        const auto parked=req.parallel*req.window*row_bytes;
        bool interleave=(req.batch_decode || req.prefill_helper) && req.parallel>1 && req.window>req.prefill_slice;
        auto device_index=[&](size_t i) { return reverse?count-1-i:i; };
        for (size_t i=0;i<depth;++i) {
            const auto j=device_index(i);
            auto& d=*devices[j];
            auto cap=gpu_budget(d,limits.caps[j],limits.reserve);
            if (count==1) {
                p.effective_vram=cap;
                p.effective_ram=host_cap;
            }
            if (draft.device()) {
                if (d.sm<80) throw std::invalid_argument("DFlash2 CUDA requires SM80 or newer");
                if (draft.host_tables) {
                    // Mapped Q8 embeddings and two BF16 pair tables (757.8 MiB).
                    constexpr auto tables=760*MiB;
                    if (tables>limits.pinned-p.pinned || tables>host_cap-p.pinned)
                        throw std::runtime_error("DFlash tables exceed pinned host budget");
                    p.pinned+=tables;
                }
                p.dflash_reserve=(draft.host_tables ? 1344 : 2112)*MiB+
                    TapLayout::device_bytes(std::max<unsigned>(req.window,max_verify_rows));
                if (cap<=p.dflash_reserve) throw std::runtime_error("insufficient GPU budget for DFlash2");
                cap-=p.dflash_reserve;
            }
            Segment seg{cuts[i],cuts[i+1]};
            const auto banks=unsigned(seg.end/4-seg.begin/4);
            const auto format=req.kv_format;
            const bool prefix=format==KvFormat::prefix8;
            KvPacking packing{format==KvFormat::f16?banks:0,(format==KvFormat::i8 || prefix)?banks:0,prefix};
            auto shape=footprint(req,seg,d.sm,draft_weights,packing);
            if (format==KvFormat::fit || format==KvFormat::fit_i8 || format==KvFormat::adaptive) {
                const auto credit=format==KvFormat::adaptive ?
                    index.iq_input_credit(req,host_cap-p.pinned,limits.pinned-p.pinned) : 0;
                const auto full=index.size(seg,req)+shape.work-credit;
                if (full>cap) {
                    packing=residency_kv(format,banks,physical,full-cap,index.mixed);
                    if (packing.half || packing.i8) shape=footprint(req,seg,d.sm,draft_weights,packing);
                }
            }
            p.kv_prefix8=packing.prefix;
            p.kv_layers+=banks;
            p.kv_half_layers+=packing.half;
            p.kv_i8_layers+=packing.i8;
            p.attention_scratch_bytes+=shape.scratch;
            p.per_lane_bytes+=shape.lane;
            p.kv_pool_bytes+=shape.pool;
            auto mem=index.layout(cap,host_cap-p.host_weights-p.pinned,limits.pinned-p.pinned,
                                  shape.work,req,seg);
            bool resident=mem.resident==seg.end;
            if (!resident && (draft.device() || draft.host()))
                throw std::runtime_error("DFlash2 requires resident experts; increase GPU budget or reduce the window");
            const bool streams_here=req.stream_owner==j+1;
            if (req.stream_owner && streams_here!=(mem.resident<seg.end))
                throw std::runtime_error("streamed experts do not fit on the selected GPU grant");
            const bool automatic=req.auto_codec && req.codec_policy==CodecPolicy::baseline;
            if (!mem.mixed && count==1 && (mem.slots || mem.mapped_input)) p.codec_policy=stream_codec(req);
            mem.q6x4=!mem.mixed && resident && !mem.slots &&
                     (d.sm>=80 || (d.sm==70 && (automatic || phase_policy(req.codec_policy))));
            if (mem.mixed) {
                p.codec_decision=resident ? "resident mixed IQ" : mem.map_bytes ?
                    "mixed IQ prefix with GPU pulls" : "mixed IQ prefix with native expert uploads";
                if (mem.mapped_input) p.codec_decision+=", mapped input";
            } else if (p.codec_policy!=CodecPolicy::baseline) {
                if (phase_policy(p.codec_policy)) {
                    if (!p.codec_decision.empty()) p.codec_decision+="; ";
                    // Trial device ordinals can differ from the restored service's.
                    p.codec_decision+="stage "+std::to_string(i)+" "+std::to_string(seg.begin)+".."+
                        std::to_string(seg.end)+": ";
                    if (mem.slots && mapped_policy(req.codec_policy)) {
                        const bool owner=count==1 || (count==2 && req.parallel==1 && req.window>=256 && !p.cpu_gate_slots);
                        const bool gate=owner && req.codec_policy==CodecPolicy::mapped && d.sm>=70 &&
                            req.cpu_experts && req.cpu_experts<=codec::GateTask::capacity &&
                            limits.cores>=4 && cpu::supports_avx2() &&
                            !req.prefill_helper && req.residency==Residency::automatic;
                        if (verify_rows(req)>codec::PullMap::max_rows)
                            p.codec_decision+="unchanged: mapped experts require --lookup 0..2 and --mtp 0..2";
                        else if (req.cpu_experts && !gate && !p.cpu_gate_slots)
                            p.codec_decision+="unchanged: host assistance unavailable";
                        else p.codec_decision+=map_experts(mem,index,req,cap,host_cap-p.host_weights-p.pinned,
                                                          limits.pinned-p.pinned,table,gate);
                        if (gate && mem.map_bytes) {
                            p.cpu_gate_slots=mem.host_slots;
                            p.cpu_gate_workers=limits.cores-(mem.gate_slots?2:1);
                            if (mem.gate_slots) {
                                p.codec_decision+=", host gate/up, "+std::to_string(mem.gate_slots)+
                                                  " transient slots, GPU fallback";
                                if (req.parallel==1) p.codec_decision+=", paired host prefill";
                            } else p.codec_decision+=", paired host prefill only";
                        } else if (req.codec_policy==CodecPolicy::mapped && req.cpu_experts) {
                            p.codec_decision+=", CPU gate off";
                        }
                    } else if (mem.slots) {
                        p.codec_decision+=mem.select_codec(m,req,d.sm,cap,limits.cores);
                        if (count==1 && p.codec_policy==CodecPolicy::elastic) {
                            if (req.cpu_experts && req.parallel==1 && limits.cores>=4 && cpu::supports_avx2() &&
                                mem.host_weights>=layer_bytes && mem.row_slab) {
                                grow_host_slab(mem,req.cpu_experts,std::min(limits.pinned,host_cap-host_reserve-mem.host_weights));
                                p.codec_decision+=", paired host prefill";
                            }
                            p.codec_decision+=elastic_input(mem,index,m,req,d.sm,cap,host_cap,limits.pinned,table);
                        }
                    } else p.codec_decision+=resident ? (mem.q6x4 ? "resident Q6x4" : "resident Q6_K") : "fixed prefix";
                    seed_slots(mem,req);
                    if (mem.seed_per_layer)
                        p.codec_decision+=", "+std::to_string(mem.seed_per_layer)+" seeded slots/layer";
                } else if (depth!=1 || req.prefill_helper) p.codec_decision="unchanged: multi-device placement";
                else if (mem.slots) p.codec_decision=mem.select_codec(m,req,d.sm,cap,limits.cores);
                else p.codec_decision=resident ? "unchanged: all experts resident" : "unchanged: fixed prefix";
            } else if (resident && stream_boost(req.matmul)) {
                if (!p.codec_decision.empty()) p.codec_decision+="; ";
                p.codec_decision+="stage "+std::to_string(i)+(mem.q6x4 ? " resident Q6x4" : " resident Q6_K");
            }
            if (req.batch_decode && !resident) {
                // Only one directory may resolve the raw Q6_K routes.
                const bool elastic=req.codec_policy==CodecPolicy::elastic;
                if (count!=1 || req.parallel<2 || req.matmul!=MatmulMode::strict || req.mtp || req.lookup ||
                    mem.slots<256 || mem.elastic || mem.map_bytes || mem.input_tile ||
                    (!elastic && req.codec_policy!=CodecPolicy::baseline))
                    throw std::runtime_error("streamed --batch-decode needs one GPU, parallel strict Q6_K, "
                                             "baseline or elastic, 256 slots and no MTP or lookup");
                interleave=false;
                p.codec_decision="streamed Q6_K batch, one expert upload per group";
                mem.elastic=elastic;
                if (req.cpu_experts) {
                    if (!elastic || !mem.row_slab || mem.host_weights<layer_bytes || limits.cores<4 || !cpu::supports_avx2())
                        throw std::runtime_error("streamed CPU experts need elastic, one layer in host RAM and four AVX2 cores");
                    mem.host_slots=req.cpu_experts;
                    const auto workers=limits.cores-1;
                    if (mem.upload_slots>=4 && workers>=4)
                        mem.staging_workers=std::min(3u,workers/3);
                    p.cpu_gate_slots=mem.host_slots;
                    p.cpu_upload_workers=mem.staging_workers;
                    p.cpu_gate_workers=workers-mem.staging_workers;
                    p.codec_decision+=", host prefill and paired decode, "+
                                      std::to_string(mem.staging_workers)+" upload workers";
                }
            }
            bool graph=(resident || mem.map_bytes) && req.dispatch!=Dispatch::eager;
            if (req.dispatch==Dispatch::graph && !graph)
                throw std::runtime_error("--graph requires every stage resident");
            const double time=effort(seg,d);
            peak=std::max(peak,time);
            total+=time;
            if (!resident) {
                if (count>2) throw std::runtime_error("multi-stage pipeline needs resident experts");
                const double deficit=double((seg.end-mem.resident)*256-mem.slots)/256;
                penalty+=0.03*deficit+0.15+0.00001*(mem.disk_weights/MiB);
            }
            spare[i]=cap-mem.device_total();
            interleave&=parked<=spare[i];
            // The shared expert reuses the retired K/V projections while
            // the main graph routes and evaluates the selected experts.
            const bool branch=graph && !req.serial_experts &&
                              (d.sm==89 || mem.volta_decode(d.sm) || mem.overlap_verify(d.sm,req) ||
                               mem.volta_stream(d.sm,req.matmul,"AE_VOLTA_STREAM_FORK"));
            p.stages.push_back({d.ordinal,seg.begin,seg.end,mem.device_total()+p.dflash_reserve,mem.slots,graph,branch});
            p.stages.back().sm=d.sm;
            const bool mixed_loans=mem.mixed &&
                packing.storage(banks,0)==packing.storage(banks,banks-1);
            if ((mem.elastic || mixed_loans) && mem.slots && (mem.map_bytes || (req.parallel==1 && !req.cpu_experts)) &&
                req.window>1 && req.residency==Residency::automatic) {
                const auto outputs=output_rows(req);
                if (mixed_loans && mem.map_bytes) mem.packed_loan=packed_loan_layout(m,mem);
                const auto stride=mem.loan_layout().bytes;
                // Pageable IQ has no captured graph. Wider lookup steps return
                // all loans and switch back to the full workspace before use.
                if (req.window>codec::PullMap::max_rows &&
                    (verify_rows(req)<=codec::PullMap::max_rows || (mixed_loans && !mem.map_bytes))) {
                    const auto full=Workspace(req.window,nullptr,outputs,false,d.sm).bytes;
                    const auto small=Workspace::decode_view(req.window,nullptr,outputs,d.sm).bytes;
                    mem.work_slots=unsigned((full-small)/stride);
                }
                // Fit only mixes widths on fully resident stages. A streamed
                // stage has one physical pitch for every loanable plane.
                const SweepSpace space{physical,mem.slots,SweepSpace::plane_count(seg),
                                       kv_words(packing.storage(banks,0)),0,mem.slot_bytes(),stride};
                // Save two to six Down projections per layer in stable workspace.
                // Splitting a full slot needs two extra tags in the existing directory.
                const unsigned split=std::min<unsigned>(mem.work_slots,2*blocks);
                if (mem.gate_slots>=2 && 3*split>=2*blocks &&
                    space.lend(0,mem.work_slots)+2*split<=blocks*256) {
                    mem.work_slots-=split;
                    p.expert_down_slots=mem.down_slots=3*split;
                }
                const auto total=space.lend(0,mem.work_slots);
                mem.mixed_loans=mixed_loans && total;
                if (!total) mem.work_slots=0;
                p.stages.back().kv_loan_slots=total-mem.work_slots;
                p.stages.back().decode_extra_slots=mem.work_slots;
                p.decode_extra_slots+=mem.work_slots;
            }
            account_experts(p,mem);
            result.stages.push_back({d.ordinal,mem,graph,branch,d.sm,false,packing});
            p.resident+=mem.resident-seg.begin;
            p.graph&=graph;
            p.device_bytes+=mem.device_total()+p.dflash_reserve;
            p.projection_cache_bytes+=mem.projection_bytes;
            p.workspace+=mem.workspace;
            if (mem.map_bytes) p.mapped_weights+=mem.host_weights;
            else p.host_weights+=mem.host_weights+mem.host_input;
            p.mapped_embedding+=mem.mapped_input;
            p.file_embedding+=mem.input_backing;
            p.embedding_staging+=mem.input_tile;
            // Locked weights coexist with the loader. The temporary upload
            // buffers retire before this stage allocates runtime slots.
            const auto loading=mem.load_pinned+mem.locked_payload();
            p.pinned_peak=std::max(p.pinned_peak,p.pinned+std::max(loading,mem.pinned));
            p.pinned+=mem.pinned;
            p.expert_h2d+=mem.mixed ? mem.host_weights/32 : (seg.end-mem.resident)*bundle_bytes;
            p.slots+=mem.slots;
            if (mem.elastic) p.elastic_slots+=mem.slots;
            p.preload_layers+=mem.preload;
            p.adaptive_layers+=mem.adaptive;
            p.disk_weights+=mem.disk_weights+mem.input_backing;
        }
        p.mtp=planned_mtp(req,result.stages.back(),draft);
        // A resident stage can finish a whole tile. Either or both
        // streamed stages can retain a window across layer visits.
        result.sweep=p.slots && req.window>1 && req.residency==Residency::automatic &&
            (depth==1 || (req.parallel==1 && req.window>=256 && phase_policy(req.codec_policy) &&
                           stream_math(req.matmul)));
        if (result.sweep && depth>1)
            for (size_t i=0;i<depth;++i) if (result.stages[i].memory.slots)
                p.codec_decision+="; layer sweep on stage "+std::to_string(i);
        // Park one residual per lane on each device, only when the full
        // pipeline fits. Never evict an expert for prefill scheduling.
        if (interleave) {
            for (size_t i=0;i<depth;++i) {
                result.stages[i].interleave=true;
                result.stages[i].memory.workspace+=parked;
                p.stages[i].bytes+=parked;
            }
            p.share_prefix=req.share_prefix && req.prefix_cache && req.window>=128;
            p.prefill_buffer_bytes=depth*parked;
            p.per_lane_bytes+=p.prefill_buffer_bytes/req.parallel;
            p.device_bytes+=p.prefill_buffer_bytes;
            p.workspace+=p.prefill_buffer_bytes;
        }
        // Parking is all-or-nothing across stages. Allocate optional views
        // after all stages have agreed on what they can actually reserve.
        if (req.sgemm && req.projection_cache && req.window>=32) {
            for (size_t i=0;i<depth;++i) {
                auto& mem=result.stages[i].memory;
                if (mem.resident!=mem.segment.end) continue;
                const auto& device=*devices[device_index(i)];
                auto room=std::min(spare[i]-(interleave?parked:0),req.projection_cache);
                if (mem.mixed && stream_boost(req.matmul)) {
                    auto extra=mem.plan_iq(m,room,req,device.sm,
                                           result.stages[i].graph && req.mtp ? device.ordinal : -1,draft.device());
                    p.iq_lift_bytes+=extra;
                    p.iq_mma_bytes+=mem.mma_bytes;
                    p.measured_prefill_bytes+=mem.measured_prefill_bytes;
                    p.saved_window_us+=mem.saved_window_us;
                    p.saved_verify_us+=mem.saved_verify_us;
                    p.q5_verify_bytes+=mem.verify_inputs.size()*12288*mem.q5_row_bytes;
                    room-=extra;
                    p.stages[i].bytes+=extra;
                    p.device_bytes+=extra;
                    p.expert_cache_bytes+=extra;
                    p.expert_full_bytes+=extra;
                } else mem.retain_projections(m,room,req,device.sm);
                // Before Ada, opt in only on measured graph shapes. Charge the
                // copies last so they cannot displace projections or IQ experts.
                if (device.sm<89 && result.stages[i].graph && req.mtp && req.matmul!=MatmulMode::tiled &&
                    room>=mem.projection_bytes+cuda::hc_verify_bytes)
                    mem.retain_mixers(m,room,cuda::bunny::hc_panel_rows(device.ordinal));
                p.hc_verify_bytes+=mem.verify_mixers.size()*cuda::hc_verify_bytes;
                if (mem.screen) p.winner_bytes+=mem.screen_bytes;
                p.stages[i].bytes+=mem.projection_bytes;
                p.device_bytes+=mem.projection_bytes;
                p.projection_cache_bytes+=mem.projection_bytes;
            }
        }
        if (req.prefill_helper) {
            for (int end=0;end<=blocks;++end) p.helper_work.push_back(work(end));
            add_helpers(result,m,index,{devices.data(),count},limits,host_cap,helper_request(req),effort);
        }
        // Budget the worst case, even though the OS faults in only touched
        // pages. Expert backing has priority over this optional acceleration.
        // Row storage is allocated before loading. Count transient loader
        // stripes even when the running service needs fewer pinned pages.
        require_budget("RAM",p.host_weights+p.pinned_peak+host_reserve,host_cap);
        const auto room=host_cap-p.host_weights-p.pinned_peak;
        if (req.ple_source!=PleSource::file && table+host_reserve<=room) {
            p.ple_mapping_bytes=table;
        } else if (req.ple_source==PleSource::map) {
            throw std::runtime_error("PLE mapping exceeds RAM budget after expert placement");
        } else if (req.ple_source==PleSource::automatic && req.compact && req.window>=256 &&
                   !req.prefill_helper && room>=host_reserve+8*MiB) {
            // A single rolling view keeps small sparse reads off the file
            // syscall path even when the full table would violate the cap.
            p.ple_mapping_bytes=std::min<uint64_t>(room-host_reserve,256*MiB);
        }
        // The host reserve already includes a small row cache per reader.
        // With a rolling view every decode miss is a file read. Retain
        // packed rows in spare RAM without shrinking a sweep or a KV loan.
        size_t extra_rows=0;
        if (p.ple_mapping_bytes && p.ple_mapping_bytes<table && p.expert_h2d &&
            result.stages.size()==1 && result.helpers.empty()) {
            const auto spare=room-host_reserve-p.ple_mapping_bytes;
            extra_rows=std::min<uint64_t>(32*MiB,spare)/PleTable::row_bytes;
        }
        p.ple_cache_bytes=(PleTable::base_rows+extra_rows)*PleTable::row_bytes;
        if (!result.helpers.empty()) {
            // Independent GGUF readers can overlap PCIe uploads. Account
            // for both temporary slabs before admitting a second loader.
            const auto& a=result.stages.front().memory;
            uint64_t peak_load=0, live=result.bridge+std::max(a.pinned,a.load_pinned);
            for (auto& stage:result.helpers) {
                const auto& b=stage.memory;
                peak_load=std::max(peak_load,live+std::max(b.pinned,b.load_pinned));
                live+=b.pinned;
            }
            if (a.load_pinned && result.helpers.front().memory.load_pinned && peak_load<=limits.pinned &&
                peak_load+host_reserve+p.host_weights+p.ple_mapping_bytes<=host_cap) {
                p.parallel_load=true;
                p.pinned_peak=std::max(p.pinned_peak,peak_load);
            }
        }
        // With no helpers, stages load sequentially. The file readers
        // retire before any streamed expert or CPU compute workers start.
        if (result.helpers.empty()) for (auto& stage:result.stages) {
            auto& mem=stage.memory;
            if (mem.load_pinned && ((p.resident==blocks && !p.slots) ||
                                    (req.parallel==1 && mem.elastic && req.matmul!=MatmulMode::strict)))
                mem.load_readers=std::min(4u,limits.cores);
        }
        // Lock the two tiny command blocks only after model loading.
        // A skewed split or a tight host budget retains joint verification.
        constexpr auto wires=2*sizeof(BatchControl);
        const auto assigned=p.ple_mapping_bytes+host_reserve+extra_rows*PleTable::row_bytes;
        if (stripe && peak<=1.5*(total-peak) &&
            room>=assigned+wires && limits.pinned>=p.pinned+wires) {
            p.duplex=true;
            p.pinned+=wires;
            p.pinned_peak=std::max(p.pinned_peak,p.pinned);
        }
        p.peak_host_bytes=p.host_weights+p.pinned_peak+assigned;
        // Solo reads have no parked residual. Spend only spare pageable RAM
        // after model loading, PLE and all staging buffers have been priced.
        if (req.prefix_cache && req.parallel==1 && count==1 && !draft.device() && !draft.host() &&
            req.context>=detail::DocumentMarks::minimum && req.window>=32 && host_cap>p.peak_host_bytes) {
            const Context state(req,{0,blocks});
            const auto bytes=state.recurrent_bytes+(req.mtp ? row_bytes+Mtp::tail_width*sizeof(float) : 0);
            p.document_slots=unsigned(std::min<uint64_t>(detail::DocumentMarks::capacity,
                                                         (host_cap-p.peak_host_bytes)/bytes));
            p.document_bytes=bytes*p.document_slots;
            p.peak_host_bytes+=p.document_bytes;
        }
        return std::pair{penalty+peak+0.5*total,std::move(result)};
    };
    if (fixed) return candidate(*fixed,false).second;
    // Default to fill/drain plus two waves. The phase policy can target
    // latency or steady state. Dual GPU plans may reverse the link.
    // With three or more stages the selected order is part of the contract.
    planner::Partition best_chain;
    bool swap=false;
    // A full prompt can monopolize a stage if even one device lacks room
    // for paused readers. Prefer a balanced cut that fits all the buffers.
    const uint64_t parked=req.batch_verify && req.parallel>1 && req.window>req.prefill_slice
        ? uint64_t(req.parallel)*req.window*row_bytes : 0;
    const auto waves=phase_policy(req.codec_policy) ?
        planner::Waves::for_goal(req.goal,true) : planner::Waves{2};
    auto select=[&](bool reverse,uint64_t reserve) {
        if (reverse && count>2) return;
        auto chain=planner::partition(blocks,unsigned(count),waves.weight(),
            [&](unsigned i,unsigned a,unsigned b)->std::optional<planner::StageCost> {
                if (b<2) return {};
                const auto j=reverse ? count-1-i : i;
                const auto& d=*devices[j];
                const Segment seg{int(a),int(b)};
                const auto cap=gpu_budget(d,limits.caps[j],limits.reserve);
                const auto bytes=index.size(seg,req);
                if (bytes>cap || footprint(req,seg,d.sm,draft_weights).work+reserve>cap-bytes) return {};
                const auto t=effort(seg,d);
                return waves.stage(t,t);
            });
        if (chain.us<best_chain.us) {
            best_chain=std::move(chain);
            swap=reverse;
        }
    };
    if (!req.stream_owner) for (bool reverse:{false,true}) select(reverse,parked);
    if (!req.stream_owner && parked && best_chain.ends.empty()) {
        for (bool reverse:{false,true}) select(reverse,0);
    }
    if (!best_chain.ends.empty()) {
        StageCuts cuts{};
        std::copy(best_chain.ends.begin(),best_chain.ends.end(),cuts.begin()+1);
        return candidate(cuts,swap).second;
    }
    if (count>2) throw std::runtime_error("no resident chain in selected GPU order: insufficient VRAM");
    // A streamed split also depends on the RAM and locked buffers consumed
    // by the preceding stage. Only consult the full allocator on this path.
    ExecutionPlan best;
    double score=std::numeric_limits<double>::infinity();
    std::string reason;
    for (int cut=2;cut<blocks;++cut) for (bool reverse:{false,true}) {
        try {
            auto [cost,result]=candidate({0,cut,blocks},reverse);
            if (cost<score) { score=cost; best=std::move(result); }
        } catch (const std::runtime_error& e) {
            reason=e.what();
        }
    }
    if (best.stages.empty()) throw std::runtime_error("no feasible dual GPU cut: "+reason);
    return best;
}
}
