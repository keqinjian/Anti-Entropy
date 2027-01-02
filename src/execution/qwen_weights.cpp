#include "execution/qwen_weights.hpp"
#include "execution/sweep_space.hpp"
#include "codec/matvec.cuh"
#include "codec/batch.cuh"
#include "codec/bunny_ops.hpp"
#include "codec/ple.hpp"
#include "codec/expert_pull.hpp"
#include "codec/residency.hpp"
#include "backends/qwen_ops.cuh"
#include "backends/cpu_experts.hpp"
#include "backends/upload_timing.hpp"
#include "planner/expert_quote.hpp"
#include "planner/device_caps.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <numeric>
#include <sstream>
#include "core/binary_file.hpp"
#include "core/load_progress.hpp"

#include <stdexcept>
#include <unordered_map>

namespace ae::qwen {
namespace {
constexpr uint64_t alignment=256;
constexpr uint64_t chunk=8*MiB;

// Read independent MiB ranges directly into the free upload slab. Gather
// includes the submitting thread and joins the helpers before DMA starts.
class WeightSource {
    using Clock=std::chrono::steady_clock;
    BinaryFile file_;
    std::vector<std::unique_ptr<BinaryFile>> helpers_;
    std::unique_ptr<cpu::ExpertPool> pool_;
    unsigned trials_;
    Clock::duration cost_{};
public:
    WeightSource(const std::filesystem::path& path,unsigned readers,bool compare)
        : file_(path),trials_(compare ? 8 : 0) {
        if (readers<=1) return;
        for (unsigned i=1;i<readers;++i) helpers_.push_back(std::make_unique<BinaryFile>(path));
        pool_=std::make_unique<cpu::ExpertPool>(readers-1);
    }
    void read(uint64_t offset,std::byte* dst,size_t bytes) {
        if (!pool_ || bytes<2*MiB || bytes%MiB) return file_.read(offset,dst,bytes);
        // Sample eight real reads in ABBA order. Reread nothing, and
        // retire the helpers if the file system prefers sequential I/O.
        const bool sample=trials_ && bytes==chunk;
        const auto start=sample ? Clock::now() : Clock::time_point{};
        const bool single=sample && (trials_&2)==0;
        if (single) file_.read(offset,dst,bytes);
        else gather(offset,dst,bytes);
        if (sample) {
            const auto elapsed=Clock::now()-start;
            cost_+=single ? -elapsed : elapsed;
            if (--trials_==0 && cost_>=Clock::duration::zero()) pool_.reset();
        }
    }
private:
    void gather(uint64_t offset,std::byte* dst,size_t bytes) {
        static constexpr auto parts=[] {
            std::array<int,chunk/MiB> ids{};
            std::iota(ids.begin(),ids.end(),0);
            return ids;
        }();
        pool_->gather(std::span(parts).first(bytes/MiB),nullptr,dst,MiB,
                      [&](unsigned lane,int part,std::byte* out) {
            auto& file=lane ? *helpers_[lane-1] : file_;
            file.read(offset+part*MiB,out,MiB);
        });
    }
};

// Refill one half from the file while the device reads the other. Keep
// pageable staging for tight pin budgets. Both fit the existing host reserve.
class WeightUpload {
    cuda::Pinned pinned_;
    std::unique_ptr<std::byte[]> plain_;
    cuda::Stream stream_;
    cuda::Event done_[2];
    cuda::UploadTiming timing_;
    unsigned slot_=0;
public:
    WeightUpload(uint64_t pinned,bool measure):pinned_(pinned),timing_(measure) {
        if (!pinned) plain_=std::make_unique_for_overwrite<std::byte[]>(chunk);
    }
    ~WeightUpload() { cudaStreamSynchronize(stream_); }

    void copy(WeightSource& file,uint64_t offset,std::byte* dst,size_t size,std::byte* mirror=nullptr) {
        if (plain_) {
            file.read(offset,plain_.get(),size);
            cuda::check(cudaMemcpy(dst,plain_.get(),size,cudaMemcpyHostToDevice));
            if (mirror) std::memcpy(mirror,plain_.get(),size);
            return;
        }
        auto src=pinned_.data()+slot_*chunk;
        done_[slot_].wait();
        file.read(offset,src,size);
        timing_.measure(size,stream_,[&] {
            cuda::check(cudaMemcpyAsync(dst,src,size,cudaMemcpyHostToDevice,stream_));
        });
        done_[slot_].record(stream_);
        // A pageable expert mirror and DMA consume the same read-only
        // slab. The done event fences the next overwrite of this half.
        if (mirror) std::memcpy(mirror,src,size);
        slot_^=1;
    }
    // Reorder once on the upload stream, after the last chunk and before
    // finish(). The host staging buffer and device allocation stay unchanged.
    void pack(std::byte* dst,const Tensor& t) {
        auto stream=plain_ ? nullptr : stream_.handle;
        if (t.type=="Q6_K") cuda::pack_q6_tiles(dst,int(t.bytes/(32*210)),int(t.dims[0]),stream);
        else cuda::pack_q8_tiles(dst,int(t.dims[0]*t.dims[1]/2048),stream);
    }
    cudaStream_t stream() const { return plain_?nullptr:stream_.handle; }
    double finish() {
        if (plain_) cuda::check(cudaStreamSynchronize(nullptr));
        else stream_.wait();
        return timing_.finish();
    }
};

bool needed(const std::string& name,const Layout& plan) {
    if (name=="per_layer_token_embd.weight") return false;
    if (!name.starts_with("blk."))
        return name=="token_embd.weight" ? plan.input : plan.segment.end==blocks;
    if (!plan.indexed && name.find(".indexer.")!=std::string::npos) return false;
    return plan.segment.owns(std::stoi(name.substr(4)));
}
uint64_t bytes(const Tensor& t) { return (t.bytes+alignment-1)&~(alignment-1); }

bool tiled_q8(const Tensor& t) {
    if (t.type!="Q8_0" || t.dims.size()!=2) return false;
    const auto in=t.dims[0],out=t.dims[1];
    return (in==2048 && (out==8192 || out==12288)) || (in==4096 && out==2048);
}

struct View {
    const std::byte* data;
    const Tensor* t;
    bool tiled=false;
    const std::byte* expanded=nullptr;
    const float* short_fp32=nullptr;
    const std::byte* verify=nullptr;
    unsigned verify_mask=0;
};

class Bind {
    const std::unordered_map<std::string,View>& map_;
    std::string prefix_;
    const cuda::Dense* dense_;
public:
    Bind(const std::unordered_map<std::string,View>& map,const cuda::Dense* dense,std::string prefix={})
        : map_(map),prefix_(std::move(prefix)),dense_(dense) {}
    View get(const std::string& name,std::initializer_list<uint64_t> dims,std::string_view type={}) const {
        auto found=map_.find(prefix_+name);
        if (found==map_.end()) throw std::runtime_error("missing weight: "+prefix_+name);
        auto view=found->second;
        const auto& t=*view.t;
        if ((!type.empty() && type!=t.type) ||
            !std::equal(dims.begin(),dims.end(),t.dims.begin(),t.dims.end()))
            throw std::runtime_error("unexpected type or shape: "+t.name);
        return view;
    }
    Matrix matrix(const std::string& name,uint64_t in,uint64_t out,bool experts=false) const {
        auto v=experts ? get(name+".weight",{in,out,256})
                       : get(name+".weight",{in,out});
        const auto type=!v.tiled ? cuda::encoding(v.t->type)
                                : !experts ? cuda::Encoding::Q8x4
                                : v.t->type=="IQ3_S" ? cuda::Encoding::IQ3_P : cuda::Encoding::Q6x4;
        return {v.data,type,int(in),int(out),dense_,v.expanded,v.short_fp32,v.verify,v.verify_mask};
    }
    const float* vec(const std::string& name,uint64_t n) const {
        return reinterpret_cast<const float*>(get(name,{n},"F32").data);
    }
    Mixer mixer(std::string prefix,bool last=false) const {
        return {vec(prefix+"norm.weight",8192),
                matrix(prefix+(last?"down":"down_inject"),8192,last?256:260),
                matrix(prefix+"up",256,8192)};
    }
};
}

// SM89 FP32 Q8_0 medians in microseconds. "saved" is the paired projection
// delta, excluding setup and work already hidden by the original GEMM.
// Keep unmeasured streaming shapes on the original temporary path.
static codec::Panel panel_cost(Layout::Projection v,int window) {
    struct Sample { int k,m; double prepare[3],saved[3]; };
    static constexpr Sample samples[]={
        {2048,12288,{146.9,148.0,153.1},{77.8,135.2,138.2}},
        {2048,8192, {93.2,96.3,99.6},   {44.0,66.5,93.1}},
        {4096,2048, {21.0,21.7,25.1},   {20.4,31.7,27.5}},
        {2048,512,  {7.4,9.2,8.2},      {5.6,7.2,9.2}},
        {512,2048,  {8.4,7.7,8.4},      {9.2,7.2,6.1}},
        {2048,64,   {9.5,10.8,10.5},    {13.1,12.5,14.3}},
    };
    const auto& t=*v.tensor;
    const int index=window==256 ? 0 : window==1024 ? 1 : window==4096 ? 2 : -1;
    if (index>=0 && t.type=="Q8_0") for (const auto& c:samples)
        if (t.dims[0]==c.k && t.dims[1]==c.m)
            return {t.bytes,v.bytes,c.prepare[index],c.saved[index]};
    return {};
}

uint64_t Layout::plan_iq(const Model& m,uint64_t room,const Request& req,int sm,int device,bool parallel_draft) {
    const auto gains=device<0 ? cuda::bunny::IQGains{} : cuda::bunny::iq_gains(device);
    const bool verified=gains.gate.measured() || gains.down.measured() || gains.q5.measured();
    const bool decode_first=!slots && resident==segment.end && req.goal!=Goal::prefill && req.goal!=Goal::ttft;
    const bool joint=verified && decode_first;
    // For single-stream verification the compact views save work every step.
    // Give them first claim on spare VRAM until Bunny has measured costs.
    const bool verify=req.mtp || parallel_draft;
    const bool stripes=planner::striped_verify(sm) && verify && req.matmul==MatmulMode::guarded;
    const bool compact=decode_first && req.parallel==1 && !verified &&
                       (sm==86 || (sm==89 && verify) || stripes);
    if (!joint && !compact) retain_projections(m,room,req,sm);
    if (slots || resident!=segment.end) return 0;
    // Down-projection granularity consumes no extra space. Only replace
    // the two measured graph shapes, preserving single and four-row paths.
    if (gains.q4.measured()) q4_pairs=(q4_pairs&~12u)|gains.q4.rows();
    if (gains.iq4.measured()) iq4_pairs=(iq4_pairs&~12u)|gains.iq4.rows();
    if (gains.q6.measured()) q6_mask=gains.q6.rows();
    else if (stripes) q6_mask=0b11100;
    // The striped mixer is reused twice per layer in every verification.
    // Unexpanded IQ3_S gate pairs can now read their own stripes directly.
    if (compact && stripes) retain_mixers(m,room,0b11100);
    // Calibrated costs are additive across uses. For a fresh installation
    // price a full draft window at the configured output budget. Studio
    // replaces this prior with per-request means from completed work.
    double tokens=req.ids.size(),two=0,three=0;
    if (req.mtp==1) two=req.max_tokens/2.;
    if (req.mtp>=2) three=req.max_tokens/3.;
    if (const auto* text=std::getenv("AE_BUNNY_DEMAND"); text && joint && req.ids.empty()) {
        double fresh,a,b;
        if (std::istringstream(text)>>fresh>>a>>b && fresh>0 && a>=0 && b>=0 &&
            fresh<=req.context && a+b<=req.context) {
            tokens=fresh;
            two=req.mtp==1 ? a+b : req.mtp ? a : 0;
            three=req.mtp>=2 ? b : 0;
        }
    }
    enum Kind { input_panel,gate_up,down,window_panel };
    struct Offer { Kind kind; int layer; uint64_t bytes; double value; const Tensor* input; };
    std::vector<Offer> offers;
    auto offer=[&](Kind kind,int layer,uint64_t bytes,cuda::bunny::LayoutGain gain,const Tensor* t=nullptr) {
        const auto ns=gain.measured() ? two*gain.two+three*gain.three : 0;
        if (!ns && (gain.measured() || joint)) return;
        offers.push_back({kind,layer,bytes,ns,t});
    };
    if (joint && req.goal!=Goal::decode && req.window>=1024 && req.matmul==MatmulMode::guarded) {
        const auto windows=tokens ? unsigned(tokens)/req.window+(unsigned(tokens)%req.window>=1024) : 1u;
        for (int i=segment.begin;i<segment.end && windows;++i) {
            const bool output=i%4==3;
            const auto& t=m.find("blk."+std::to_string(i)+(output ? ".attn_output.weight" : ".attn_qkv_gate.weight"));
            if (t.type!=(output ? "Q6_K" : "Q5_K")) continue;
            const auto math=prefill_schedule(req).at(i);
            const auto policy=cuda::MatrixPolicy::resolve(math,sm);
            const auto bytes=policy.retained_bytes(cuda::encoding(t.type),int(t.dims[0]),int(t.dims[1]));
            const auto ns=math.dense==MatmulMode::fast ? (output ? gains.half6 : gains.half5)
                                                       : (output ? gains.win6 : gains.win5);
            if (ns>0 && bytes) offers.push_back({window_panel,i,bytes,double(ns)*windows,&t});
        }
    }
    if (compact || (req.mtp && (sm>=80 || (volta_decode(sm) && gains.q5.measured())))) {
        q5_row_bytes=volta_decode(sm) ? cuda::q5_dot_row : 8*cuda::q5_panel_bytes;
        q5_mask=gains.q5.measured() ? gains.q5.rows() : 0b11110;
        for (const auto& part:m.parts) for (const auto& t:part.tensors) {
            if (t.type=="Q5_K" && t.dims.size()==2 && t.dims[0]==2048 && t.dims[1]==12288 &&
                t.name.starts_with("blk.") && needed(t.name,*this))
                offer(input_panel,0,t.dims[1]*q5_row_bytes,gains.q5,&t);
        }
    }
    for (int i=segment.end-1;i>=segment.begin;--i) {
        const auto prefix="blk."+std::to_string(i)+".ffn_";
        auto fits=[&](const char* name) {return m.find(prefix+name+"_exps.weight").type=="IQ3_S";};
        if (!(compact && stripes) && fits("gate") && fits("up"))
            offer(gate_up,i,48*MiB,gains.gate);
        if (fits("down")) offer(down,i,24*MiB,gains.down);
    }
    if (joint) codec::select_measured(offers,room);
    uint64_t used=0,free=room-projection_bytes;
    for (const auto& o:offers) {
        if (o.bytes>free) continue;
        free-=o.bytes;
        if (o.kind==window_panel) {
            projections.push_back({o.input,o.bytes});
            measured_prefill_bytes+=o.bytes;
            projection_bytes+=o.bytes;
            saved_window_us+=o.value/1000;
            continue;
        }
        saved_verify_us+=o.value/1000;
        if (o.kind==input_panel) {
            verify_inputs.push_back(o.input);
            projection_bytes+=o.bytes;
        } else {
            (o.kind==down ? lift_down : lift_gates)|=1ull<<o.layer;
            used+=o.bytes;
        }
    }
    if (joint || compact) retain_projections(m,room-used,req,sm);
    // A second, tensor-ready copy only earns its space on large batches.
    // Compact decode views and retained projections keep first claim.
    if (sm>=80 && gains.prefill_gate>0 && req.goal!=Goal::decode && req.window>=2048 && req.window<=4096 &&
        (tokens==0 || tokens>=2048)) {
        constexpr uint64_t bytes=2*256*cuda::iq_mma_expert_bytes;
        const auto first=std::max(segment.begin,prefill_schedule(req).two_digit_start);
        for (int i=first;i<segment.end && bytes<=room-used-projection_bytes;++i) {
            const auto prefix="blk."+std::to_string(i)+".ffn_";
            if (m.find(prefix+"gate_exps.weight").type!="IQ3_S" ||
                m.find(prefix+"up_exps.weight").type!="IQ3_S") continue;
            mma_gates|=1ull<<i;
            mma_bytes+=bytes;
            projection_bytes+=bytes;
            measured_prefill_bytes+=bytes;
            saved_window_us+=gains.prefill_gate*std::max(1.,tokens/2048.)/1000;
        }
    }
    weights+=used;
    return used;
}

void Layout::retain_projections(const Model& m,uint64_t room,const Request& req,int sm,unsigned reads) {
    struct Candidate { Projection view; codec::Panel cost; };
    std::vector<Candidate> candidates;
    const codec::WindowDemand demand{req.window,32,req.ids.size()};
    for (const auto& part:m.parts) for (const auto& t:part.tensors) {
        if (t.dims.size()!=2 || !t.name.starts_with("blk.") || !needed(t.name,*this)) continue;
        if (t.type!="Q8_0" && t.type!="BF16" && t.type!="F16" &&
            t.type!="Q4_K" && t.type!="Q5_K" && t.type!="Q6_K") continue;
        // Retain only single-panel weights usable within this stage's maximum window.
        if (t.dims[0]<32 || t.dims[0]*t.dims[1]>cuda::Dense::max_elements) continue;
        const int k=int(t.dims[0]),rows=int(t.dims[1]);
        const auto enc=tiled_q8(t)?cuda::Encoding::Q8x4:cuda::encoding(t.type);
        const auto math=prefill_schedule(req).at(std::stoi(t.name.substr(4)));
        const auto policy=cuda::MatrixPolicy::resolve(math,sm);
        const Projection view{&t,policy.retained_bytes(enc,k,rows)};
        const auto prepared=policy.prepare(enc,k,rows);
        // Native FP16 is already the row-major operand for a single-plane dot.
        const bool direct=enc==cuda::Encoding::F16 && prepared==cuda::Layout::half;
        if (reads) {
            // Streamed layers compete with expert slots. Only price the
            // FP32 layouts covered by the measured projection samples.
            if (policy.select(enc,k,rows,int(req.window),true).retained)
                candidates.push_back({view,panel_cost(view,int(req.window))});
            continue;
        }
        const bool mixer=t.name.find(".hc_")!=std::string::npos;
        const bool half=prepared==cuda::Layout::half;
        unsigned main=0,short_fp32=0;
        demand.each(mixer ? mixer_panel_rows : req.window,half && sm>=80,[&](unsigned n,unsigned count) {
            if (policy.select(enc,k,rows,int(n),true).retained) main+=count;
            else if (half && math.half_min_rows>32) short_fp32+=count;
        });
        if (!direct && main>1 && std::none_of(projections.begin(),projections.end(),
                [&](const Projection& p){ return p.tensor==&t && !p.short_fp32; }))
            candidates.push_back({view,{t.bytes,view.bytes,0,0,main}});
        if (short_fp32>1) {
            const auto size=uint64_t(k)*rows*sizeof(float);
            candidates.push_back({{&t,size,true},{t.bytes,size,0,0,short_fp32}});
        }
    }
    const auto visits=reads ? reads : 1u;
    codec::select_panels(candidates,{room-projection_bytes,visits,visits},[](const Candidate& c){ return c.cost; });
    for (const auto& c:candidates) {
        projections.push_back(c.view);
        projection_bytes+=c.view.bytes;
    }

    // Never evict a prefill panel or an expert. Reserve complete pairs
    // from the same device and projection limits as the existing views.
    if (reads || sm<89 || !req.mtp || req.matmul==MatmulMode::tiled || resident!=segment.end) return;
    if (verify_mixers.empty() && !retain_mixers(m,room,0b11100)) return;
    // A changed guide can change which drafts get verified. Keep the
    // strict profile's proposal stream on complete target scores.
    if (req.matmul==MatmulMode::guarded && req.parallel==1 && !req.cpu_sampling && segment.end==blocks &&
        projection_bytes>=chunk && projection_bytes+screen_bytes<=room && m.find("output.weight").type=="Q8_0") {
        screen=true;
        projection_bytes+=screen_bytes;
    }
}

bool Layout::retain_mixers(const Model& m,uint64_t room,unsigned rows) {
    if (!rows) return false;
    for (int i=segment.begin;i<segment.end;++i) {
        for (bool ffn:{false,true}) {
            if (projection_bytes+cuda::hc_verify_bytes>room) return false;
            const auto name="blk."+std::to_string(i)+(ffn ? ".hc_ffn_" : ".hc_attn_");
            if (m.find(name+"down_inject.weight").type!="Q8_0" || m.find(name+"up.weight").type!="Q8_0") continue;
            verify_mixers.push_back({i,ffn,rows});
            projection_bytes+=cuda::hc_verify_bytes;
        }
    }
    return true;
}

// The sweep uses the tail of each projection for inter-window residuals.
// Leave the original sweep length (up to the requested context) intact.
// The second half of the bank remains available to the eviction queue.
static unsigned reserve_slots(unsigned slots,const Request& req) {
    if (slots<=256) return slots;
    const uint64_t tile=req.window*4ull*width*sizeof(float);
    const auto groups=std::min<uint64_t>((slots-256)*expert_bytes/(2*tile),
                                         ((req.context-1)/req.window+2)/3);
    return 256+unsigned((groups*2*tile+expert_bytes-1)/expert_bytes);
}

// Exchange 256 dynamic slots for each permanent layer without changing
// the device allocation. The remaining experts still spill to disk in order.
void Layout::promote_experts(unsigned count) {
    resident+=count;
    weights+=count*layer_bytes;
    slots-=count*256;
    const uint64_t remaining=(segment.end-resident)*layer_bytes;
    host_weights=std::min(host_weights,remaining);
    disk_weights=remaining-host_weights;
}

std::string Layout::select_codec(const Model& model,const Request& req,int sm,uint64_t cap,unsigned cores) {
    const auto policy=stream_codec(req);
    const bool phase=phase_policy(policy);
    if (req.residency!=Residency::automatic || req.parallel!=1 ||
        !(phase ? stream_math(req.matmul) : req.matmul==MatmulMode::strict))
        return "unchanged: requires one automatic stream and a compatible matrix schedule";
    if ((phase ? sm<70 : sm!=89) || req.window<32)
        return "unchanged: no streaming calibration for this device or window";
    const bool observe=policy==CodecPolicy::observe;
    const bool place=observe || codec::changes_residency(policy);
    const bool represent=observe || codec::changes_layout(policy);
    const auto layers=unsigned(segment.end-resident);
    const bool elastic=policy==CodecPolicy::elastic;
    const bool mirror=elastic && req.matmul!=MatmulMode::strict;
    const unsigned need=unsigned((disk_weights+layer_bytes-1)/layer_bytes);
    unsigned reserve=reserve_slots(slots,req);
    // A long context need not be filled in one sweep. Trade surplus
    // scratch for an entirely memory-backed model, keeping an 8K sweep
    // even when no idle KV pages remain to borrow.
    if (mirror && need) {
        const auto sweep=SweepSpace::slots_for(std::min(req.context,8192u),req.window);
        if (slots>=need*256+sweep) reserve=std::min(reserve,sweep);
    }
    // P90 distinct experts per layer at the decode horizon, from the
    // three 191-step Q6 traces. A miss beyond this working set still has
    // a recoverable source. This is a ranking hint, never a memory limit.
    const unsigned hot=req.max_tokens<=32 ? 80 : req.max_tokens<=64 ? 122 :
                       req.max_tokens<=128 ? 151 : 184;
    const codec::ExpertBank bank{layers,256,slots,reserve};
    // With a complete RAM mirror, any miss can be serviced without
    // touching the file. For elastic Boost, retire the smallest prefix
    // that buys this property before maximizing the estimated hot set.
    // The reserved sweep still fits at the original window size.
    const bool prefill=phase && req.goal==Goal::prefill && req.window>=512;
    const bool close_disk=(mirror || prefill) && need && bank.promote(0,need)==need;
    const unsigned keep=close_disk ? 0 : prefill ? 8 : hot;
    // A whole sweep protects the current and next layer. Cold-start
    // preload has a separate budget and must still amortize file reads.
    const bool overlap=elastic && !req.cpu_experts && req.window>=512 && slots>=512;
    const bool prepare=overlap && prefill && !mirror && slots>=layers*128 &&
                       reserve+256u<=slots && bank.promote(0,need)==need;
    const codec::ExpertBank rolling{layers,256,slots,reserve+256};
    const unsigned promote=prepare ? rolling.promote(8,layers) : place ? bank.promote(keep,need) : 0;
    Layout candidate=*this;
    const uint64_t moved=promote*layer_bytes;
    // A single-stage sweep consumes the loaded prefix in order. Leave
    // those slots reclaimable unless fixing them eliminates file reads.
    candidate.elastic=elastic;
    if (elastic && (prepare || promote<need)) {
        candidate.preload=promote;
        candidate.host_weights=std::min(candidate.host_weights,(layers-promote)*layer_bytes);
        candidate.disk_weights=layers*layer_bytes-candidate.host_weights;
    } else {
        candidate.promote_experts(promote);
        candidate.q6x4=represent && promote &&
                       (!phase || req.goal==Goal::prefill || (mirror && (sm==70 || sm>=80)));
    }
    candidate.overlap=overlap && candidate.slots>=512;
    // The submitting thread joins the existing upload pool. Each reader
    // owns its file position and fills a separate part of the same stripe.
    if (place && candidate.disk_weights && !req.cpu_experts && cores>=3 && upload_slots>=4)
        candidate.file_readers=std::min(cores,4u);

    // A user can opt into a bounded representation-only comparison.
    // In the joint plan a panel may consume only space outside the hot
    // working set. The last consumer is the end of this model instance.
    const auto working=reserve+(layers-promote)*keep;
    const auto floor=place ? std::min<unsigned>(candidate.slots,working) : reserve;
    const auto room=cap-candidate.device_total()+(candidate.slots-floor)*3*expert_bytes;
    // A known short prompt cannot amortize a retained view. For an open
    // service with an explicit cache allowance use the two-visit crossover.
    const auto reads=req.ids.empty() ? 2u : unsigned(req.ids.size()/req.window+(req.ids.size()%req.window>=32));
    if (represent && req.sgemm && req.matmul==MatmulMode::strict && req.projection_cache && room && reads>1 &&
        (!phase || (sm==89 && req.goal!=Goal::decode && !candidate.disk_weights))) {
        candidate.retain_projections(model,std::min(room,req.projection_cache),req,sm,reads);
        const uint64_t free=cap-device_total();
        if (candidate.projection_bytes>free)
            candidate.slots-=unsigned((candidate.projection_bytes-free+3*expert_bytes-1)/(3*expert_bytes));
    }
    std::string reason=observe ? "recommend " : "";
    reason+=std::to_string(promote)+(candidate.q6x4 ? " Q6x4" : " Q6_K")+
            (candidate.preload ? " reclaimable prefill layers, " : " fixed layers, ")+
            std::to_string(candidate.slots)+(candidate.elastic ? " Q6_K decode slots, " : " Q6_K LRU slots, ")+
            std::to_string(candidate.projection_bytes)+" panel bytes, "+
            std::to_string(candidate.disk_weights)+" file-backed bytes";
    if (close_disk && !candidate.disk_weights) reason+=", removed file backing";
    if (candidate.preload) reason+=", preload "+std::to_string(moved)+" bytes, in-place handoff";
    else if (promote) reason+=", load "+std::to_string(moved)+" bytes once to reduce file reads";
    else if (!place) reason+=", placement fixed";
    else if (!need) reason+=", expert backing fits RAM";
    else reason+=", below sweep plus "+std::to_string(keep)+" hot slots/layer";
    if (candidate.overlap) reason+=", double-buffered prompt layers";
    if (candidate.disk_weights)
        reason+=(candidate.elastic ? ", file readers " : ", prefill file readers ")+std::to_string(candidate.file_readers);
    if (represent && req.sgemm && req.matmul==MatmulMode::strict && req.projection_cache)
        reason+=", "+std::to_string(reads)+" estimated panel visits";
    if (!observe) *this=std::move(candidate);
    return reason;
}

WeightIndex::WeightIndex(const Model& m,bool use_index):indexed(use_index) {
    const auto profile=inspect_weight_profile(m);
    if (!profile.supported()) {
        const auto rejected=std::find_if(profile.issues.begin(),profile.issues.end(),[&](const auto& item) {
            return item.compatibility==profile.compatibility;
        });
        if (rejected==profile.issues.end()) throw std::runtime_error("unsupported Qwen4 weight profile");
        throw std::runtime_error(rejected->tensor.empty() ? rejected->detail : rejected->detail+": "+rejected->tensor);
    }
    mixed=profile.profile==WeightProfile::mixed_iq;
    variant=profile.variant;
    Layout all;
    all.input=true;
    all.indexed=indexed;
    for (const auto& fact:profile.facts) {
        const auto& t=*fact.tensor;
        if (!needed(t.name,all)) continue;
        const auto n=bytes(t);
        if (fact.role==WeightRole::embedding) embedding+=n;
        else if (!t.name.starts_with("blk.")) tail+=n;
        else {
            const int i=fact.layer;
            prefix[i+1]+=n;
            if (fact.role==WeightRole::routed) {
                expert_layers[i]+=n;
                max_projection[i]=std::max(max_projection[i],t.bytes/256);
            }
        }
    }
    for (int i=0;i<blocks;++i) prefix[i+1]+=prefix[i];
}

// The token embedding is sparse, unlike the vocabulary output projection.
// Its existing decoder can read the selected Q8 rows from pinned memory.
// Charge both directory mirrors and the temporary loader before committing.
unsigned WeightIndex::map_input(Layout& mem,const Request& req,uint64_t cap,uint64_t ram,
                               uint64_t pinned,uint64_t table) const {
    if (!mem.input || mem.mapped_input || !embedding) return 0;
    // A mapped expert bank is already counted in pinned. A pageable
    // one must keep its separate RAM grant. Preserve the PLE read path.
    const auto room=ram-host_reserve-(mem.map_bytes ? 0 : mem.host_weights);
    const auto spare=room-mem.pinned;
    const auto view=req.ple_source==PleSource::file ? 0 :
                    spare>=table ? table :
                    req.compact && req.window>=256 ? std::min<uint64_t>(spare,256*MiB) : 0;
    const auto free=cap-mem.device_total()+embedding;
    const auto missing=unsigned(mem.segment.end-mem.resident)*256-mem.slots;
    const auto extra=std::min(missing,unsigned(free/(3*expert_bytes+sizeof(int))));
    const auto maps=mem.map_bytes ? codec::PullMap::bytes(blocks*256,mem.slots+extra) : 0;
    const auto growth=maps-mem.map_bytes;
    const auto peak=std::max(mem.pinned+growth,mem.load_pinned+mem.locked_experts())+embedding;
    if (!extra || peak>std::min(pinned,room-view)) return 0;
    mem.weights-=embedding;
    mem.mapped_input=embedding;
    mem.slots+=extra;
    mem.workspace+=growth;
    mem.pinned+=growth+embedding;
    mem.map_bytes=maps;
    mem.overlap=mem.slots>=512 && (mem.map_bytes || (!req.cpu_experts && req.window>=512));
    return extra;
}

// A host-supplied token ID only needs one row. Stage exact Q8 rows from
// spare pageable RAM or, for a file-backed model, the original shard.
unsigned Layout::stage_input(const Model& model,const Request& req,uint64_t cap,uint64_t ram,uint64_t pin) {
    if (!elastic || mapped_input || req.mtp || req.cpu_experts || req.prefill_helper) return 0;
    const bool pageable=!disk_weights;
    if (pageable && !sparse_input_boost(req)) return 0;
    const auto& t=model.find("token_embd.weight");
    if (t.type!="Q8_0") return 0;
    const auto tile=t.bytes/vocab*req.window;
    const auto peak=std::max(pinned,load_pinned)+tile;
    if (peak>pin) return 0;

    // Keep a full table if it fits. A rolling view may lend the tile
    // from its spare space, but must retain the 8 MiB scan minimum.
    const auto room=ram-host_reserve-host_weights;
    const auto table=model.find("per_layer_token_embd.weight").bytes;
    uint64_t view=0;
    if (req.ple_source!=PleSource::file) {
        if (req.ple_source==PleSource::map || room>=pinned+table) view=table;
        else if (req.compact && req.window>=256 && room>=pinned+8*MiB)
            view=pageable ? std::min<uint64_t>(room-pinned,256*MiB) : 8*MiB;
    }
    if (peak+view+(pageable?t.bytes:0)>room) return 0;
    const auto extra=std::min(unsigned(segment.end-resident)*256-slots,
                              unsigned((cap-device_total()+bytes(t))/(3*expert_bytes)));
    if (!extra) return 0;
    weights-=bytes(t);
    slots+=extra;
    if (pageable) overlap=req.window>=512 && slots>=512;
    input_tile=tile;
    if (pageable) host_input=t.bytes;
    else input_backing=t.bytes;
    pinned+=tile;
    return extra;
}

// The mixed profile owns a single stage. Price the sparse input before
// narrowing KV, with the same peak loading and PLE slabs used by layout().
uint64_t WeightIndex::iq_input_credit(const Request& req,uint64_t ram,uint64_t pinned) const {
    if (!mixed || !sparse_input_boost(req)) return 0;
    const auto rows=req.window*(req.compact ? sizeof(Tile) : sizeof(Expanded));
    const auto peak=embedding+std::max(2*chunk,rows+2*MiB);
    return peak<=pinned && host_reserve+peak<=ram ? embedding : 0;
}

Layout WeightIndex::layout(uint64_t cap,uint64_t ram,uint64_t pinned,uint64_t workspace,
                           const Request& req,Segment segment) const {
    Layout plan;
    plan.segment=segment;
    plan.resident=segment.end;
    plan.indexed=indexed;
    plan.input=segment.begin==0 || segment.drafts(req);
    plan.workspace=workspace;
    plan.weights=size(segment,req);
    plan.mixed=mixed;
    const auto experts=std::accumulate(expert_layers.begin()+segment.begin,
                                       expert_layers.begin()+segment.end,uint64_t{});
    plan.expert_total=experts;
    if (segment.owns(1)) {
        plan.row_slab=req.window*(req.compact ? sizeof(Tile) : sizeof(Expanded));
        plan.pinned=plan.row_slab;
    }
    if (pinned>=2*chunk) plan.load_pinned=2*chunk;
    require_budget("pinned RAM",plan.pinned,pinned);
    if (mixed) {
        // Retain whole layers in their native codecs. Only transient slots
        // have a uniform pitch, sized for the widest projection in the mix.
        if (plan.device_total()<=cap) return plan;
        // Only input rows are sparse. The output projection stays on the GPU.
        const bool mapped=req.codec_policy==CodecPolicy::mapped;
        if (plan.input && (mapped || plan.device_total()-embedding<=cap) && iq_input_credit(req,ram,pinned)) {
            plan.mapped_input=embedding;
            plan.weights-=embedding;
            plan.pinned+=embedding;
            if (plan.device_total()<=cap) return plan;
        }
        plan.pitch=0;
        while (plan.device_total()+256*3*plan.pitch>cap && plan.resident>segment.begin) {
            const auto n=expert_layers[--plan.resident];
            plan.pitch=std::max(plan.pitch,max_projection[plan.resident]);
            plan.weights-=n;
            plan.host_weights+=n;
        }
        const auto slot=3*plan.pitch;
        require_budget("VRAM",plan.device_total()+256*slot,cap);
        plan.slots=unsigned(std::min<uint64_t>((cap-plan.device_total())/slot,256*(segment.end-plan.resident)));
        plan.pinned+=req.window*sizeof(cuda::Routes)+256*sizeof(int);
        if (mapped) {
            const auto directory=codec::PullMap::bytes(blocks*256,plan.slots);
            if (plan.device_total()+directory>cap) --plan.slots;
            require_budget("VRAM",plan.weights+plan.workspace+256*slot+directory,cap);
            plan.map_bytes=codec::PullMap::bytes(blocks*256,plan.slots);
            plan.workspace+=plan.map_bytes;
            plan.pinned+=plan.map_bytes+plan.host_weights;
            const auto peak=std::max(plan.pinned,plan.load_pinned+plan.locked_payload());
            require_budget("pinned RAM",peak,pinned);
            require_budget("RAM",peak+host_reserve,ram);

            // Keep a second bank for hot routes while prefill sweeps the first.
            // A native layer can be narrower than 256 uniform slots. Price its
            // actual bytes and directory growth before trading it for cache.
            const auto tile=req.window*SweepSpace::row;
            const bool second=req.residency==Residency::automatic && req.parallel==1 && req.goal==Goal::balanced &&
                              stream_boost(req.matmul) && plan.slots<512;
            if (req.goal!=Goal::decode && plan.resident>segment.begin && segment.end-plan.resident>1 &&
                max_projection[plan.resident-1]<=plan.pitch) {
                const auto weight=expert_layers[plan.resident-1];
                const auto extra=unsigned(std::min<uint64_t>(256,(cap-plan.device_total()+weight)/(slot+sizeof(int))));
                const bool fits_tile=(plan.slots-256)*plan.pitch<tile && plan.slots*plan.pitch>=tile &&
                                     weight==256*slot && extra==256;
                if (!fits_tile && !(second && plan.slots+extra>=512)) return plan;
                auto flex=plan;
                --flex.resident;
                flex.slots+=extra;
                flex.weights-=weight;
                flex.host_weights+=weight;
                flex.map_bytes=codec::PullMap::bytes(blocks*256,flex.slots);
                flex.workspace+=flex.map_bytes-plan.map_bytes;
                flex.pinned+=flex.map_bytes-plan.map_bytes+weight;
                const auto limit=std::max(flex.pinned,flex.load_pinned+flex.locked_payload());
                if (flex.device_total()<=cap && limit<=pinned && limit+host_reserve<=ram) return flex;
            }
            return plan;
        }
        require_budget("pinned RAM",plan.pinned+2*slot,pinned);
        plan.upload_slots=unsigned(std::min<uint64_t>(32,(pinned-plan.pinned)/(2*slot)));
        plan.pinned+=2*slot*plan.upload_slots;
        require_budget("RAM",plan.host_weights+host_reserve+plan.pinned,ram);
        return plan;
    }
    constexpr uint64_t slot_bytes=3*expert_bytes;
    const auto min_slots=std::min(256u,req.window*8);
    // Deal with both VRAM cliffs before lowering the placement:
    // preserve full residency, or fit the very first expert bank.
    // Ordinary streamed plans claim the embedding only after finding
    // room for the expert backing and the preferred PLE read strategy.
    if (plan.device_total()>cap && segment.begin==0 && segment.end==blocks &&
        (plan.device_total()-embedding<=cap || plan.device_total()-experts+slot_bytes*min_slots>cap) &&
        sparse_input_boost(req) && std::max(plan.pinned,plan.load_pinned)+embedding<=pinned &&
        host_reserve+std::max(plan.pinned,plan.load_pinned)+embedding<=ram) {
        plan.mapped_input=embedding;
        plan.weights-=embedding;
        plan.pinned+=embedding;
    }
    if (plan.device_total()>cap) {
        if (req.residency==Residency::prefix) {
            plan.transfer=bundle_bytes;
            plan.pinned+=bundle_bytes;
            while (plan.resident>segment.begin && plan.device_total()>cap) {
                --plan.resident;
                plan.weights-=layer_bytes;
                plan.host_weights+=layer_bytes;
            }
        } else {
            plan.weights-=experts;
            plan.resident=segment.begin;
            plan.pinned+=req.window*sizeof(cuda::Routes)+256*sizeof(int);
            if (cpu_decode_slots(req)) plan.pinned+=9*width*sizeof(float);
            require_budget("VRAM",plan.device_total()+slot_bytes*min_slots,cap);
            plan.slots=unsigned((cap-plan.device_total())/slot_bytes);
            require_budget("pinned RAM",plan.pinned+2*slot_bytes,pinned);
            plan.upload_slots=unsigned(std::min<uint64_t>(8,(pinned-plan.pinned)/(2*slot_bytes)));
            plan.pinned+=2*slot_bytes*plan.upload_slots;
            const auto fixed=host_reserve+std::max(plan.pinned,plan.load_pinned+plan.mapped_input);
            const auto available=ram>fixed ? ram-fixed : 0;
            // The original read-only container remains the backing store. Keep
            // whole projections in RAM; never create a second disk image.
            plan.host_weights=std::min(experts,(available/(layer_bytes/3))*(layer_bytes/3));
            plan.disk_weights=experts-plan.host_weights;
        }
    }
    require_budget("VRAM",plan.device_total(),cap);
    require_budget("pinned RAM",plan.pinned,pinned);
    require_budget("RAM",plan.host_weights+host_reserve+plan.pinned,ram);
    return plan;
}

Weights::InputWindow::InputWindow(const std::filesystem::path& path,const Tensor& t,size_t bytes,const std::byte* data)
    : file(data ? nullptr : std::make_unique<BinaryFile>(path)),rows(data),
      offset(t.offset),stride(t.bytes/vocab),order(bytes/stride) {
    std::iota(order.begin(),order.end(),0);
}

// A few MiB of pinned staging replace a permanent input embedding.
// Keep the Q8 codes intact and decode with the original device kernels.
void Weights::read_input(std::span<const int> ids,float* dst,int* tokens,cudaStream_t stream) {
    auto& win=*input_window_;
    win.consumed.wait();
    for (size_t i=0;i<ids.size();++i) {
        if (unsigned(ids[i])>=vocab) throw std::invalid_argument("token id out of range");
        auto* out=locked_.data()+win.stride*i;
        const auto at=win.stride*ids[i];
        if (win.rows) std::memcpy(out,win.rows+at,win.stride);
        else win.file->read(win.offset+at,out,win.stride);
    }
    if (ids.size()==1) cuda::decode_row(input.format,input.data,dst,width,0,stream);
    else {
        cuda::check(cudaMemcpyAsync(tokens,win.order.data(),ids.size_bytes(),cudaMemcpyHostToDevice,stream));
        cuda::decode_rows(input.format,input.data,dst,width,tokens,int(ids.size()),8192,stream);
    }
    win.consumed.record(stream);
}

void Weights::enable_resident_tiles(cuda::Dense& dense,int early) {
    if (!prefix_) return;
    // Qualify the whole guarded model. Partial mixer residency keeps
    // the previous arithmetic across both layer ranges.
    for (int i=0;i<blocks;++i) {
        const auto& l=layers[i];
        const auto& input=i%4==3 ? l.attention.q : l.recurrent.qkvz;
        if (input.format!=cuda::Encoding::Q8x4 || l.projection.format!=cuda::Encoding::Q8x4) return;
        if (i<early) for (auto* m:{&l.attn,&l.ffn})
            if (!m->up.expanded || m->down.format!=cuda::Encoding::Q8_0 || m->up.format!=cuda::Encoding::Q8_0)
                return;
    }
    dense.enable_resident_tiles(*prefix_);
}

void Weights::read(int i,int p,int id,std::byte* dst,unsigned lane) const {
    auto& range=ranges_[i][p];
    if (range.files[0]) range.files[lane]->read(range.offset+id*expert_bytes,dst,expert_bytes);
    else std::memcpy(dst,layers[i].experts[p].data+id*expert_bytes,expert_bytes);
}

Weights::Weights(const Model& m,const Layout& plan,int gpu,const std::function<bool()>& cancelled,
                 const cuda::Dense* dense,const Request& req,bool tile_output)
    : gpu_(plan.weights+plan.projection_bytes),locked_(plan.locked_payload()),
      ram_(std::make_unique_for_overwrite<std::byte[]>((plan.map_bytes?0:plan.host_weights)+plan.host_input)),
      expert_bank(plan.cache_bytes()) {
    // The same layout backs resident layers and the streaming tail.
    std::unordered_map<std::string,View> weights;
    uint64_t host=0,device=0;
    const bool staged=plan.slots && plan.elastic && plan.row_slab && (!plan.map_bytes || plan.host_slots);
    WeightUpload upload(plan.load_pinned,staged && planner::ExpertRates::automatic());
    const bool q6x4=plan.q6x4;
    const auto weight_end=plan.weights+(plan.screen?plan.screen_bytes:0);
    load_progress::Tensors progress(gpu,plan.segment.begin,plan.segment.end);
    if (load_progress::enabled)
        for (const auto& part:m.parts) for (const auto& t:part.tensors)
            if (needed(t.name,plan)) progress.expect(t);
    for (const auto& part : m.parts) {
        if (std::ranges::none_of(part.tensors,[&](const Tensor& t){return needed(t.name,plan);})) continue;
        WeightSource file(part.path,plan.load_readers,plan.slots!=0);
        Readers backing{};
        for (const auto& t : part.tensors) {
            if (!needed(t.name,plan)) continue;
            const int layer=t.name.ends_with("_exps.weight") ? std::stoi(t.name.substr(4)) : -1;
            const bool cpu=layer>=plan.resident;
            const bool preload=cpu && unsigned(layer-plan.resident)<plan.preload;
            auto load=[&](std::byte* dst,bool to_host,std::byte* seed=nullptr) {
                const auto prefix=seed ? plan.seed_per_layer*expert_bytes : 0;
                for (uint64_t n=0;n<t.bytes;) {
                    if (cancelled && cancelled()) throw Cancelled{};
                    const bool mirror=!plan.map_bytes && n<prefix;
                    const auto size=std::min(chunk,(mirror ? prefix : t.bytes)-n);
                    if (mirror) upload.copy(file,t.offset+n,seed+n,size,dst+n);
                    else if (to_host) file.read(t.offset+n,dst+n,size);
                    else upload.copy(file,t.offset+n,dst+n,size);
                    n+=size;
                }
                if (plan.map_bytes && seed)
                    cuda::check(cudaMemcpyAsync(seed,dst,prefix,cudaMemcpyHostToDevice,upload.stream()));
            };
            if (plan.input_tile && t.name=="token_embd.weight") {
                auto* rows=plan.host_input ? ram_.get()+plan.host_weights : nullptr;
                if (rows) load(rows,true);
                input_window_=std::make_unique<InputWindow>(part.path,t,plan.input_tile,rows);
                weights.emplace(t.name,View{locked_.data(),&t});
                progress.submit(t);
                continue;
            }
            if (plan.mapped_input && t.name=="token_embd.weight") {
                auto* rows=locked_.data()+plan.locked_experts();
                load(rows,true);
                weights.emplace(t.name,View{rows,&t});
                progress.submit(t);
                continue;
            }
            auto projection=[&] {
                return t.name.ends_with("gate_exps.weight") ? 0 : t.name.ends_with("up_exps.weight") ? 1 : 2;
            };
            if (cpu && (preload || host>=plan.host_weights)) {
                if (!backing[0]) for (unsigned i=0;i<plan.file_readers;++i) {
                    files_.push_back(std::make_unique<BinaryFile>(part.path));
                    backing[i]=files_.back().get();
                }
                int p=projection();
                ranges_[layer][p]={backing,t.offset};
                weights.emplace(t.name,View{nullptr,&t});
                // A reclaimed expert can always be restored from the same
                // read-only source. No duplicate RAM copy or packing step.
                if (preload) load(expert_bank.data()+(p*plan.slots+(layer-plan.resident)*256)*expert_bytes,false);
                progress.submit(t);
                continue;
            }
            auto& offset=cpu?host:device;
            const bool split=plan.screen && t.name=="output.weight";
            const bool lift=layer>=0 && ((projection()==2 ? plan.lift_down:plan.lift_gates)>>layer&1);
            const auto allocation=bytes(t)+(split?plan.screen_bytes:0)+(lift?24*MiB:0);
            if (offset+allocation>(cpu?plan.host_weights:weight_end))
                throw std::runtime_error("weight plan and shard disagree");
            auto dst=(cpu ? (plan.map_bytes ? locked_.data() : ram_.get()) : gpu_.data())+offset;
            offset+=allocation;
            if (lift) {
                // A 110 MiB bank no longer requires an idle projection cache.
                // Stage half a bank per pass, preserving aligned 8 MiB reads.
                constexpr int batch=1<<19;
                static_assert(batch*110<=cuda::Dense::max_elements*sizeof(float));
                auto* temp=dense->upload_scratch();
                for (uint64_t b=0;b<t.bytes/110;b+=batch) {
                    for (uint64_t i=0;i<batch*110;i+=chunk) {
                        if (cancelled && cancelled()) throw Cancelled{};
                        upload.copy(file,t.offset+b*110+i,temp+i,std::min(chunk,batch*110-i));
                    }
                    cuda::pack_iq3s_tiles(temp,dst+b*134,batch,upload.stream());
                }
                weights.emplace(t.name,View{dst,&t,true});
                progress.submit(t);
                continue;
            }
            if (split) {
                // The projection slab is unused until all uploads complete.
                // Borrow one chunk on the same stream, no peak memory increase.
                constexpr int rows=3072, stride=2048/32*34;
                static_assert(rows*stride<=chunk && vocab%128==0 && width==2048);
                static_assert(cuda::bounded::storage(vocab)==vocab*stride+Layout::screen_bytes);
                auto* temp=gpu_.data()+weight_end;
                for (int first=0;first<vocab;first+=rows) {
                    if (cancelled && cancelled()) throw Cancelled{};
                    const int count=std::min(rows,int(vocab)-first);
                    upload.copy(file,t.offset+first*stride,temp,count*stride);
                    cuda::bounded::pack(temp,dst,vocab,first,count,upload.stream());
                }
                weights.emplace(t.name,View{dst,&t});
                progress.submit(t);
                continue;
            }
            const bool tiled=!cpu && (tiled_q8(t) || (q6x4 && t.name.ends_with("_exps.weight")) ||
                                      (tile_output && t.name=="output.weight" && t.type=="Q8_0"));
            weights.emplace(t.name,View{dst,&t,tiled});
            std::byte* seed=nullptr;
            if (cpu && layer<plan.seed_end() && plan.seed_per_layer) {
                const auto slot=projection()*plan.slots+(layer-plan.resident)*plan.seed_per_layer;
                seed=expert_bank.data()+slot*expert_bytes;
            }
            load(dst,cpu,seed);
            if (tiled) upload.pack(dst,t);
            else if (t.name=="output.weight" && t.type=="Q6_K") {
                static_assert(width==2048 && vocab%16==0);
                cuda::q6_rows::pack(dst,vocab,upload.stream());
            }
            progress.submit(t);
        }
    }
    const auto schedule=prefill_schedule(req);
    const auto first=schedule.at(plan.segment.begin);
    const auto normal=schedule.at(blocks).dense;
    if (dense && first.dense!=normal) prefix_=std::make_unique<cuda::Dense>(*dense,first);
    auto local=[&](int layer) -> const cuda::Dense* {
        return schedule.at(layer).dense==normal ? dense : prefix_.get();
    };
    auto* dst=gpu_.data()+weight_end;
    for (auto [t,size,short_fp32]:plan.projections) {
        auto& view=weights.at(t->name);
        const auto enc=view.tiled?cuda::Encoding::Q8x4:cuda::encoding(t->type);
        const auto* backend=local(std::stoi(t->name.substr(4)));
        backend->retain(enc,view.data,dst,int(t->dims[0]),int(t->dims[1]),upload.stream(),short_fp32);
        if (short_fp32) view.short_fp32=reinterpret_cast<const float*>(dst);
        else view.expanded=dst;
        dst+=size;
    }
    for (const auto* t:plan.verify_inputs) {
        auto& view=weights.at(t->name);
        const bool dot=plan.q5_row_bytes==cuda::q5_dot_row;
        (dot ? cuda::cache_q5_dot : cuda::cache_q5)(view.data,dst,int(t->dims[1]),upload.stream());
        view.verify=dst;
        // DP4A needs GDN scratch and is dispatched by the recurrent stage.
        view.verify_mask=dot ? 0 : plan.q5_mask;
        dst+=t->dims[1]*plan.q5_row_bytes;
    }
    Bind root(weights,dense);
    if (plan.input) input=root.matrix("token_embd",width,vocab);
    if (plan.segment.end==blocks) {
        output={root.matrix("output",width,vocab)};
        if (plan.screen) output.layout=Vocabulary::Layout::split_q8;
        else if (output.format==cuda::Encoding::Q6_K) output.layout=Vocabulary::Layout::packed_q6;
        head=root.mixer("output_hc_",true);
    }
    if (plan.segment.owns(1)) {
        Bind p(weights,local(1),"blk.1.ple_");
        ple={p.matrix("key",2048,8192),p.matrix("value",2048,2048),
             p.vec("norm_key.weight",8192),p.vec("norm_query.weight",8192),p.vec("norm_conv.weight",8192),
             p.get("conv1d.weight",{4,8192},"F16").data};
    }
    for (int i=plan.segment.begin;i<plan.segment.end;++i) {
        auto& layer=layers[i];
        Bind b(weights,local(i),"blk."+std::to_string(i)+".");
        layer.attn=b.mixer("hc_attn_");
        layer.ffn=b.mixer("hc_ffn_");
        if (req.matmul==MatmulMode::tiled)
            layer.attn.hc_candidate=layer.ffn.hc_candidate=cuda::hc_candidate::split8;
        if (i%4==3) {
            layer.attention={b.matrix("attn_q",2048,8192),b.matrix("attn_k",2048,512),
                             b.matrix("attn_v",2048,512),b.vec("attn_q_norm.weight",256),
                             b.vec("attn_k_norm.weight",256)};
            if (plan.indexed) {
                auto& a=layer.attention;
                a.iq=b.matrix("indexer.q_proj",2048,512);
                a.ik=b.matrix("indexer.k_proj",2048,128);
                a.inq=b.vec("indexer.q_norm.weight",128);
                a.ink=b.vec("indexer.k_norm.weight",128);
            }
            layer.projection=b.matrix("attn_output",4096,2048);
            if (layer.projection.format==cuda::Encoding::Q6_K) layer.projection.verify_mask=plan.q6_mask;
        } else {
            auto conv=b.get("ssm_conv1d.weight",{4,8192},"F32");
            layer.recurrent={b.matrix("attn_qkv_gate",2048,12288),b.matrix("ssm_beta_alpha",2048,64),
                             reinterpret_cast<const float*>(conv.data),b.vec("ssm_a",32),
                             b.vec("ssm_dt.bias",32),b.vec("ssm_norm.weight",128)};
            layer.projection=b.matrix("ssm_out",4096,2048);
        }
        layer.router=b.matrix("ffn_gate_inp",2048,256);
        layer.shared_router={reinterpret_cast<const std::byte*>(b.vec("ffn_gate_inp_shexp.weight",2048)),
                             cuda::Encoding::F32,2048,1};
        layer.experts={b.matrix("ffn_gate_exps",2048,512,true),b.matrix("ffn_up_exps",2048,512,true),
                       b.matrix("ffn_down_exps",512,2048,true)};
        if (plan.mma_gates>>i&1) for (int j=0;j<2;++j) {
            const auto& bank=layer.experts[j];
            cuda::pack_iq_mma(bank.format,bank.data,dst,upload.stream());
            layer.gate_panel[j]=dst;
            dst+=256*cuda::iq_mma_expert_bytes;
        }
        layer.shared={b.matrix("ffn_gate_shexp",2048,512),b.matrix("ffn_up_shexp",2048,512),
                      b.matrix("ffn_down_shexp",512,2048)};
    }
    for (auto [i,ffn,rows]:plan.verify_mixers) {
        auto& mixer=ffn ? layers[i].ffn : layers[i].attn;
        cuda::pack_hc_verify(mixer.down.data,mixer.up.data,dst,upload.stream());
        mixer.verify_panel=dst;
        mixer.verify_mask=rows;
        dst+=cuda::hc_verify_bytes;
    }
    upload_gbps=upload.finish();
}
}
