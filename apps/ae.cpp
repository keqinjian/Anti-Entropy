#include "bonsai/runtime.hpp"
#include "codec/ple.hpp"
#include "flash/experts.hpp"
#include "flash/profile.hpp"
#include "flash/runtime.hpp"
#include "execution/engine.hpp"
#include "model/stq.hpp"
#include "cli_runtime.hpp"
#include "planner/vram.hpp"
#ifdef AE_SERVER
#include "core/load_progress.hpp"
#include "server/server.hpp"
#include <chrono>
#include <mutex>
#include <cstdlib>
#include <thread>
#endif
#include <algorithm>
#include <charconv>
#include <cmath>
#include <csignal>
#include <fstream>
#include <iostream>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif
#ifdef AE_SERVER
#include "bunny.hpp"
#include "server/replicas.hpp"
#endif

namespace {
using namespace ae;

void print_stq_compat(const stq::Container& pack) {
    const auto experts=stq::qwen4_w18(pack);
    for (const char* name:{"meta","dense","dense.index","gguf","tokenizer/vocab.json","tokenizer/merges.txt"})
        if (!pack.at(name).bytes) throw std::runtime_error("empty Basalt section: "+std::string(name));
    std::cout << R"({"schema":1,"kind":"stq_weight_compat","format":"basalt","version":2,"parts":1)"
              << R"(,"metadata_only":true,"runtime_verified":false,"status":"unsupported","variant":null)"
              << R"(,"profile":"qwen4_stq4_w18","expert_layout":8,"expert_layers":40,"experts_per_layer":256)"
              << R"(,"expert_bytes":)" << experts.bytes << R"(,"file_bytes":)" << pack.bytes()
              << R"(,"section_count":)" << pack.sections().size() << R"(,"section_bytes":{)";
    bool first=true;
    for (const char* name:{"experts","dense","dense_i8","head_i8","hc_fp8","gguf","dflash2",
                           "mtp/dense","mtp/experts","mtp/draft_vocab","vision/mmproj"}) {
        if (!pack.contains(name)) continue;
        if (!first) std::cout << ',';
        first=false;
        std::cout << '"' << name << "\":" << pack.at(name).bytes;
    }
    std::cout << R"(},"note":"Use the experimental ae_stq runner for Qwen4 STQ inference. The standard server does not load STQ."})" << '\n';
}

template<class T=unsigned>
T number(std::string_view s) {
    T n;
    auto r=std::from_chars(s.data(),s.data()+s.size(),n);
    if (r.ec!=std::errc{} || r.ptr!=s.data()+s.size())
        throw std::runtime_error("invalid number: "+std::string(s));
    return n;
}

using ae::cli::interrupted;

struct Selection {
    std::string goal;
    bool projection_limit=false,explicit_codec=false,window_only=false;
    std::string matrix;
    std::optional<MatmulMode> boost;
    std::filesystem::path flash_profile;
    Tuning tune;
#ifdef AE_SERVER
    bunny::Profile profile;
    std::vector<server::ReplicaSpec> replicas;
    bool flash_duet=false, parallel_set=false, project_draft=false, http_keep_alive=false;
#endif
    void resolve_math(qwen::Request& r,const Model& model,const Host& host,const Limits& limits) {
#ifdef AE_CUBLAS
        boost=boost_matmul(model,host,limits,r);
#endif
        if (matrix!="boost") return;
        if (!tune.sgemm && !r.sgemm)
            throw std::invalid_argument("--matmul boost conflicts with --no-sgemm");
        if (!boost) {
            for (int id:limits.gpus) {
                const auto* gpu=host.device(id);
                if (!gpu) throw std::invalid_argument("requested GPU not available");
                if (!supports_matmul_mode(gpu->sm,MatmulMode::staged))
                    throw std::invalid_argument("Pascal (SM60/61) requires --matmul strict; Boost is unsupported");
            }
            if (r.prefill_helper)
                throw std::invalid_argument("Boost prefill helper needs cuBLAS and a compatible Qwen4 group. Check ae devices and ae --help-matmul.");
            throw std::invalid_argument("boost requires cuBLAS and a compatible GPU plan. See ae --help-matmul.");
        }
        r.matmul=*boost;
        r.sgemm=true;
        r.auto_codec=!explicit_codec && *boost!=MatmulMode::flash_iq;
        if (!projection_limit && (boost==MatmulMode::guarded || r.prefill_helper))
            r.projection_cache=UINT64_MAX;
        // An automatic 4K tile can evict the entire working set on a
        // small card. Price it after the server reserves its host memory.
        window_only=tune.window && goal.empty() && *boost!=MatmulMode::flash_iq &&
                    limits.gpus.size()==1 && r.parallel==1 && r.residency==qwen::Residency::automatic;
        if (!window_only && tune.window && (goal.empty() || r.prefill_helper)) {
            r.window=std::min(4096u,r.context);
            tune.window=false;
        }
    }
    void apply(qwen::Request& r,const Model& model,const Host& host,const Limits& limits) const {
        if (goal.empty() && !window_only) return;
#ifdef AE_CUDA
        auto objective=goal.empty() || goal=="balanced" ? Goal::balanced : goal=="decode" ? Goal::decode :
            goal=="prefill" ? Goal::prefill : goal=="ttft" ? Goal::ttft :
            goal=="throughput" ? Goal::throughput :
            throw std::invalid_argument("expected balanced, decode, prefill, ttft or throughput");
        constexpr Tuning tile{.mtp=false,.lookup=false,.sgemm=false,.batch=false,.slice=false};
        r=recommend(model,host,limits,std::move(r),objective,goal.empty() ? tile : tune);
#else
        throw std::runtime_error("strategy selection needs the AE_CUDA build");
#endif
    }
};

void run_option(qwen::Request& r,const std::string& key,const std::string& v) {
    if (key=="--max-tokens") r.max_tokens=number(v);
    else if (key=="--context") r.context=number(v);
    else if (key=="--parallel") r.parallel=number(v);
    else if (key=="--codec-policy") r.codec_policy=parse_codec_policy(v);
    else if (key=="--handoff") r.handoff=codec::parse_transfer(v);
    else if (key=="--lookup") r.lookup=number(v);
    else if (key=="--mtp") {
        r.adaptive_mtp=v=="auto";
        r.mtp=r.adaptive_mtp?2:number(v);
    }
    else if (key=="--window") r.window=number(v);
    else if (key=="--split") r.split=number(v);
    else if (key=="--stage-cut") r.stage_cuts.push_back(number(v));
    else if (key=="--stream-owner") r.stream_owner=number(v);
    else if (key=="--prefill-cut") r.prefill_cuts.push_back(number(v));
    else if (key=="--cpu-experts") r.cpu_experts=number(v);
    else if (key=="--residency") {
        if (v=="prefix") r.residency=qwen::Residency::prefix;
        else if (v=="lru") r.residency=qwen::Residency::lru;
        else if (v=="auto") r.residency=qwen::Residency::automatic;
        else throw std::runtime_error("expected auto, prefix or lru");
    }
    else if (key=="--temperature") r.sampling.temperature=number<float>(v);
    else if (key=="--top-p") r.sampling.top_p=number<float>(v);
    else if (key=="--top-k") r.sampling.top_k=number(v);
    else if (key=="--seed") r.sampling.seed=number(v);
    else if (key=="--ple-source") {
        if (v=="map") r.ple_source=qwen::PleSource::map;
        else if (v=="file") r.ple_source=qwen::PleSource::file;
        else if (v=="auto") r.ple_source=qwen::PleSource::automatic;
        else throw std::runtime_error("expected PLE source auto, map or file");
    }
    else if (key=="--ple" && (v=="expanded" || v=="compact")) r.compact=v=="compact";
    else if (key=="--effort") r.effort=qwen::parse_effort(v);
    else if (key=="--tokens") {
        std::istringstream in(v);
        for (std::string item;std::getline(in,item,',');) r.ids.push_back(int(number(item)));
        if (r.ids.empty()) throw std::runtime_error("supply comma-separated input ids");
    } else throw std::runtime_error("invalid option: "+key);
}

void trace_top(std::span<const float> logits,int token) {
    std::array<int,5> ids{};
    std::vector<int> all(logits.size());
    std::iota(all.begin(),all.end(),0);
    std::partial_sort_copy(all.begin(),all.end(),ids.begin(),ids.end(),
                           [&](int a,int b){ return logits[a]>logits[b]; });
    double peak=logits[ids[0]], mass=0;
    for (float x : logits) mass+=std::exp(x-peak);
    std::cerr << "{\"token\":" << token << ",\"top_logprobs\":[";
    for (size_t j=0;j<ids.size();++j) {
        auto id=ids[j];
        std::cerr << (j?",":"") << '[' << id << ',' << logits[id]-peak-std::log(mass) << ']';
    }
    std::cerr << "]}\n";
}

void report_plan(const qwen::Plan& p,const qwen::Request& r,const Selection& selection,
                 const Model& model,std::string_view model_id,std::string_view flash_mode={},
                 flash::DuetPlan duet={},std::ostream& sink=std::cerr) {
    const auto checkpoint=flash::checkpoint_capacity(p);
    const auto history=planner::kv_cost(p);
    auto boost=selection.boost;
    if (boost==MatmulMode::flash_iq && (!flash::iq_placement(p) || (!p.sgemm && !selection.tune.sgemm)))
        boost.reset();
    std::ostringstream out;
    out << "{\"parallel\":" << (duet.host_bytes ? 2 : p.parallel) << ",\"graph\":" << (p.graph?"true":"false") << ",\"resident_expert_layers\":" << p.resident
              << ",\"goal\":" << quote(selection.goal.empty()?"manual":selection.goal)
              << ",\"model_id\":" << quote(model_id)
#ifdef AE_SERVER
              << ",\"project_draft\":" << (selection.project_draft?"true":"false")
#endif
              << ",\"matmul\":" << quote(p.cpu_int8 ? "cpu-int8" : matmul_name(p.matmul))
              << ",\"boost_prefix\":" << (p.matmul==MatmulMode::guarded ? std::to_string(r.boost_prefix) : "null")
              << ",\"boost_attention\":" << (p.matmul==MatmulMode::guarded ? quote(r.fast_attention ? "fast" : "default") : "null")
              << ",\"boost_matmul\":" << (boost ? quote(matmul_name(*boost)) : "null")
              << ",\"codec_policy\":" << quote(codec_policy_name(p.codec_policy))
              << ",\"handoff\":" << quote(codec::transfer_name(p.handoff));
    if (p.effective_vram)
        out << ",\"effective_vram_bytes\":" << p.effective_vram << ",\"effective_ram_bytes\":" << p.effective_ram;
    if (model_id=="qwen4-35b-a3b")
        out << ",\"variant\":" << quote(p.variant)
            << ",\"weight_profile\":" << quote(p.mixed ? "mixed_iq" : "uniform_q6");
    out << ",\"codec_decision\":" << quote(p.codec_decision)
              << ",\"sgemm\":" << (p.sgemm?"true":"false") << ",\"prefill_slice\":" << r.prefill_slice
              << ",\"context_per_lane\":" << p.context << ",\"per_lane_bytes\":" << p.per_lane_bytes
              << ",\"kv_format\":" << quote(p.kv_description())
              << ",\"kv_fp16_layers\":" << p.kv_half_layers
              << ",\"kv_i8_layers\":" << p.kv_i8_layers
              << ",\"kv_layers\":" << p.kv_layers
              << ",\"kv_bytes\":" << history.bytes << ",\"kv_f32_bytes\":" << history.fp32
              << ",\"kv_risk\":" << history.risk
              << ",\"kv_prefix_tokens\":" << (p.kv_prefix8 ? kv_prefix : 0)
              << ",\"kv_fp16_prefix_tokens\":" << (p.kv_prefix16 ? kv_prefix : 0)
              << ",\"expert_cache_bytes\":" << p.expert_cache_bytes
              << ",\"expert_work_bytes\":" << p.expert_work_bytes
              << ",\"expert_full_bytes\":" << p.expert_full_bytes
              << ",\"kv_pool_tokens\":" << p.kv_pool_tokens << ",\"kv_pool_bytes\":" << p.kv_pool_bytes
              << ",\"flash_turn_cache\":" << (p.flash_turn_cache?"true":"false")
              << ",\"document_slots\":" << p.document_slots
              << ",\"document_bytes\":" << p.document_bytes
              << ",\"flash_checkpoint_bytes\":" << p.flash_checkpoint_bytes
              << ",\"flash_checkpoint_full_bytes\":" << checkpoint.full_bytes
              << ",\"flash_checkpoint_tokens\":" << checkpoint.tokens
              << ",\"flash_rt_context_max\":" << (flash::matches(model)?flash::rt_context_limit:0)
              << ",\"flash_rt_sampling\":" << (flash::matches(model)?"true":"false")
              << ",\"flash_rt_max_proposals\":" << p.flash_rt_max_proposals
              << ",\"flash_packed_experts\":" << (p.flash_packed_experts?"true":"false")
              << ",\"flash_ahead\":" << (p.flash_ahead?"true":"false")
              << ",\"flash_draft_bytes\":" << p.flash_draft_bytes
              << ",\"flash_fused_fp32\":" << (p.codec_policy==CodecPolicy::phase_fused ? "true" : "false")
              << ",\"flash_prefill_split\":" << p.flash_prefill_split
              << ",\"flash_preload_bytes\":" << p.flash_preload_bytes
              << ",\"attention_scratch_bytes\":" << p.attention_scratch_bytes
              << ",\"projection_cache_bytes\":" << p.projection_cache_bytes
              << ",\"hc_verify_bytes\":" << p.hc_verify_bytes
              << ",\"iq_lift_bytes\":" << p.iq_lift_bytes
              << ",\"dflash_reserve_bytes\":" << p.dflash_reserve
              << ",\"iq_mma_bytes\":" << p.iq_mma_bytes
              << ",\"measured_prefill_bytes\":" << p.measured_prefill_bytes
              << ",\"estimated_prefill_saved_us\":" << p.saved_window_us
              << ",\"estimated_verify_saved_us\":" << p.saved_verify_us
              << ",\"q5_verify_bytes\":" << p.q5_verify_bytes
              << ",\"winner_bytes\":" << p.winner_bytes
              << ",\"prefill_buffer_bytes\":" << p.prefill_buffer_bytes
              << ",\"mtp_max\":" << p.mtp << ",\"lookup_max\":" << p.lookup
              << ",\"qwen_lookup_limit\":" << (r.replay?8:qwen::lookup_limit)
              << ",\"adaptive_mtp\":" << (p.adaptive_mtp?"true":"false")
              << (p.mtp_cost?",\"mtp_cost\":true":"")
              << ",\"duplex\":" << (p.duplex?"true":"false")
              << ",\"share_prefix\":" << (p.share_prefix?"true":"false")
              << ",\"batch_verify\":" << (r.batch_verify?"true":"false")
              << ",\"batch_decode\":" << (p.batch_decode?"true":"false") << ",\"prefix_cache\":" << (p.prefix_cache?"true":"false")
              << ",\"vram_bytes\":" << p.device_bytes << ",\"state_and_work_bytes\":" << p.workspace+duet.host_bytes
              << ",\"host_weights\":" << p.host_weights << ",\"pinned_bytes\":" << p.pinned
              << ",\"peak_pinned_bytes\":" << p.pinned_peak
              << ",\"peak_host_bytes\":" << p.peak_host_bytes
              << ",\"expert_cache_slots\":" << p.slots << ",\"decode_extra_slots\":" << p.decode_extra_slots
              << ",\"expert_down_slots\":" << p.expert_down_slots
              << ",\"cpu_gate_slots\":" << p.cpu_gate_slots << ",\"cpu_gate_workers\":" << p.cpu_gate_workers
              << ",\"cpu_upload_workers\":" << p.cpu_upload_workers
              << ",\"mapped_expert_bytes\":" << p.mapped_weights
              << ",\"mapped_embedding_bytes\":" << p.mapped_embedding
              << ",\"file_embedding_bytes\":" << p.file_embedding
              << ",\"embedding_staging_bytes\":" << p.embedding_staging
              << ",\"adaptive_layers\":" << p.adaptive_layers
              << ",\"elastic_slots\":" << p.elastic_slots << ",\"preload_layers\":" << p.preload_layers
              << ",\"ssd_backing_bytes\":" << p.disk_weights
              << ",\"prefill_window\":" << p.window << ",\"max_expert_h2d_per_step\":" << p.expert_h2d
              << ",\"ple_cache_bytes\":" << p.ple_cache_bytes
              << ",\"ple_mapping_bytes\":" << p.ple_mapping_bytes
              << ",\"ple_h2d_per_step\":" << p.ple_h2d << ",\"stages\":[";
    for (size_t i=0;i<p.stages.size();++i) {
        auto& st=p.stages[i];
        out << (i?",":"") << "{\"gpu\":" << st.device << ",\"begin\":" << st.begin << ",\"end\":" << st.end
                  << ",\"bytes\":" << st.bytes << ",\"slots\":" << st.slots << ",\"graph\":" << (st.graph?"true":"false")
                  << ",\"shared_branch\":" << (st.shared_branch?"true":"false")
                  << ",\"decode_extra_slots\":" << st.decode_extra_slots
                  << ",\"kv_loan_slots\":" << st.kv_loan_slots
                  << ",\"iq_prefill\":" << (st.iq_prefill?"true":"false");
        if (st.sm) out << ",\"sm\":" << st.sm;
        if (st.iq_prefill) out << ",\"expert_mma\":" << quote(st.sm==70 ? "m8n8k4" : "m16n8k16");
        if (st.cold_bytes) out<<",\"cold_bytes\":"<<st.cold_bytes;
        if (st.host_slots) out<<",\"host_slots\":"<<st.host_slots<<",\"pinned_slots\":"<<st.pinned_slots
                              <<",\"host_cache_bytes\":"<<st.host_cache_bytes;
        out<<"}";
    }
    out << ']';
    if (std::ranges::any_of(p.stages,[](auto& stage){return stage.cold_bytes!=0;}))
        out<<",\"expert_probe\":\""<<(flash::matches(model) || p.mixed ? "iq3" : "q6")<<"\"";
    if (bonsai::is_27b(model)) out<<",\"has_nextn\":"<<(bonsai::has_nextn(model)?"true":"false");
    if (flash::matches(model)) out<<",\"flash_parallel_decode\":"<<(p.flash_parallel_decode?"true":"false")
                                <<",\"cpu_int8\":"<<(p.cpu_int8?"true":"false");
#ifdef AE_SERVER
    if (selection.flash_duet)
        out<<",\"flash_duet\":"<<(duet.host_bytes ? "true" : "false")
           <<",\"flash_duet_reason\":"<<quote(duet.reason)
           <<",\"runtime_submitters\":1,\"flash_duet_extra_bytes\":"<<duet.host_bytes
           <<",\"flash_duet_peer_tokens\":"<<duet.peer_tokens<<",\"flash_duet_peer_prompt\":"<<duet.peer_prompt;
    if (duet.host_bytes && p.flash_duet_splits[1]) {
        const auto [owner,guest]=p.flash_duet_splits;
        out<<",\"flash_duet_splits\":["<<(owner ? int(owner) : p.stages.front().end)<<','<<guest<<']';
    }
#endif
    if (r.history_repair) out<<",\"history_repair\":"<<r.history_repair;
    if (p.prefill_helper) {
        const auto& h=*p.prefill_helper;
        out<<",\"prefill_helper\":{\"gpu\":"<<h.device<<",\"layers\":"<<h.end
           <<",\"bytes\":"<<h.bytes<<",\"minimum_tokens\":"<<p.helper_minimum(false)
           <<",\"while_decoding_minimum\":"<<p.helper_minimum(true)
           <<",\"min_step\":"<<(p.helper_floor?p.helper_floor:p.window)
           <<",\"parallel_load\":"<<(p.parallel_load?"true":"false");
        auto numbers=[&](const char* key,const auto& values) {
            out<<",\""<<key<<"\":[";
            for (size_t i=0;i<values.size();++i) out<<(i?",":"")<<values[i];
            out<<']';
        };
        numbers("work_prefix",p.helper_work);
        numbers("cut_limits",p.helper_limits);
        if (!p.extra_helpers.empty()) {
            out<<",\"following\":[";
            bool comma=false;
            for (const auto& stage:p.extra_helpers) {
                if (comma) out<<',';
                out<<"{\"gpu\":"<<stage.device<<",\"begin\":"<<stage.begin
                   <<",\"end\":"<<stage.end<<",\"bytes\":"<<stage.bytes<<'}';
                comma=true;
            }
            out<<']';
        }
        out<<'}';
    }
    if (!flash_mode.empty()) out<<",\"flash_profile\":"<<quote(flash_mode);
    out << '}';
#ifdef AE_SERVER
    if (selection.profile) {
        sink << selection.profile.report(out.str()) << '\n';
        return;
    }
#endif
    sink << out.str() << '\n';
}

void trace_tokens(std::string_view kind,std::span<const int> ids) {
    std::ostringstream text;
    text << "{\"" << kind << "_ids\":[";
    for (size_t i=0;i<ids.size();++i) text << (i?",":"") << ids[i];
    std::cerr << text.str() << "]}\n";
}

// Byte BPE may split a character between tokens. Keep the unfinished suffix
// together for the Windows console, including when output stops at a limit.
class TextStream {
    std::string pending;
public:
    void operator()(std::string_view piece) {
        pending.append(piece);
        size_t end=pending.size();
        if (!end) return;
        size_t lead=end-1;
        while (lead && (pending[lead]&0xc0)==0x80) --lead;
        unsigned char c=pending[lead];
        size_t required=c>=0xf0 ? 4 : c>=0xe0 ? 3 : c>=0xc0 ? 2 : 1;
        if (end-lead<required) end=lead;
        if (end) std::cout.write(pending.data(),end).flush();
        pending.erase(0,end);
    }
    void finish() { if (!pending.empty()) std::cout << "\xef\xbf\xbd"; }
};

int infer(const Model& model,const Host& host,const Limits& limits,const qwen::Request& request,
          const Selection& selection,bool trace,bool trace_ids,bool trace_output) {
    const auto model_id=features(model).id;
    cli::catch_interrupt();
    TextStream text;
    qwen::Callbacks cb;
    cb.emit=std::ref(text);
    std::optional<flash::ProfileFile> file;
    if (!selection.flash_profile.empty())
        file.emplace(selection.flash_profile,model,host,limits,request);
    cb.on_plan=[&](const auto& p) {
        report_plan(p,request,selection,model,model_id,!file ? "" : file->prior() ? "measured" :
                    request.plan_only ? "hardware" : "collect");
    };
    cb.cancelled=[] { return interrupted!=0; };
    if (trace || trace_ids) cb.on_input=[](auto ids) { trace_tokens("input",ids); };
    if (trace) cb.on_sample=trace_top;
    flash::Profile sample;
    auto stats=file ? flash::Runtime(model,host,limits,file->prior()).run(request,cb,file->prior()?nullptr:&sample)
                    : infer_once(model,host,limits,request,cb);
    text.finish();
    if (request.plan_only) return 0;
    if (file && !file->prior() && stats.reason!="cancelled") {
        if (sample.prompt>=2*sample.window) file->save(sample);
        else std::cerr<<"{\"flash_profile_skipped\":\"need two full prefill windows\"}\n";
    }
    if (trace_output) trace_tokens("output",stats.generated);
    auto count=stats.generated.size();
    std::cout << '\n';
    std::cerr << "{\"finish\":" << quote(stats.reason) << ",\"prompt_tokens\":" << stats.prompt_tokens
              << ",\"sampled_tokens\":" << count << ",\"load_ms\":" << stats.load_ms
              << ",\"prefill_tps\":";
    if (stats.prompt_ms>0) std::cerr << (stats.prompt_tokens-stats.cached_tokens)*1000.0/stats.prompt_ms;
    else std::cerr << "null";
    std::cerr << ",\"ttft_ms\":";
    if (count) std::cerr << stats.first_ms;
    else std::cerr << "null";
    std::cerr << ",\"decode_tps\":";
    if (count>1) std::cerr << (count-1)*1000.0/stats.decode_ms;
    else std::cerr << "null";
    if (const auto& t=stats.flash_triple; t.batches)
        std::cerr << ",\"flash_triple\":{\"batches\":" << t.batches << ",\"proposed\":" << 2*t.batches
                  << ",\"first\":" << t.first << ",\"both\":" << t.both
                  << ",\"accepted\":" << t.first+t.both << ",\"repaired\":" << t.batches-t.both << '}';
    std::cerr << ",\"proposed\":" << stats.proposed << ",\"accepted\":" << stats.accepted
              << ",\"lookup_proposed\":" << stats.lookup_proposed << ",\"lookup_accepted\":" << stats.lookup_accepted
              << ",\"lookup_batches\":" << stats.lookup_batches
              << ",\"verify_batches\":" << stats.verified_batches << ",\"replayed\":" << stats.replayed << ",\"repaired\":" << stats.repaired
              << ",\"screened_rows\":" << stats.screened_rows
              << ",\"ple_rows\":" << stats.row_reads << ",\"ple_hits\":" << stats.row_hits
              << ",\"cpu_picks\":" << stats.cpu_picks
              << ",\"expert_cpu_prefill\":" << stats.host_experts.experts
              << ",\"expert_cpu_rows\":" << stats.host_experts.rows
              << ",\"expert_cpu_single\":" << stats.host_experts.single
              << ",\"expert_cpu_wire_bytes\":" << stats.host_experts.wire
              << ",\"cpu_gate_batches\":" << stats.cpu_gate_batches << ",\"cpu_gate_late\":" << stats.cpu_gate_late
              << ",\"qsa_interval_rows\":" << stats.qsa_interval_rows
              << ",\"expert_prefill_bytes\":" << stats.expert_prefill
              << ",\"expert_host_hit_bytes\":" << stats.expert_host_hits
              << ",\"expert_prefetch_bytes\":" << stats.expert_prefetch
              << ",\"expert_down_hits\":" << stats.expert_down_hits
              << ",\"expert_shadow_bytes\":" << stats.expert_shadow
              << ",\"expert_panel_bytes\":" << stats.panels.bytes
              << ",\"expert_panel_reuse_bytes\":" << stats.panels.reuse
              << ",\"expert_promoted_bytes\":" << stats.panels.promoted
              << ",\"expert_miss_layers\":" << stats.expert_misses << ",\"expert_stream_layers\":" << stats.expert_layers
              << ",\"expert_device_layers\":" << stats.expert_device_layers
              << ",\"decoding_on_arrival\":" << (stats.prefill_relay.decoding_on_arrival?"true":"false")
              << ",\"handoff_bytes\":" << stats.prefill_relay.bytes << ",\"handoff_wire_bytes\":" << stats.prefill_relay.wire
              << ",\"handoff_ms\":" << stats.prefill_relay.copy_ms
              << ",\"prefill_step\":" << stats.prefill_relay.window
              << ",\"relay_tokens\":" << stats.prefill_relay.relay_tokens
              << ",\"relay_ms\":" << stats.prefill_relay.relay_ms
              << ",\"prefix_stage_ms\":" << stats.prefill_relay.send_ms << ",\"suffix_stage_ms\":" << stats.prefill_relay.receive_ms
              << ",\"helper_stages_ms\":[";
    for (size_t i=0;i<stats.prefill_relay.helper_ms.size();++i)
        std::cerr << (i?",":"") << stats.prefill_relay.helper_ms[i];
    std::cerr << "],\"prefill_expert_rows\":{\"fp32\":" << stats.prefill_experts.fp32
              << ",\"f16\":" << stats.prefill_experts.f16 << ",\"i8\":" << stats.prefill_experts.i8
              << ",\"i8x2\":" << stats.prefill_experts.i8x2 << ",\"i8x3\":" << stats.prefill_experts.i8x3 << ",\"i8x4\":" << stats.prefill_experts.i8x4
              << ",\"flash_iq\":" << stats.prefill_experts.flash_iq << "},\"flash_iq_down_rows\":" << stats.flash_iq_down_rows
              << ",\"expert_h2d_bytes\":" << stats.expert_bytes << "}\n";
    return stats.reason=="cancelled"?130:0;
}

#ifdef AE_SERVER
int serve_model(std::chrono::steady_clock::time_point load_start,
                Model& model,const auto& paths,Host host,const Limits& limits,qwen::Request settings,
                Selection selection,int port,const std::string& name,const std::filesystem::path& reader,
                const std::filesystem::path& mmproj,unsigned image_tokens) {
    auto options=cli::local_options(port,settings.plan_only);
    if (!settings.prompt.empty() || !settings.ids.empty() || settings.plain)
        throw std::invalid_argument("use ae run for command-line prompts");
    if (!selection.replicas.empty() && (selection.profile || selection.flash_duet ||
        !selection.flash_profile.empty() || !selection.goal.empty() || !selection.tune.window ||
        !reader.empty() || !mmproj.empty()))
        throw std::invalid_argument("replicas require explicit text settings and per-group windows");
    options.http_keep_alive=selection.http_keep_alive;
    options.max_tokens=settings.max_tokens;
    options.features=features(model);
    if (!options.features.server) throw std::invalid_argument("This model supports ae run and C++ only.");
    options.model=name.empty()?std::string(options.features.id):name;
    options.parallel=settings.parallel;
    options.project_draft=selection.project_draft;
    if (options.project_draft && (settings.prefix_cache || !selection.replicas.empty()))
        throw std::invalid_argument("--experimental-project-draft requires --no-prefix-cache and no replicas");
    options.context=settings.context;
    options.kv_pool_tokens=settings.kv_pool_tokens;
    options.vision_reader=reader;
    options.mmproj=mmproj;
    options.image_tokens=image_tokens;
    options.effort=settings.effort;
    options.matmul=settings.matmul;
    options.boost_prefix=settings.boost_prefix;
    options.fast_attention=settings.fast_attention;
    options.cpu_int8=settings.cpu_int8;
    options.sampling=settings.sampling;
    if (!reader.empty() && limits.cores<2) throw std::invalid_argument("the vision reader requires two CPU cores");
    // Publish only a fully loaded plan. A runtime can reduce the requested
    // checkpoint budget or choose a different adaptive draft depth.
    std::mutex plan_mutex;
    server::RuntimeFeatures planned{},active{};
    std::optional<bool> duet_enabled;
    std::uint64_t duet_ram=0;
    options.active_features=[&] { std::lock_guard lock(plan_mutex); return active; };
    qwen::Callbacks cb;
    cb.on_plan=[&](const auto& p) {
        if (options.project_draft && (!p.mtp || !p.lookup))
            throw std::invalid_argument("Project drafts require active MTP and lookup.");
        const auto checkpoint=flash::checkpoint_capacity(p);
    const auto history=planner::kv_cost(p);
        planned={p.mtp,p.lookup,p.adaptive_mtp,p.batch_decode,settings.batch_verify,
                 p.flash_checkpoint_bytes,checkpoint.full_bytes,checkpoint.tokens};
        planned.mtp_cost=p.mtp_cost;
        const auto duet=selection.flash_duet ? flash::duet_plan(p,limits.cores,duet_ram) : flash::DuetPlan{};
        const bool enabled=duet.host_bytes!=0;
        if (duet_enabled && *duet_enabled!=enabled)
            throw std::runtime_error("Flash duet capacity changed. Restart the service.");
        duet_enabled=enabled;
        planned.flash_duet_peer_tokens=duet.peer_tokens;
        planned.flash_duet_peer_prompt=duet.peer_prompt;
        report_plan(p,settings,selection,model,options.features.id,selection.flash_profile.empty()?"":"measured",duet);
    };
    cb.cancelled=[] { return interrupted!=0; };
    auto available=[&](const Host& h) {
        auto budget=limits;
        if (!reader.empty()) {
            constexpr auto vision_reserve=2048*MiB;
            budget.ram=std::min(limits.ram,h.free_ram);
            if (budget.ram<=vision_reserve) throw std::invalid_argument("vision requires 2 GiB host headroom");
            budget.ram-=vision_reserve;
        }
        if (options.project_draft) {
            // Up to 65 authenticated accounts, four 48 KiB passages each,
            // plus snapshots still held by the bounded HTTP worker pool.
            budget.ram=std::min(budget.ram,h.free_ram);
            if (budget.ram<=16*MiB) throw std::invalid_argument("Project drafts require 16 MiB of host headroom.");
            budget.ram-=16*MiB;
        }
        return budget;
    };
    const auto initial=settings;
    auto select=[&](Host& h,Limits& budget) {
        if (selection.profile) {
            settings=initial;
            selection.goal="balanced";
            selection.tune={};
            selection.profile.prepare(h,budget,model,settings,selection.tune,selection.matrix);
        }
        selection.apply(settings,model,h,budget);
    };
    auto runtime_features=[&] {
        server::RuntimeFeatures result{settings.mtp,settings.lookup,settings.adaptive_mtp,
                                       settings.batch_decode,settings.batch_verify,settings.flash_checkpoint_bytes};
        result.mtp_cost=settings.mtp_cost;
        return result;
    };
    std::unique_ptr<server::Replicas> replicas;
    // Revalidate calibration against the current shards and hardware on
    // each load. Only the offline runner may collect and persist new data.
    auto load_model=[&](const Host& h,const Limits& budget) {
        if (!selection.replicas.empty()) {
            auto describe=[&](const auto& plan,const auto& request) {
                std::ostringstream text;
                report_plan(plan,request,selection,model,options.features.id,{},{},text);
                return text.str();
            };
            auto next=std::make_unique<server::Replicas>(model,h,budget,settings,selection.replicas,
                                                        selection.tune.slice,cb,describe);
            std::cerr<<next->plan.dump()<<'\n';
            std::lock_guard lock(plan_mutex);
            active=runtime_features();
            replicas=std::move(next);
            return std::unique_ptr<Engine>{};
        }
        duet_ram=std::min(h.free_ram,budget.ram);
        std::optional<flash::ProfileFile> file;
        if (!selection.flash_profile.empty()) {
            file.emplace(selection.flash_profile,model,h,budget,settings);
            if (!file->prior()) throw std::invalid_argument("calibrate with ae run --flash-profile FILE first");
        }
        auto prior=file ? file->prior() : nullptr;
        if (settings.plan_only) {
            if (prior) flash::Runtime(model,h,budget,prior).run(settings,cb);
            else infer_once(model,h,budget,settings,cb);
            return std::unique_ptr<Engine>{};
        }
        auto engine=std::make_unique<Engine>(model,h,budget,settings,cb,prior);
        std::lock_guard lock(plan_mutex);
        active=planned;
        return engine;
    };
    std::unique_ptr<Engine> runtime;
    if (const auto* key=std::getenv("AE_CONTROL_KEY"); key && *key) {
        options.control_key=key;
        options.set_loaded=[&](bool load) {
            if (!load) {
                runtime.reset();
                replicas.reset();
                std::lock_guard lock(plan_mutex);
                active.flash_checkpoint_bytes=0;
                active.flash_checkpoint_full_bytes=0;
                active.flash_checkpoint_tokens=0;
                active.flash_duet_peer_tokens=active.flash_duet_peer_prompt=0;
                return;
            }
            load_progress::prepare();
            auto current=probe(limits.gpus);
            auto updated=read_model(paths);
            if (features(updated).id!=options.features.id)
                throw std::invalid_argument("Model family changed. Restart the service.");
            model=std::move(updated);
            auto budget=available(current);
            if (selection.profile) {
                select(current,budget);
                if (runtime_features()!=options.runtime || settings.codec_policy!=options.codec_policy)
                    throw std::runtime_error("Bunny serving capabilities changed. Restart the service.");
            }
            runtime=load_model(current,budget);
            load_progress::ready();
        };
    }
    auto budget=available(host);
    select(host,budget);
    options.runtime=runtime_features();
    options.codec_policy=settings.codec_policy;
    server::validate(options);
    runtime=load_model(host,budget);
    if (settings.plan_only) return 0;
    load_progress::ready();
    options.initial_load_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-load_start).count();
    if (replicas) {
        options.count_input=[&](const server::Request& input) { return replicas->input_tokens(input); };
        options.run_replica=[&](const server::Request& input,const Callbacks& cb,int& index) {
            return replicas->run(input,cb,index);
        };
    } else options.count_input=[&](const server::Request& input) { return runtime->input_tokens(input.native()); };
    if (duet_enabled.value_or(false)) {
        options.duet=[&](const server::Request& input,const Callbacks& cb,const Duet& dispatch) {
            return runtime->run_duet(input.native(),cb,dispatch);
        };
    }
    cli::listen(options,[&](const server::Request& input,const qwen::Callbacks& callbacks) {
        return runtime->run(input.native(),callbacks);
    });
    return 0;
}
#endif

int run(const std::vector<std::string>& args) {
    if (args.size()==1 && args[0]=="--version") {
        std::cout << "Anti-Entropy " AE_VERSION " preview"
#ifdef AE_CUDA
            " +cuda"
#endif
#ifdef AE_CUBLAS
            " +cublas"
#endif
#ifdef AE_SERVER
            " +server"
#endif
            "\n";
        return 0;
    }
    if (!args.empty() && args[0]=="--help-matmul") {
        std::cout << "ae run/serve --matmul strict|boost\n"
                     "  strict   Default. Keep the model's native precision policy.\n"
                     "  boost    Opt in to mixed prefill. Answers can change. Enables SGEMM.\n"
                     "           --boost-prefix 0..16  Qwen4 guarded only. Shorter FP32 dense / three-digit expert prefix. Default 16.\n"
                     "           0 also uses three digits for first-layer experts. The first dense layer remains protected.\n"
                     "           --boost-attention fast  SM80+ guarded only. Tiled recurrence and transient FP16 sparse attention.\n"
                     "           Qwen4: one or two SM70+ GPUs. Guarded with SM70 or SM80+, staged otherwise.\n"
                     "           Staged helpers: 2-4 matching SM80+ GPUs, or an SM89 primary with SM70 peers (phase, window 4096).\n"
                     "           Check capabilities.prefill_helpers on the primary in ae devices. No CPU experts or mapped/adaptive codec.\n"
                     "           Resident SM70 stages use Q6x4 automatically. Pass --codec-policy baseline for native Q6_K on SM70.\n"
                     "           qwen-stream-boost: one lane, phase/elastic/mapped/adaptive. CPU assistance with mapped.\n"
                     "           qwen-sparse-input: Boost can read selected Qwen4 input rows from host memory.\n"
                     "           qwen-iq-pull: UD-IQ3_XXS, one GPU and lane. Use baseline or mapped with --lookup 0 --mtp auto.\n"
                     "           Flash Next requires all GPUs SM70+, at least one SM80+ GPU and a packed IQ plan (window >= 512).\n"
                     "           Large tiles use tensor cores on SM80+ and SM70 stages for supported IQ matrices.\n"
                     "           SM70 uses compensated dense projections and FP32 routing. Check stages[].expert_mma.\n"
                     "           Use --plan to check matmul, prefill_window, mtp_max and projection_cache_bytes.\n"
                     "           Set --projection-cache-mib 0 to disable projection caching.\n"
                     "  Manual   Pin a recipe with --sgemm --matmul NAME and explicit resource limits.\n"
                     "           tiled is experimental on one SM80+ GPU. It changes late attention and short HC sums.\n"
                     "  Qwen4   --stream-owner 1|2 assigns streamed experts to one of two GPU grants.\n"
                     "           staged | guarded | tiled | progressive | cascade | compensated | compensated4 | mixed3-tail | fast\n";
        return 0;
    }
    if (args.empty() || args[0]=="--help") {
        std::cout << "ae devices [--gpu N ...] (with explicit devices: probe available memory)\n"
#ifdef AE_SERVER
                     "ae control status|requests|stats|totals|cancel ID|drain|resume|unload|load|reload [--port 8080] [--wait 30]\n"
                     "ae control try-unload [--port 8080] (only after 90 seconds idle)\n"
                     "ae serve DIR (--gpu ID [--gpu ID ...] | --cpu [--cpu-int8]) [--stage-cut N ... | --prefill-helper [--prefill-cut N ...] | --flash-profile FILE] [--plan] [--port 8080] [--parallel 1..8] [--kv-pool-tokens N] [--batch-decode|--no-batch-decode] [--batch-verify] [--prefill-slice 64] [--model ALIAS] [--no-prefix-cache|--no-prefix-share] (requires AE_API_KEY)\n"
                     "  [--bunny-state DIR | --bunny-trial default|compact|wide|wide-cache|no-draft|primary|primary-cache|prefill-helper|codec-residency|codec-representation|codec-joint] (1-2 GPUs, Qwen4, strict)\n"
                     "  [--bunny-trial v2[:key=value,...]] (bunny-service-v2: --plan lists actions; Qwen4 strict/boost, Flash Next strict or SM89 + SM89/SM70 RT boost, Bonsai strict)\n"
                     "  In Bunny v2, --kv-format fit|fit-i8|prefix8|adaptive permits the matching kv action. Omit kv for the f32 control.\n"
                     "  [--replica GPUs:lanes:window ...] (2+ groups, strict Qwen4, --batch-verify, private KV)\n"
                     "  [--http-keep-alive] (serve, up to 16 requests per connection, 1 second idle timeout)\n"
                     "  [--experimental-project-draft] (serve, Qwen4 strict, one lane, MTP + lookup, --no-prefix-cache)\n"
                     "  [--vision-reader EXE --mmproj GGUF --image-tokens 512]\n"
                     "  [--history-repair N] (Qwen4, prepare up to N assistant rows for a tool follow-up, default 0)\n"
                     "  [--flash-draft DIR --mtp 1|2] (Flash Next RT, 2 requires Q4_0 graph on dual SM89 or resident SM89 + SM70 phase)\n"
#ifdef AE_SERVER
                     "  [--flash-duet] (serve, implies --parallel 2, Flash RT, new text turns with streaming lead; falls back to one)\n"
                     "  [--flash-ahead] (serve: single Flash RT stream, resident dual SM89 or SM89 + SM70, --codec-policy phase --graph --mtp 2|auto; bunny-flash-ahead: v2 keeps phase + auto)\n"
#endif
                     "  [--flash-turn-cache] (Flash, opt-in final tile split for chat, requires --graph and checkpoints)\n"
                     "  [--flash-checkpoint-mib N] (Flash Next CUDA, requires prefix cache, one paused prefix within --ram-mib, default 0)\n"
#endif
                     "ae run DIR --gpu ID [--gpu ID ...] [--flash-checkpoint-mib N] [--split N | --stage-cut N ...] [--prefill-helper [--prefill-cut N ...]] [--serial-attention] [--serial-experts] [--sgemm|--no-sgemm] [--projection-cache-mib auto|N] [--plan | --prompt TEXT | --prompt-file FILE | --tokens 123,456] [--plain]\n"
                     "  Qwen4 run/serve: repeat --stage-cut 2..39 in increasing order, once per GPU except the last (2..4 GPUs in --gpu order, no prefill helpers).\n"
                     "  [--goal balanced|decode|prefill|ttft|throughput]\n"
                     "  [--matmul strict|boost] (default strict. Qwen4: guarded or staged, qwen-stream-boost, qwen-sparse-input, qwen-iq-pull. Flash Next: flash-iq. See ae --help-matmul)\n"
                     "  [--kv-format f32|f16|i8|prefix8|fit|fit-i8|adaptive] (default f32; alternatives allow lossy KV; fit targets expert residency)\n"
                     "  [--codec-policy baseline|observe|representation|residency|joint|phase|elastic|mapped|adaptive|phase-fused] (elastic, mapped, adaptive: Qwen4, phase-fused: Flash experimental FP32, changed reductions)\n"
                     "  [--handoff serial|piped|packed|adaptive] (GPU state transfer via the existing host bridge)\n"
                     "  [--effort off|low|high|xhigh] [--max-tokens 64] [--context 2048] [--window 256] [--residency auto|prefix|lru] [--cpu-experts 0..8] [--mtp auto|0..4] [--lookup 0.." << qwen::lookup_limit << " (Qwen4 replay 0..8, Bonsai 27B 0..31)] [--replay-reject]\n"
                     "  [--ple compact|expanded] [--ple-source auto|file|map] [--graph|--eager] [--trace | --trace-input] [--trace-output] [--cpu-sampling] [--temperature 0] [--top-k N] [--top-p P] [--seed N]\n"
                     "ae run DIR (--cpu | --gpu ID [--gpu ID ...] [--split N]) [--cores 4] [--ram-mib N] [--context N] [--window N] [--plan | --prompt TEXT | --prompt-file FILE | --tokens 123,456] [--plain] [--cpu-int8] (experimental CPU FFN/output) (Flash Next Q8G)\n"
                     "  [--flash-profile FILE] (Flash Next multi-GPU calibration, no --split)\n"
                     "ae bench flash DIR [--layer 0..47] [--rows 1..16] [--cores 4]\n"
                     "ae bench ple DIR [--prompt TEXT] [--gpu ID]\n"
                     "ae inspect model DIR|SHARDS... [--tensor NAME] [--rows 16] [--json]\n"
                     "  [--gpu ID [--vram-mib N]]... [--reserve-mib 512] [--ram-mib 8192]\n"
                     "  [--cores 4] [--pinned-mib 64] [--disk-mib 0]\n"
                     "ae inspect model DIR|SHARDS...|PACK.basalt --compat [--json] (Qwen4 metadata only; no GPU probe)\n";
        return 0;
    }
#ifdef AE_SERVER
    if (args[0]=="control" && args.size()>1) {
        int port=8080;
        unsigned wait=30;
        std::string id;
        for (size_t i=2;i<args.size();++i) {
            if (args[i]=="--port" && i+1<args.size()) port=number<int>(args[++i]);
            else if (args[i]=="--wait" && i+1<args.size() && (args[1]=="reload" || args[1]=="unload"))
                wait=number(args[++i]);
            else if (args[1]=="cancel" && id.empty()) id=args[i];
            else throw std::invalid_argument("unexpected control option: "+args[i]);
        }
        std::cout << server::control(port,args[1],wait,id) << '\n';
        return 0;
    }
#endif
    const bool devices=args[0]=="devices";
    const bool inspect_model=args.size()>1 && args[0]=="inspect" && args[1]=="model";
    const bool bench=args.size()>1 && args[0]=="bench" && args[1]=="ple";
    const bool flash_bench=args.size()>1 && args[0]=="bench" && args[1]=="flash";
    const bool serve=args[0]=="serve";
    if (serve) {
        for (const char* name:{"AE_TURING_MMA","AE_TURING_Q5_DP4A","AE_QWEN_PROMPT_WINDOW"})
            if (const char* value=std::getenv(name);value && std::string_view(value)=="1")
                throw std::invalid_argument(std::string(name)+" is experimental; use ae run, or unset it before serving");
    }
    const bool execute=args[0]=="run" || serve;
    bool cpu=false;
    bool cores_explicit=false;
    qwen::Request request;
    Selection selection;
    std::optional<int> boost_prefix;
    int port=8080;
    std::string name;
    std::filesystem::path reader,mmproj;
    unsigned image_tokens=512;
    if (serve) {
        request.max_tokens=1024;
        request.context=8192;
        request.prefix_cache=true;
    }
    bool trace=false,trace_ids=false,trace_output=false;
    bool compat=false,inspect_plan_options=false;
    if (!devices && !execute && !bench && !flash_bench && !inspect_model)
        throw std::runtime_error("unknown command; see ae --help");
    Limits limits;
    std::vector<std::filesystem::path> paths;
    std::string tensor, prompt="只回答数字：19加23等于几？";
    unsigned rows=flash_bench?1:16, layer=0;
    for (size_t i=(execute || devices)?1:2;i<args.size();++i) {
        const auto& key=args[i];
        if (inspect_model && key.starts_with("--") && key!="--compat" && key!="--json")
            inspect_plan_options=true;
        if (devices && key!="--gpu") throw std::invalid_argument("devices accepts only --gpu N");
        auto value=[&]() -> const std::string& {
            if (++i==args.size()) throw std::runtime_error("missing value for "+key);
            return args[i];
        };
        auto mib=[&](){ return number(value())*MiB; };
#ifdef AE_SERVER
        if (serve) {
            selection.profile.observe(key);
            if (key=="--replica") {
                const std::string_view spec=value();
                const auto a=spec.find(':'),b=spec.rfind(':');
                if (a==b) throw std::invalid_argument("expected --replica GPUs:lanes:window");
                selection.replicas.push_back({number(spec.substr(0,a)),number(spec.substr(a+1,b-a-1)),
                                              number(spec.substr(b+1))});
                continue;
            }
            if (key=="--flash-duet") { selection.flash_duet=true; continue; }
            if (key=="--http-keep-alive") { selection.http_keep_alive=true; continue; }
            if (key=="--flash-ahead") { request.flash_ahead=true; continue; }
            if (key=="--experimental-project-draft") { selection.project_draft=true; continue; }
            if (key=="--parallel") selection.parallel_set=true;
            if (key=="--bunny-state" || key=="--bunny-trial") {
                const auto& v=value();
                if (v.empty() || selection.profile) throw std::invalid_argument("choose one Bunny profile");
                if (key=="--bunny-state") selection.profile.state=std::filesystem::u8path(v);
                else selection.profile.trial=v;
                continue;
            }
        }
#endif
        if (key=="--cpu" && execute) cpu=true;
        else if (key=="--cpu-int8" && execute) request.cpu_int8=true;
        else if (key=="--flash-turn-cache" && execute) request.flash_turn_cache=true;
        else if (key=="--flash-checkpoint-mib" && execute) {
            request.flash_checkpoint_bytes=mib();
            if (!serve) request.prefix_cache=request.flash_checkpoint_bytes!=0;
        }
        else if (key=="--flash-draft" && execute) request.flash_draft=std::filesystem::u8path(value());
        else if (key=="--flash-profile" && execute) {
            const auto& file=value();
            if (file.empty() || !selection.flash_profile.empty())
                throw std::invalid_argument("choose one --flash-profile file");
            selection.flash_profile=std::filesystem::u8path(file);
        }
        else if (key=="--gpu") {
            int gpu=static_cast<int>(number(value()));
            auto& ids=limits.gpus;
            if (gpu<0 || std::find(ids.begin(),ids.end(),gpu)!=ids.end())
                throw std::runtime_error("invalid or duplicate gpu");
            ids.push_back(gpu);
            limits.caps.push_back(UINT64_MAX);
        } else if (key=="--vram-mib" && !limits.gpus.empty()) limits.caps.back()=mib();
        else if (key=="--reserve-mib") limits.reserve=mib();
        else if (key=="--ram-mib") limits.ram=mib();
        else if (key=="--pinned-mib") limits.pinned=mib();
        else if (key=="--disk-mib") limits.disk=mib();
        else if (key=="--cores") { limits.cores=number(value()); cores_explicit=true; }
        else if (key=="--goal" && execute) selection.goal=value();
        else if (key=="--boost-attention" && execute) {
            if (value()!="fast") throw std::invalid_argument("expected --boost-attention fast");
            request.fast_attention=true;
        }
        else if (key=="--boost-prefix" && execute) boost_prefix=number<int>(value());
        else if (key=="--matmul" && execute) {
            if (!selection.matrix.empty()) throw std::invalid_argument("choose one --matmul mode");
            selection.matrix=value();
            if (selection.matrix!="boost") request.matmul=parse_matmul(selection.matrix);
        }
        else if (key=="--port" && serve) port=number<int>(value());
        else if (key=="--vision-reader" && serve) reader=std::filesystem::u8path(value());
        else if (key=="--mmproj" && serve) mmproj=std::filesystem::u8path(value());
        else if (key=="--image-tokens" && serve) image_tokens=number(value());
        else if (key=="--model" && serve) name=value();
        else if (key=="--prefill-slice" && serve) {
            selection.tune.slice=false;
            request.prefill_slice=number(value());
        }
        else if (key=="--kv-pool-tokens" && serve) request.kv_pool_tokens=number(value());
        else if (key=="--batch-verify" && serve) {
            request.batch_decode=request.batch_verify=true;
            selection.tune.batch=false;
        }
        else if ((key=="--batch-decode" || key=="--no-batch-decode") && serve) {
            selection.tune.batch=false;
            request.batch_decode=key=="--batch-decode";
        }
        else if (key=="--no-prefix-share" && serve) request.share_prefix=false;
        else if (key=="--no-prefix-cache" && serve) request.prefix_cache=false;
        else if (key=="--history-repair" && serve) request.history_repair=number(value());
        else if (key=="--prompt" && execute) request.prompt=value();
        else if (key=="--prompt-file" && execute) {
            std::ifstream in(std::filesystem::u8path(value()),std::ios::binary);
            if (!in) throw std::runtime_error("unable to open prompt file");
            request.prompt.assign(std::istreambuf_iterator<char>(in),{});
            if (request.prompt.starts_with("\xef\xbb\xbf")) request.prompt.erase(0,3);
        }
        else if (key=="--trace-output" && execute) trace_output=true;
        else if (key=="--trace-input" && execute) trace_ids=true;
        else if (key=="--plain" && execute) request.plain=true;
        else if (key=="--kv-format" && execute) request.kv_format=qwen::parse_kv_format(value());
        else if (key=="--graph" && execute) request.dispatch=qwen::Dispatch::graph;
        else if (key=="--eager" && execute) request.dispatch=qwen::Dispatch::eager;
        else if (key=="--replay-reject" && execute) request.replay=true;
        else if (key=="--cpu-sampling" && execute) request.cpu_sampling=true;
        else if ((key=="--sgemm" || key=="--no-sgemm") && execute) {
            selection.tune.sgemm=false;
            request.sgemm=key=="--sgemm";
        }
        else if (key=="--projection-cache-mib" && execute) {
            selection.projection_limit=true;
            auto& cap=value();
            request.projection_cache=cap=="auto"?UINT64_MAX:number(cap)*MiB;
        }
        else if (key=="--prefill-helper" && execute) request.prefill_helper=true;
        else if (key=="--serial-attention" && execute) request.serial_attention=true;
        else if (key=="--serial-experts" && execute) request.serial_experts=true;
        else if (key=="--trace" && execute) trace=true;
        else if (key=="--plan" && execute) request.plan_only=true;
        else if (key=="--prompt" && bench) prompt=value();
        else if (key=="--tensor" && inspect_model) tensor=value();
        else if (key=="--rows" && (inspect_model || flash_bench)) rows=number(value());
        else if (key=="--layer" && flash_bench) layer=number(value());
        else if (key=="--compat" && inspect_model) compat=true;
        else if (key=="--json" && inspect_model) continue;
        else if (key.starts_with("--") && execute) {
            if (key=="--codec-policy") selection.explicit_codec=true;
            if (key=="--window") selection.tune.window=false;
            if (key=="--mtp") selection.tune.mtp=false;
            if (key=="--lookup") selection.tune.lookup=false;
            run_option(request,key,value());
        }
        else if (key.starts_with("-")) throw std::runtime_error("unknown option: "+key);
        else paths.emplace_back(std::filesystem::u8path(key));
    }
    if (compat) {
        if (inspect_plan_options)
            throw std::invalid_argument("--compat accepts only model paths and --json, not hardware or row options");
        if (paths.size()==1 && paths.front().extension()==".basalt")
            print_stq_compat(stq::Container(paths.front()));
        else print_compat(read_model(paths));
        return 0;
    }
    if (request.cpu_int8 && (!cpu || !limits.gpus.empty()))
        throw std::invalid_argument("--cpu-int8 requires --cpu and no GPUs");
    if (cpu && (!limits.gpus.empty() || !selection.goal.empty()))
        throw std::invalid_argument("Flash CPU inference cannot use --gpu or --goal");
    if (execute && !cpu && limits.gpus.empty())
        throw std::runtime_error("choose --cpu for Flash Next Q8G or specify --gpu for CUDA");
    if (!rows || !limits.cores) throw std::runtime_error("rows and cores must be positive");
    if (flash_bench && (!limits.gpus.empty() || rows>flash::max_rows || layer>=flash::layers))
        throw std::invalid_argument("Flash CPU replay requires layer 0..47, 1..16 rows and no GPU");
    if (devices) {
        // Inventory leaves every context untouched. Query memory only on selected adapters.
        const bool inventory=limits.gpus.empty();
        auto host=probe(limits.gpus,inventory);
        if (!inventory && host.devices.size()!=limits.gpus.size())
            throw std::invalid_argument("selected CUDA device is unavailable");
        // Build features are independent of whether a particular device or model can use them.
        static constexpr std::string_view features[] = {
            "device-probe", "--stage-cut", "--prefill-helper", "--prefill-cut",
            "--kv-format", "kv-adaptive",
#ifdef AE_CUBLAS
            "boost", "guarded", "staged", "flash-iq", "qwen-stream-boost",
            "qwen-iq-pull", "qwen-sparse-input",
#endif
#ifdef AE_SERVER
            "try-unload", "bunny-service-v2", "codec-residency", "--replica", "replica-groups",
            "--batch-decode", "--batch-verify", "--flash-duet", "--flash-ahead",
            "bunny-flash-ahead",
#endif
        };
        print_host(host,inventory ? HostView::inventory : HostView::selected,features);
        std::cout << '\n';
        return 0;
    }
#ifdef AE_SERVER
    const auto load_start=std::chrono::steady_clock::now();
    if (serve && !request.plan_only) {
        const auto* mode=std::getenv("AE_LOAD_PROGRESS");
        load_progress::enabled=mode && std::string_view(mode)=="1";
        load_progress::prepare();
    }
#endif
    if (!cores_explicit) {
        limits.cores=std::min(limits.cores,probe({}).cores);
        if (!limits.cores) throw std::runtime_error("no available physical CPU cores");
    }
    auto host=probe_limited(limits.gpus,limits.cores);
    if (flash_bench) {
        if (limits.cores>host.cores || std::min(limits.ram,host.free_ram)<128*MiB)
            throw std::invalid_argument("check CPU budget and allow 128 MiB RAM for Flash FFN");
        std::cout << flash::bench(read_model(paths),layer,rows) << '\n';
        return 0;
    }
    auto model=read_model(paths);
    if (cpu && !flash::matches(model)) throw std::invalid_argument("--cpu requires Flash Next Q8G");
    if (request.flash_turn_cache && !flash::matches(model))
        throw std::invalid_argument("--flash-turn-cache requires Flash Next Q8G");
    if (request.flash_checkpoint_bytes && !flash::matches(model))
        throw std::invalid_argument("--flash-checkpoint-mib requires Flash Next Q8G");
    if (!request.flash_draft.empty()) {
        bool depth=request.mtp!=0;
#ifdef AE_SERVER
        depth=depth || bool(selection.profile);
#endif
        if (!flash::matches(model) || !depth)
            throw std::invalid_argument("--flash-draft requires Flash Next Q8G and --mtp or Bunny v2");
    }
    if (execute) {
        if (limits.cores>host.cores) throw std::runtime_error("requested more physical cores than available");
        selection.resolve_math(request,model,host,limits);
        if (request.fast_attention && request.matmul!=MatmulMode::guarded)
            throw std::invalid_argument("--boost-attention requires Qwen4 guarded Boost");
        if (boost_prefix) {
            if (request.matmul!=MatmulMode::guarded)
                throw std::invalid_argument("--boost-prefix requires Qwen4 guarded Boost");
            request.boost_prefix=*boost_prefix;
        }
        if (request.matmul!=MatmulMode::strict) {
#ifdef AE_CUBLAS
            if (!request.sgemm || (request.matmul!=MatmulMode::flash_iq && features(model).id!="qwen4-35b-a3b"))
                throw std::invalid_argument("manual --matmul recipes require Qwen4 and explicit --sgemm");
#else
            throw std::invalid_argument("non-strict --matmul requires an AE_CUBLAS build");
#endif
        }
        if (serve) {
#ifdef AE_SERVER
            if (request.flash_ahead && (selection.flash_duet || !flash::matches(model)))
                throw std::invalid_argument("--flash-ahead requires a single Flash stream with an explicit RT plan");
            if (selection.flash_duet) {
                if (!flash::matches(model)) throw std::invalid_argument("--flash-duet requires Flash Next Q8G");
                if (selection.parallel_set && request.parallel!=2)
                    throw std::invalid_argument("--flash-duet requires --parallel 2");
                request.parallel=1; // One runtime submitter drives both HTTP streams.
            }
            if (trace || trace_ids || trace_output) throw std::invalid_argument("token traces are available only in ae run");
            return serve_model(load_start,model,paths,host,limits,request,selection,port,name,reader,mmproj,image_tokens);
#else
            throw std::runtime_error("serve needs -DAE_SERVER=ON");
#endif
        }
        selection.apply(request,model,host,limits);
        return infer(model,host,limits,request,selection,trace,trace_ids,trace_output);
    }
    if (inspect_model) print_plan(host,limits,model,tensor,rows);
    else {
        if (limits.gpus.size()>1 || host.devices.size()!=limits.gpus.size())
            throw std::runtime_error("select one available CUDA device or omit --gpu for CPU");
        if (limits.cores>host.cores || std::min(limits.ram,host.free_ram)<256*MiB)
            throw std::runtime_error("check CPU budget and allow 256 MiB RAM for the tokenizer");
        auto tokens=qwen::Tokenizer(model.parts.front()).chat(prompt);
        if (tokens.size()>2048) throw std::runtime_error("row replay supports up to 2048 tokens");
        bench_ple(host,limits,model,tokens);
    }
    return 0;
}
}

#ifdef _WIN32
int wmain(int argc,wchar_t** argv) try {
    SetConsoleOutputCP(CP_UTF8);
    std::vector<std::string> args;
    for (int i=1;i<argc;++i) {
        auto bytes=std::filesystem::path(argv[i]).u8string();
        args.emplace_back(bytes.begin(),bytes.end());
    }
    return run(args);
#else
int main(int argc,char** argv) try {
    return run({argv+1,argv+argc});
#endif
} catch (const ae::qwen::LoadCancelled& e) {
    std::cerr << "ae: " << e.what() << '\n';
    return 130;
} catch (const std::exception& e) {
    std::cerr << "ae: " << e.what() << '\n';
    return 2;
}
