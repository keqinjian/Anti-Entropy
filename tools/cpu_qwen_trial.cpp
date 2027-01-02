// Opt-in research executable only: no public Engine/Studio serving route.
#include "execution/qwen_cpu_runtime.hpp"
#include "execution/qwen_observe.hpp"
#include "planner/inspect.hpp"
#include "../apps/cli_runtime.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <span>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

namespace {
using namespace ae;
using namespace ae::qwen;

constexpr std::string_view name="ae_cpu_qwen_trial";
void help() {
    std::cout <<
        "EXPERIMENTAL CPU Qwen4 text research; not validated on real 35B weights.\n"
        "Usage: ae_cpu_qwen_trial WEIGHTS --cores N --ram-mib N\n"
        "  [--context 2048] [--window 16] [--max-tokens 64]\n"
        "  [--core stream|fit|resident] [--experts stream|fit|resident]\n"
        "  [--staging-mib 8] [--input-mib 1] [--gdn-simd] [--gqa scalar|shared4|shared8]\n"
        "  --plan                           (metadata only; does not load weights)\n"
        "  OR --prompt TEXT [--plain]       (chat template by default)\n"
        "  OR --prompt-file PATH [--plain]  (bounded UTF-8 input file)\n"
        "  OR --tokens ID,ID,...            (exact token IDs, no template)\n"
        "  OR --tokens-file PATH            (bounded comma-separated token IDs)\n"
        "  [--input-ids]                    (trace actual encoded input IDs to stderr)\n"
        "  [--trace]                        (top-five full-vocabulary log probabilities to stderr)\n"
        "  [--output-ids]                   (append IDs to stderr result JSON)\n"
#ifdef AE_QWEN_OBSERVE
        "  [--observe-file NEW_PATH --observe-pos POS,POS,...] (at most eight absolute zero-based rows)\n"
        "  [--observe-file NEW_PATH --observe-timing] (separate CPU inclusive phase ledger)\n"
        "  [--observe-qsa-layer L]          (one sparse position, exact normalized Q/K and scores)\n"
#endif
        "No GPU, HTTP, Studio, tools, prefix cache or speculative decoding.\n";
}

std::uint64_t number(std::string_view value,std::uint64_t low,std::uint64_t high) {
    std::uint64_t n=0;
    const auto result=std::from_chars(value.data(),value.data()+value.size(),n);
    if (value.empty() || result.ec!=std::errc{} || result.ptr!=value.data()+value.size() || n<low || n>high)
        throw std::invalid_argument("invalid integer argument (expected "+std::to_string(low)+".."+std::to_string(high)+")");
    return n;
}

CpuCoreResidency residency(std::string_view mode,std::string_view key) {
    if (mode=="stream") return CpuCoreResidency::stream;
    if (mode=="fit") return CpuCoreResidency::fit;
    if (mode=="resident") return CpuCoreResidency::resident;
    throw std::invalid_argument(std::string(key)+" expects stream, fit or resident");
}

cpu::GqaHostMode gqa_mode(std::string_view mode) {
    if (mode=="scalar") return cpu::GqaHostMode::scalar;
    if (mode=="shared4") return cpu::GqaHostMode::shared4;
    if (mode=="shared8") return cpu::GqaHostMode::shared8;
    throw std::invalid_argument("--gqa expects scalar, shared4 or shared8");
}
std::string_view gqa_name(cpu::GqaHostMode mode) {
    switch (mode) {
    case cpu::GqaHostMode::scalar: return "scalar";
    case cpu::GqaHostMode::shared4: return "shared4";
    case cpu::GqaHostMode::shared8: return "shared8";
    default: throw std::logic_error("unexpected CPU Qwen GQA mode");
    }
}
struct Trial {
    std::filesystem::path path,prompt_file,tokens_file;
    Limits grant;
    Request request;
    CpuTextOptions options;
    bool output_ids=false,input_ids=false,trace=false;
#ifdef AE_QWEN_OBSERVE
    std::filesystem::path observe_file;
    std::vector<std::size_t> observe_pos;
    bool observe_timing=false;
    int observe_qsa_layer=-1;
#endif
};

// Shared comma-separated numeric grammar for arguments and UTF-8/ASCII
// files. File editing can introduce surrounding spaces and CRLF, but a
// line break alone is never a separator. Empty fields remain errors.
std::string_view trim_id(std::string_view text) {
    const auto first=text.find_first_not_of(" \t\r\n");
    if (first==text.npos) return {};
    return text.substr(first,text.find_last_not_of(" \t\r\n")-first+1);
}

void parse_ids(std::string_view text,Request& request) {
    for (;;) {
        const auto comma=text.find(',');
        const auto id=int(number(trim_id(text.substr(0,comma)),0,vocab-1));
        check_context(request.ids.size()+1,request.max_tokens,request.context);
        request.ids.push_back(id);
        if (comma==std::string_view::npos) break;
        text.remove_prefix(comma+1);
    }
}

// C++20 filesystem UTF-8 path conversion (also for non-ASCII Windows
// arguments converted by wmain), without deprecated u8path overloads.
std::filesystem::path utf8_path(std::string_view text) {
    return std::filesystem::path(std::u8string(text.begin(),text.end()));
}

Trial parse(std::span<const std::string> args) {
    if (args.empty() || args.front().empty() || args.front().starts_with("-"))
        throw std::invalid_argument("provide a weights path as the first argument; see --help");
    Trial t;
    t.path=utf8_path(args.front());
    t.grant.cores=0; t.grant.ram=0; t.grant.pinned=0;
    t.request.context=2048; t.request.window=16; t.request.max_tokens=64;
    std::set<std::string_view> seen;
    std::string_view token_ids;
    constexpr auto max_mib=std::numeric_limits<std::uint64_t>::max()/MiB;
    for (std::size_t i=1;i<args.size();++i) {
        const std::string_view key=args[i];
        if (!seen.insert(key).second) throw std::invalid_argument("duplicate argument: "+std::string(key));
        auto value=[&]() -> std::string_view {
            if (++i>=args.size()) throw std::invalid_argument("missing value for "+std::string(key));
            return args[i];
        };
        if (key=="--cores") t.grant.cores=unsigned(number(value(),1,std::numeric_limits<unsigned>::max()));
        else if (key=="--ram-mib") t.grant.ram=number(value(),1,max_mib)*MiB;
        else if (key=="--context") t.request.context=unsigned(number(value(),1,262144));
        else if (key=="--window") t.request.window=unsigned(number(value(),1,4096));
        else if (key=="--max-tokens") t.request.max_tokens=unsigned(number(value(),1,262144));
        else if (key=="--staging-mib") t.options.staging_bytes=number(value(),1,max_mib)*MiB;
        else if (key=="--input-mib") t.options.input_bytes=std::size_t(number(value(),1,
            std::uint64_t(std::numeric_limits<int>::max()/2)/MiB)*MiB);
        else if (key=="--core") t.options.core=residency(value(),key);
        else if (key=="--experts") t.options.experts=residency(value(),key);
        else if (key=="--plan") t.request.plan_only=true;
        else if (key=="--prompt") t.request.prompt=value();
        else if (key=="--prompt-file") t.prompt_file=utf8_path(value());
        else if (key=="--tokens") token_ids=value();
        else if (key=="--tokens-file") t.tokens_file=utf8_path(value());
        else if (key=="--plain") t.request.plain=true;
        else if (key=="--gqa") t.options.gqa=gqa_mode(value());
        else if (key=="--gdn-simd") t.options.gdn_simd=true;
        else if (key=="--output-ids") t.output_ids=true;
        else if (key=="--trace") t.trace=true;
        else if (key=="--input-ids") t.input_ids=true;
#ifdef AE_QWEN_OBSERVE
        else if (key=="--observe-file") t.observe_file=utf8_path(value());
        else if (key=="--observe-timing") t.observe_timing=true;
        else if (key=="--observe-qsa-layer") t.observe_qsa_layer=int(number(value(),0,39));
        else if (key=="--observe-pos") {
            auto data=value();
            for (;;) {
                auto comma=data.find(',');
                if (t.observe_pos.size()==observe::max_positions)
                    throw std::invalid_argument("--observe-pos accepts at most eight positions");
                t.observe_pos.push_back(std::size_t(number(trim_id(data.substr(0,comma)),0,262143)));
                if (comma==data.npos) break;
                data.remove_prefix(comma+1);
            }
        }
#endif
        else throw std::invalid_argument("unknown argument: "+std::string(key));
    }
#ifdef AE_QWEN_OBSERVE
    if (seen.contains("--observe-file") || seen.contains("--observe-pos") || t.observe_timing || t.observe_qsa_layer>=0) {
        if (t.request.plan_only || t.observe_file.empty() || (t.observe_pos.empty()!=t.observe_timing))
            throw std::invalid_argument("observation requires --observe-file and exactly one of --observe-pos or --observe-timing, not --plan");
        if (std::filesystem::exists(t.observe_file)) throw std::invalid_argument("observation file already exists");
        if (t.observe_timing && (t.trace || t.input_ids || t.output_ids))
            throw std::invalid_argument("--observe-timing cannot be combined with token trace options");
        auto sorted=t.observe_pos;
        std::sort(sorted.begin(),sorted.end());
        if (std::adjacent_find(sorted.begin(),sorted.end())!=sorted.end() ||
            (!sorted.empty() && sorted.back()>=t.request.context))
            throw std::invalid_argument("duplicate or out-of-context observation position");
        if (!t.observe_pos.empty() && t.request.max_tokens!=1)
            throw std::invalid_argument("positional observation requires --max-tokens 1");
        observe::validate_replay_request(t.observe_qsa_layer,t.observe_pos,t.request.window);
        if (t.observe_qsa_layer>=0) {
            if (t.grant.ram<=MiB) throw std::invalid_argument("QSA replay requires 1 MiB diagnostic RAM reserve");
            t.options.diagnostic_reserve_bytes=MiB;
        }
    }
#endif
    if (!t.grant.cores || !t.grant.ram)
        throw std::invalid_argument("--cores and --ram-mib are required explicit grants");
    const auto native_ram=cpu_trial_available_ram(t.grant.ram,t.grant.ram,t.options.diagnostic_reserve_bytes);
    if (t.options.staging_bytes>native_ram)
        throw std::invalid_argument("--staging-mib exceeds --ram-mib");
    // The runtime prices tokenizer memory at 128 times the input allowance.
    // Refuse an infeasible allowance before even reading a prompt file.
    if (std::uint64_t(t.options.input_bytes)*128>native_ram)
        throw std::invalid_argument("--input-mib reserve exceeds --ram-mib");
    if (t.request.window>t.request.context)
        throw std::invalid_argument("--window cannot exceed --context");
    if (t.request.max_tokens>t.request.context)
        throw std::invalid_argument("--max-tokens cannot exceed --context");
    const bool prompt=seen.contains("--prompt"), tokens=seen.contains("--tokens"),
               from_file=seen.contains("--prompt-file"),tokens_file=seen.contains("--tokens-file");
    if (t.request.plan_only) {
        if (prompt || tokens || from_file || tokens_file || t.request.plain || t.output_ids || t.input_ids || t.trace)
            throw std::invalid_argument("--plan accepts no input or generation-output options");
    } else {
        if (int(prompt)+int(tokens)+int(from_file)+int(tokens_file)!=1 ||
            (prompt && t.request.prompt.empty()) || (tokens && token_ids.empty()) ||
            (from_file && t.prompt_file.empty()) || (tokens_file && t.tokens_file.empty()))
            throw std::invalid_argument("provide exactly one nonempty --prompt, --prompt-file, --tokens or --tokens-file");
        if (t.request.max_tokens>=t.request.context)
            throw std::invalid_argument("generation requires context capacity for at least one input token");
        if ((tokens || tokens_file) && t.request.plain)
            throw std::invalid_argument("--plain applies to --prompt or --prompt-file, not fixed token IDs");
        if (tokens) {
            if (token_ids.size()>t.options.input_bytes)
                throw std::invalid_argument("--tokens exceeds the planned text-byte budget");
            parse_ids(token_ids,t.request);
        } else if (t.request.prompt.size()>t.options.input_bytes) {
            throw std::invalid_argument("prompt exceeds the planned text-byte budget");
        }
    }
    return t;
}

std::string read_input_file(const std::filesystem::path& path,std::size_t limit,std::string_view option) {
    const std::string label(option);
    std::error_code error;
    if (!std::filesystem::is_regular_file(path,error) || error)
        throw std::invalid_argument(label+" must be a readable regular file");
    const auto bytes=std::filesystem::file_size(path,error);
    if (error || !bytes || bytes>limit)
        throw std::invalid_argument(label+" is empty, unavailable or exceeds the planned text-byte budget");
    std::ifstream in(path,std::ios::binary);
    if (!in) throw std::runtime_error("cannot open "+label);
    std::string text(std::size_t(bytes),'\0');
    const auto count=static_cast<std::streamsize>(bytes); // limit <= INT_MAX/2.
    in.read(text.data(),count);
    if (in.gcount()!=count || !in)
        throw std::runtime_error(label+" changed or could not be read");
    // Bound the read even if the file grew after file_size. Never read
    // the new contents or silently accept a changed prefix.
    char extra;
    if (in.get(extra) || !in.eof() || in.bad())
        throw std::runtime_error(label+" changed or could not be read");
    return text;
}

const char* requested_core(CpuCoreResidency c) {
    switch (c) {
        case CpuCoreResidency::stream: return "stream";
        case CpuCoreResidency::fit: return "fit";
        case CpuCoreResidency::resident: return "resident";
    }
    throw std::logic_error("invalid CPU core residency");
}

void report_plan(std::ostream& out,const CpuTextPlan& plan,const Limits& grant) {
    const auto& ram=plan.ram;
    const auto& w=plan.weights.storage;
    const auto& s=plan.summary;
    const auto step=cpu::gdn_host_step(plan.options.gdn_simd);
    out<<"{\"kind\":\"experimental_cpu_qwen_plan\",\"release_validated\":false"
       <<",\"model_id\":\"qwen4-35b-a3b\",\"variant\":"<<quote(s.variant)
       <<",\"context\":"<<s.context<<",\"window\":"<<s.window
       <<",\"cores\":"<<ram.cores<<",\"requested_ram_bytes\":"<<grant.ram
       <<",\"available_ram_bytes\":"<<ram.available<<",\"planned_peak_ram_bytes\":"<<ram.total;
    if (plan.options.diagnostic_reserve_bytes)
        out<<",\"diagnostic_reserve_bytes\":"<<plan.options.diagnostic_reserve_bytes;
    out<<",\"state_bytes\":"<<ram.state_bytes<<",\"workspace_bytes\":"<<ram.workspace_bytes
       <<",\"worker_bytes\":"<<ram.worker_bytes<<",\"reserve_bytes\":"<<ram.weights.reserve
       <<",\"text_input_limit_bytes\":"<<plan.options.input_bytes
       <<",\"text_input_reserve_bytes\":"<<std::uint64_t(plan.options.input_bytes)*128
       <<",\"staging_bytes\":"<<ram.weights.staging
       <<",\"core_requested\":"<<quote(requested_core(plan.options.core))
       <<",\"core_storage\":"<<quote(plan.resident_core_bytes?"resident":"stream")
       <<",\"experts_requested\":"<<quote(requested_core(plan.options.experts))
       <<",\"experts_storage\":"<<quote(plan.resident_expert_bytes?"resident":"stream")
       <<",\"core_bytes\":"<<w.core<<",\"core_resident_bytes\":"<<plan.resident_core_bytes
       <<",\"routed_resident_bytes\":"<<plan.resident_expert_bytes
       <<",\"resident_weight_bytes\":"<<ram.weights.resident
       <<",\"input_table_bytes\":"<<w.input_table<<",\"ple_table_bytes\":"<<w.ple_table
       <<",\"routed_weight_bytes\":"<<w.routed<<",\"required_weight_bytes\":"<<w.required
       <<",\"streamed_weight_bytes\":"<<s.disk_weights
       <<",\"kv_format\":\"f32\",\"gdn_simd_requested\":"<<(plan.options.gdn_simd?"true":"false")
       <<",\"gqa_mode\":"<<quote(gqa_name(plan.options.gqa))
       <<",\"gqa_score_scratch_bytes\":"<<ram.workspace.gqa_score_floats()*sizeof(float)
       <<",\"gdn_step\":"<<quote(step==cpu::detail::gdn_step_reference?"scalar":"avx2_fma")
       <<"}\n";
}

// Token pieces may split UTF-8 at byte boundaries. Keep only the unfinished
// suffix before writing to a Windows UTF-8 console; stdout stays plain text.
class Text {
    std::string pending_;
public:
    void emit(std::string_view piece) {
        pending_.append(piece);
        std::size_t end=pending_.size();
        if (!end) return;
        auto last=end-1;
        while (last && (static_cast<unsigned char>(pending_[last])&0xc0)==0x80) --last;
        auto lead=static_cast<unsigned char>(pending_[last]);
        const std::size_t need=lead>=0xf0?4:lead>=0xe0?3:lead>=0xc0?2:1;
        if (end-last<need) end=last;
        if (end) std::cout.write(pending_.data(),end).flush();
        pending_.erase(0,end);
    }
    void finish() {
        if (!pending_.empty()) std::cout<<"\xef\xbf\xbd";
        std::cout<<'\n';
        pending_.clear();
    }
};

// Match ae run's JSONL schema. Diagnostics are opt-in and read-only:
// five slots, all finite vocabulary logits included in the denominator,
// ascending ID tie-break (the greedy sampler's convention). Masked -inf
// entries are excluded; they cannot be sampled or yield valid logprobs.
void trace_top(std::ostream& out,std::span<const float> logits,int token) {
    std::array<std::size_t,5> ids{};
    std::size_t n=0;
    for (std::size_t i=0;i<logits.size();++i) {
        if (!std::isfinite(logits[i])) continue;
        auto j=std::min(n,ids.size()-1);
        if (n==ids.size() && logits[i]<=logits[ids[j]]) continue;
        while (j && logits[i]>logits[ids[j-1]]) {
            ids[j]=ids[j-1];
            --j;
        }
        ids[j]=i;
        n=std::min(n+1,ids.size());
    }
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text<<std::setprecision(std::numeric_limits<double>::max_digits10)
        <<"{\"token\":"<<token<<",\"top_logprobs\":[";
    if (n) {
        const double peak=logits[ids[0]];
        double mass=0;
        for (float x:logits) if (std::isfinite(x)) mass+=std::exp(double(x)-peak);
        const double logmass=std::log(mass);
        for (std::size_t j=0;j<n;++j)
            text<<(j?",":"")<<'['<<ids[j]<<','<<double(logits[ids[j]])-peak-logmass<<']';
    }
    out<<text.str()<<"]}\n";
}

void trace_input(std::ostream& out,std::span<const int> ids) {
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text<<"{\"input_ids\":[";
    for (std::size_t i=0;i<ids.size();++i) text<<(i?",":"")<<ids[i];
    out<<text.str()<<"]}\n";
}

void configure_trace(Callbacks& cb,const Trial& trial,std::ostream& output) {
    if (trial.input_ids) cb.on_input=[&output](auto ids) { trace_input(output,ids); };
    if (trial.trace) cb.on_sample=[&output](auto logits,int token) { trace_top(output,logits,token); };
}

void metric(std::ostream& out,double value,bool defined=true) {
    if (defined && std::isfinite(value) && value>=0) out<<value;
    else out<<"null";
}

void report_result(const Completion& result,const CpuTextRuntime& runtime,const Trial& trial) {
    const bool timed=!trial.trace && !trial.input_ids
#ifdef AE_QWEN_OBSERVE
        && trial.observe_file.empty()
#endif
        ;
    std::cerr<<std::setprecision(std::numeric_limits<double>::max_digits10)
             <<"{\"kind\":\"experimental_cpu_qwen_result\",\"release_validated\":false,\"finish\":"
             <<quote(result.reason)<<",\"prompt_tokens\":"<<result.prompt_tokens
             <<",\"sampled_tokens\":"<<result.generated.size()
             <<",\"trace_enabled\":"<<(trial.trace?"true":"false")
             <<",\"input_ids_enabled\":"<<(trial.input_ids?"true":"false")
             <<",\"timing_comparable\":"<<(timed && result.reason!="cancelled"?"true":"false")
             <<",\"load_ms\":";
    metric(std::cerr,runtime.load_ms());
    std::cerr<<",\"prefill_ms\":";metric(std::cerr,result.prompt_ms);
    std::cerr<<",\"ttft_ms\":";metric(std::cerr,result.first_ms,!result.generated.empty());
    std::cerr<<",\"decode_ms\":";metric(std::cerr,result.decode_ms,!result.generated.empty());
    std::cerr<<",\"prefill_tps\":";
    metric(std::cerr,result.prompt_ms>0?result.prompt_tokens*1000.0/result.prompt_ms:0,
           timed && result.prompt_ms>0 && result.reason!="cancelled");
    std::cerr<<",\"decode_tps\":";
    metric(std::cerr,result.decode_ms>0 && result.generated.size()>1 ?
           (result.generated.size()-1)*1000.0/result.decode_ms:0,
           timed && result.decode_ms>0 && result.generated.size()>1 && result.reason!="cancelled");
    const auto traffic=runtime.last_traffic();
    std::cerr<<",\"request_file_bytes\":"<<traffic.file_bytes
             <<",\"request_file_reads\":"<<traffic.file_reads
             <<",\"request_resident_bytes\":"<<traffic.resident_bytes
             <<",\"ple_rows\":"<<traffic.ple_rows<<",\"ple_hits\":"<<traffic.ple_hits;
    if (trial.output_ids) {
        std::cerr<<",\"generated_ids\":[";
        for (std::size_t i=0;i<result.generated.size();++i)
            std::cerr<<(i?",":"")<<result.generated[i];
        std::cerr<<']';
    }
    std::cerr<<"}\n";
}

int run(std::span<const std::string> args) {
    if (args.size()==1 && args.front()=="--help") { help(); return 0; }
    auto trial=parse(args);
    cli::catch_interrupt();
    const auto host=probe_limited({},trial.grant.cores);
    if (trial.grant.cores>host.cores)
        throw std::invalid_argument("requested more physical cores than available");
    if (!trial.prompt_file.empty() || !trial.tokens_file.empty()) {
        if (std::uint64_t(trial.options.input_bytes)*128>cpu_trial_available_ram(trial.grant.ram,host.free_ram,trial.options.diagnostic_reserve_bytes))
            throw std::invalid_argument("--input-mib reserve exceeds available RAM");
        if (!trial.prompt_file.empty())
            trial.request.prompt=read_input_file(trial.prompt_file,trial.options.input_bytes,"--prompt-file");
        else
            parse_ids(read_input_file(trial.tokens_file,trial.options.input_bytes,"--tokens-file"),trial.request);
    }
#ifdef AE_QWEN_OBSERVE
    if (!trial.observe_pos.empty() && !trial.request.ids.empty() &&
        *std::max_element(trial.observe_pos.begin(),trial.observe_pos.end())>=trial.request.ids.size())
        throw std::invalid_argument("observed positions must be present in the actual input");
#endif
    const auto model=read_model(std::span(&trial.path,1));
    if (cli::interrupted) throw LoadCancelled();
    if (trial.request.plan_only) {
        const auto plan=plan_cpu_text(model,host,trial.grant,trial.request,trial.options);
        if (cli::interrupted) throw LoadCancelled();
        report_plan(std::cout,plan,trial.grant);
        return 0;
    }
    std::cerr<<"Experimental CPU Qwen trial; no real 35B weight validation yet.\n";
    Callbacks cb;
    Text text;
    cb.emit=[&](std::string_view piece) { text.emit(piece); };
    cb.cancelled=[] {return cli::interrupted!=0 || !std::cout;};
    configure_trace(cb,trial,std::cerr);
    CpuTextRuntime runtime(model,host,trial.grant,trial.request,trial.options,cb);
    report_plan(std::cerr,runtime.plan(),trial.grant);
#ifdef AE_QWEN_OBSERVE
    std::ofstream observation_file;
    std::optional<observe::Trace> observation;
    if (!trial.observe_file.empty()) {
        if (std::filesystem::exists(trial.observe_file)) throw std::invalid_argument("observation file already exists");
        observation_file.open(trial.observe_file,std::ios::binary);
        if (!observation_file) throw std::runtime_error("cannot open observation file");
        observation_file.imbue(std::locale::classic());
        const auto& plan=runtime.plan();
        const auto step=cpu::gdn_host_step(plan.options.gdn_simd);
        observation.emplace(observation_file,"cpu",trial.observe_pos,trial.observe_timing,
                            plan.weights.variant,model.bytes,model.parts.size(),trial.observe_qsa_layer,
                            observe::CpuModes{gqa_name(plan.options.gqa),
                                step==cpu::detail::gdn_step_reference?"scalar":"avx2_fma"});
    }
    observe::CpuTraceScope tracing(observation?&*observation:nullptr);
#endif
    const auto result=runtime.run(trial.request,cb);
    text.finish();
    report_result(result,runtime,trial);
    return result.reason=="cancelled"?130:0;
}
} // namespace

#ifdef _WIN32
int wmain(int argc,wchar_t** argv) try {
    SetConsoleOutputCP(CP_UTF8);
    std::cout.imbue(std::locale::classic());std::cerr.imbue(std::locale::classic());
    std::vector<std::string> args;
    for (int i=1;i<argc;++i) {
        const auto utf8=std::filesystem::path(argv[i]).u8string();
        args.emplace_back(utf8.begin(),utf8.end());
    }
    return run(args);
#else
int main(int argc,char** argv) try {
    std::cout.imbue(std::locale::classic());std::cerr.imbue(std::locale::classic());
    return run(std::vector<std::string>(argv+1,argv+argc));
#endif
} catch (const ae::qwen::LoadCancelled& e) {
    std::cerr<<name<<": "<<e.what()<<'\n';
    return 130;
} catch (const std::exception& e) {
    std::cerr<<name<<": "<<e.what()<<'\n';
    return 2;
}
