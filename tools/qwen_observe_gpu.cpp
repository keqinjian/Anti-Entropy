// Private fixed-input, single-card eager Strict reference. This intentionally
// neither enables OperatorProbe::active nor modifies a CUDA kernel/dispatch.
#include <anti_entropy/engine.hpp>
#include "execution/operator_probe.hpp"
#include "execution/qwen_observe.hpp"
#include "model/qwen4_profile.hpp"
#include "../apps/cli_runtime.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <locale>
#include <set>
#include <vector>

namespace {
using namespace ae;
using namespace ae::qwen;
namespace obs=ae::qwen::observe;
using cuda::check;

struct Probe final : ae::qwen::detail::QwenDiagnosticProbe {
    obs::Trace& trace;
    std::span<const int> history;
    std::size_t rows=0,start=0;
    std::array<float,8192> row{};
    explicit Probe(obs::Trace& t,std::span<const int> ids):trace(t),history(ids) {}
    template<class T> void copy(T* dst,const T* src,std::size_t size,cudaStream_t s) {
        check(cudaMemcpyAsync(dst,src,size*sizeof(T),cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
    }
    void vectors(int layer,int n,std::string_view boundary,const float* data,std::size_t width,cudaStream_t s) {
        if (n<1 || std::size_t(n)!=rows || width>row.size()) throw std::logic_error("invalid CUDA observation tile");
        trace.each([&](auto pos,auto offset) {
            copy(row.data(),data+offset*width,width,s);
            trace.vector(pos,layer,boundary,std::span(row).first(width));
        });
    }
    void layer_enter(int layer,int pos,int n,const Workspace& w,cudaStream_t s) override {
        if (!layer) {
            if (pos<0 || n<1 || std::size_t(pos)+std::size_t(n)>history.size())
                throw std::logic_error("unexpected CUDA observation history");
            start=std::size_t(pos); rows=std::size_t(n);
            trace.tile(history,start,rows);
        } else if (!trace.matches_tile(std::size_t(pos),std::size_t(n)))
            throw std::logic_error("CUDA observation tile changed within the backbone");
        vectors(layer,n,"attn_input",w.residual,8192,s);
    }
    void mixed(int layer,int n,bool ffn,const Workspace& w,cudaStream_t s) override {
        if (ffn) vectors(layer,n,"ffn_input",w.residual,8192,s);
        vectors(layer,n,ffn?"ffn_mix":"attn_mix",w.x,2048,s);
    }
    void attended(int layer,int pos,int n,const Workspace& w,const Context& state,cudaStream_t s) override {
        if (layer%4==3) trace.each([&](auto absolute,auto offset) {
            const auto groups=(absolute+1)/4;
            if (groups<=cuda::qsa_selected) { trace.selection(absolute,layer,"qsa_groups",{}); return; }
            if (!state.pages || !state.selected || !state.scores || groups>std::size_t(state.pool_count) || n>16 || pos<0)
                throw std::logic_error("CUDA QSA selection unavailable on this diagnostic path");
            // The <=16-row Strict selector leaves these complete FP32
            // scores live (no long-window interval or sparse-join reuse).
            std::array<int,cuda::qsa_selected> ids;
            std::vector<float> scores(groups);
            copy(ids.data(),state.selected+offset*cuda::qsa_selected,ids.size(),s);
            copy(scores.data(),state.scores+offset*state.pool_count,groups,s);
            trace.selection(absolute,layer,"qsa_groups",ids,{},obs::cutoff(scores,ids));
            if (trace.replay_wanted(absolute,layer)) {
                // Single full stage starts at layer zero. QSA pools survive
                // selecting and attending; read only the causal visible prefix.
                if (!state.index_q || !state.pools || groups>obs::replay_max_groups)
                    throw std::logic_error("QSA replay inputs unavailable");
                std::array<float,512> query;
                std::vector<float> pools(groups*128);
                copy(query.data(),state.index_q+offset*512,query.size(),s);
                copy(pools.data(),state.pools+std::size_t(layer/4)*state.pool_count*128,pools.size(),s);
                trace.qsa_replay(absolute,layer,query,pools,scores);
            }
        });
        vectors(layer,n,"attention",w.attn,4096,s);
    }
    void routes(int layer,int n,const Workspace& w,cudaStream_t s) override {
        if (std::size_t(n)!=rows) throw std::logic_error("unexpected CUDA route rows");
        trace.each([&](auto pos,auto offset) {
            cuda::Routes selected;
            std::array<float,256> scores;
            copy(&selected,w.top+offset,1,s);
            copy(scores.data(),w.scores+offset*256,scores.size(),s);
            std::array<int,8> sorted;
            std::copy(std::begin(selected.ids),std::end(selected.ids),sorted.begin());
            std::sort(sorted.begin(),sorted.end());
            trace.vector(pos,layer,"router_logits",scores);
            trace.selection(pos,layer,"experts",selected.ids,selected.weights,obs::cutoff(scores,sorted));
        });
    }
    void layer_end(int layer,int n,const Workspace& w,cudaStream_t s) override {
        vectors(layer,n,"layer_output",w.residual,8192,s);
    }
};
std::uint64_t number(std::string_view text,std::uint64_t maximum) {
    std::uint64_t n=0;
    auto result=std::from_chars(text.data(),text.data()+text.size(),n);
    if (text.empty() || result.ec!=std::errc{} || result.ptr!=text.data()+text.size() || n>maximum)
        throw std::invalid_argument("invalid numeric argument");
    return n;
}
std::string_view trim(std::string_view text) {
    auto at=text.find_first_not_of(" \t\r\n");
    return at==text.npos?std::string_view{}:text.substr(at,text.find_last_not_of(" \t\r\n")-at+1);
}
template<class T>
std::vector<T> ids(std::string_view text,std::size_t cap,std::uint64_t maximum) {
    std::vector<T> out;
    for (;;) {
        auto comma=text.find(',');
        if (out.size()==cap) throw std::invalid_argument("too many list elements");
        out.push_back(T(number(trim(text.substr(0,comma)),maximum)));
        if (comma==text.npos) break;
        text.remove_prefix(comma+1);
    }
    return out;
}
std::string read_ids(const std::filesystem::path& path) {
    if (!std::filesystem::is_regular_file(path)) throw std::invalid_argument("tokens must be a regular file");
    const auto bytes=std::filesystem::file_size(path);
    if (!bytes || bytes>4*MiB) throw std::invalid_argument("tokens file exceeds four MiB");
    std::ifstream in(path,std::ios::binary);
    std::string text(std::size_t(bytes),'\0');
    if (!in.read(text.data(),std::streamsize(bytes)) || in.peek()!=std::char_traits<char>::eof() || in.bad())
        throw std::runtime_error("cannot read stable tokens file");
    return text;
}
std::filesystem::path path(std::string_view text) {
    return std::filesystem::path(std::u8string(text.begin(),text.end()));
}
void require_unpaused(const std::filesystem::path& executable) {
    namespace fs=std::filesystem;
    const auto check_ancestors=[](fs::path dir) {
        dir=fs::weakly_canonical(fs::absolute(dir));
        while (!dir.empty()) {
            if (fs::exists(dir/".local/PAUSE-CUDA"))
                throw std::runtime_error("CUDA trials paused (.local/PAUSE-CUDA)");
            const auto parent=dir.parent_path();
            if (parent==dir) break;
            dir=parent;
        }
    };
    check_ancestors(fs::current_path());
    check_ancestors(path(AE_QWEN_OBSERVE_SOURCE_DIR));
    check_ancestors(fs::weakly_canonical(fs::absolute(executable)).parent_path());
    ae::require_cuda_host();
}
int run(std::span<const std::string> args,const std::filesystem::path& executable) {
    if (args.empty() || (args.size()==1 && args.front()=="--help")) {
        std::cout<<"ae_qwen_observe_gpu WEIGHTS --tokens-file PATH --observe-file NEW_PATH --observe-pos POS[,POS] "
                    "--gpu N --cores N --ram-mib N --vram-mib N --pinned-mib N --context N --window 1..16 [--observe-qsa-layer L]\n"
                    "Fixed teacher-forced input, one sampled output, resident single-card eager Strict. Diagnostic only.\n";
        return args.empty()?2:0;
    }
    Request r;
    r.max_tokens=1; r.dispatch=Dispatch::eager; r.cpu_sampling=true;
    Limits l;
    std::filesystem::path tokens,output;
    std::vector<std::size_t> positions;
    int replay_layer=-1;
    std::set<std::string_view> seen;
    for (std::size_t i=1;i<args.size();++i) {
        std::string_view k=args[i];
        if (!seen.insert(k).second || ++i>=args.size()) throw std::invalid_argument("duplicate or missing observation argument");
        std::string_view v=args[i];
        constexpr auto mib_max=std::numeric_limits<std::uint64_t>::max()/MiB;
        if (k=="--tokens-file") tokens=path(v);
        else if (k=="--observe-file") output=path(v);
        else if (k=="--observe-pos") positions=ids<std::size_t>(v,obs::max_positions,262143);
        else if (k=="--observe-qsa-layer") replay_layer=int(number(v,39));
        else if (k=="--gpu") l.gpus={int(number(v,std::numeric_limits<int>::max()))};
        else if (k=="--cores") l.cores=unsigned(number(v,std::numeric_limits<unsigned>::max()));
        else if (k=="--ram-mib") l.ram=number(v,mib_max)*MiB;
        else if (k=="--vram-mib") l.caps={number(v,mib_max)*MiB};
        else if (k=="--pinned-mib") l.pinned=number(v,mib_max)*MiB;
        else if (k=="--context") r.context=unsigned(number(v,262144));
        else if (k=="--window") r.window=unsigned(number(v,16));
        else throw std::invalid_argument("unsupported observation argument");
    }
    for (auto key:{"--tokens-file","--observe-file","--observe-pos","--gpu","--cores","--ram-mib","--vram-mib","--pinned-mib","--context","--window"})
        if (!seen.contains(key)) throw std::invalid_argument("all GPU observation inputs and resource grants must be explicit");
    if (!l.ram || !l.cores || !l.pinned || !l.caps.front() || !r.window || r.window>r.context ||
        tokens.empty() || output.empty() || std::filesystem::exists(output))
        throw std::invalid_argument("invalid observation path or resource budget");
    r.ids=ids<int>(read_ids(tokens),r.context,vocab-1);
    check_context(r.ids.size(),r.max_tokens,r.context);
    if (positions.empty() || *std::max_element(positions.begin(),positions.end())>=r.ids.size())
        throw std::invalid_argument("observed positions must be present in the fixed input");
    obs::validate_replay_request(replay_layer,positions,r.window);
    if (replay_layer>=0 && l.ram<=MiB)
        throw std::invalid_argument("QSA replay requires 1 MiB diagnostic RAM reserve");
    require_unpaused(executable);
    auto weights=path(args.front());
    auto model=read_model(std::span(&weights,1));
    if (features(model).id!="qwen4-35b-a3b") throw std::invalid_argument("Qwen4 model required");
    cli::catch_interrupt();
    require_unpaused(executable);
    auto host=probe_limited(l.gpus,l.cores);
    if (l.cores>host.cores) throw std::invalid_argument("requested more physical cores than available");
    if (replay_layer>=0) {
        if (host.free_ram<=MiB) throw std::invalid_argument("QSA replay requires 1 MiB available diagnostic RAM");
        l.ram=std::min(l.ram,host.free_ram)-MiB;
    }
    auto check_plan=[](const Plan& p) {
        if (p.resident!=blocks || p.slots || p.graph || p.stages.size()!=1 || p.window>16 ||
            p.matmul!=MatmulMode::strict || p.kv_half_layers || p.kv_i8_layers)
            throw std::invalid_argument("observation needs a resident eager single-stage Strict FP32 KV Qwen plan");
    };
    // Reject unsuitable plans before constructing a weight-owning runtime.
    {
        auto preview=r;
        preview.plan_only=true;
        bool planned=false;
        Callbacks check;
        check.on_plan=[&](const Plan& p) {check_plan(p); planned=true;};
        infer_once(model,host,l,preview,check);
        if (cli::interrupted) return 130;
        if (!planned) throw std::runtime_error("missing CUDA observation preflight plan");
    }
    require_unpaused(executable);
    if (std::filesystem::exists(output)) throw std::invalid_argument("observation file already exists");
    std::ofstream file(output,std::ios::binary);
    if (!file) throw std::runtime_error("cannot open observation output");
    file.imbue(std::locale::classic());
    obs::Trace trace(file,"cuda-eager",positions,false,inspect_weight_profile(model).variant,model.bytes,model.parts.size(),replay_layer);
    Probe observer(trace,r.ids);
    Callbacks cb;
    cb.on_plan=check_plan;
    cb.on_input=[&](auto actual){
        if (!std::ranges::equal(actual,r.ids)) throw std::runtime_error("actual GPU input differs from fixed IDs");
        trace.begin_run(actual);
    };
    cb.on_sample=[&](std::span<const float> logits,int) {
        if (logits.size()!=vocab) throw std::runtime_error("missing full GPU head logits");
        trace.vector(r.ids.size()-1,blocks,"logits",logits);
    };
    cb.cancelled=[] { return cli::interrupted!=0; };
    Engine engine(model,host,l,r,cb);
    struct Scope {
        explicit Scope(Probe& p) { ae::qwen::detail::QwenDiagnosticProbe::active=&p; }
        ~Scope() { ae::qwen::detail::QwenDiagnosticProbe::active=nullptr; }
    } scope(observer);
    const auto result=engine.run(r,cb);
    if (result.reason=="stop" || result.reason=="length") trace.require_complete();
    trace.finish(result.reason);
    return result.reason=="cancelled"?130:0;
}
} // namespace
#ifdef _WIN32
int wmain(int argc,wchar_t** argv) try {
    std::vector<std::string> args;
    for(int i=1;i<argc;++i) {
        auto text=std::filesystem::path(argv[i]).u8string();
        args.emplace_back(text.begin(),text.end());
    }
    return run(args,std::filesystem::path(argv[0]));
#else
int main(int argc,char** argv) try {
    std::filesystem::path executable(argv[0]);
#ifdef __linux__
    std::error_code error;
    const auto actual=std::filesystem::read_symlink("/proc/self/exe",error);
    if (!error) executable=actual;
#endif
    return run(std::vector<std::string>(argv+1,argv+argc),executable);
#endif
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 2; }
