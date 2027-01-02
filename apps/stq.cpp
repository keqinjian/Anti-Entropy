// Resident STQ runner. JSONL and the optional HTTP API share one session.
#include "core/resources.hpp"
#include "execution/stq_session.hpp"
#include "model/stq.hpp"
#include "cli_runtime.hpp"
#include <nlohmann/json.hpp>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {
using namespace ae;
using json=nlohmann::json;

int natural(const json& value,const char* field) {
    if (!value.is_number_integer() || value.get<std::uint64_t>()>std::numeric_limits<int>::max())
        throw std::invalid_argument(std::string(field)+" must be a nonnegative int32");
    return value.get<int>();
}

json run(stq::Session& session,const json& req) {
    qwen::Request r;
    if (req.contains("ids"))
        for (const auto& id:req.at("ids").get_ref<const json::array_t&>())
            r.ids.push_back(natural(id,"token id"));
    if (req.contains("messages"))
        for (const auto& m:req.at("messages").get_ref<const json::array_t&>())
            r.messages.push_back({m.at("role").get<std::string>(),m.at("content").get<std::string>()});
    if (req.contains("prompt")) r.prompt=req.at("prompt").get<std::string>();
    r.max_tokens=req.contains("max_tokens") ? natural(req.at("max_tokens"),"max_tokens") : 128;
    r.prefix_cache=req.value("reuse",true);
    if (req.contains("reasoning_effort"))
        r.effort=qwen::parse_effort(req.at("reasoning_effort").get_ref<const std::string&>());
    r.preserve_thinking=req.value("preserve_thinking",false);
    r.sampling.temperature=req.value("temperature",0.f);
    r.sampling.top_p=req.value("top_p",1.f);
    if (req.contains("top_k")) r.sampling.top_k=natural(req.at("top_k"),"top_k");
    if (req.contains("seed")) r.sampling.seed=natural(req.at("seed"),"seed");
    stq::Verification v;
    v.draft=req.value("draft",false);
    v.variable=req.value("variable",true);
    v.confidence=req.value("confidence",true);
    if (req.contains("verify_rows")) v.rows=natural(req.at("verify_rows"),"verify_rows");
    auto backoff=req.value("draft_backoff",std::string("adaptive"));
    if (backoff=="legacy") v.backoff=stq::Backoff::legacy;
    else if (backoff=="off") v.backoff=stq::Backoff::off;
    else if (backoff!="adaptive") throw std::invalid_argument("draft_backoff must be adaptive, legacy or off");

    std::string text;
    qwen::Callbacks cb;
    cb.emit=[&](std::string_view part) { text+=part; };
    auto result=session.run(r,v,cb);
    auto& c=result.completion;
    auto& out=c.generated;
    const bool stop=c.reason=="stop";
    if (stop) out.pop_back();
    const auto& plan=result.plan;
    const auto& schedule=result.schedule;
    return {{"text",text},{"ids",out},{"prompt",c.prompt_tokens},{"reused",c.cached_tokens},{"tokens",out.size()},{"stop",stop},
            {"history_common_tokens",c.history_common_tokens},{"history_gap_tokens",c.history_gap_tokens()},
            {"ttft_ms",c.first_ms},{"wall_ms",c.first_ms+c.decode_ms},{"decode",out.size()>1?(out.size()-1)*1000/c.decode_ms:0},
            {"columns",result.column_windows},{"windows",plan.batches},{"hits",plan.accepted},{"verify_ms",plan.parallel_ms},
            {"width_counts",schedule.width.counts},{"width_ms",schedule.width.price},{"draft_reused",result.draft_reused},
            {"native_ms",plan.native_ms},{"native_tokens",plan.native_tokens},
            {"pauses",plan.pauses},{"backoff_tokens",result.backoff_tokens},{"draft_backoff",backoff},
            {"cold_ms",schedule.cold_ms},{"short_ms",schedule.short_ms},{"wide_ms",plan.parallel_ms-schedule.short_ms},
            {"short_windows",result.short_windows},{"proposal_ms",result.proposal_ms},
            {"target_ms",result.target_ms},{"commit_ms",result.commit_ms}};
}

#ifdef AE_SERVER
server::Options listener(int port,int ctx) {
    auto options=cli::local_options(port);
    options.model="qwen4-35b-a3b-stq";
    options.features.vision=false;
    options.native_matmul="stq4-native";
    options.draft_backend="dflash2";
    options.runtime.lookup=7;
    options.context=ctx;
    options.max_tokens=std::min(1024,ctx/2);
    server::validate(options);
    return options;
}
#endif
}

#ifdef _WIN32
int wmain(int argc,wchar_t** argv)
#else
int main(int argc,char** argv)
#endif
try {
    if (argc<2) throw std::invalid_argument("ae_stq model.basalt [chunk] [context] [--serve PORT]");
    auto dimension=[](const auto* text) {
        size_t used;
        int n=std::stoi(text,&used);
        if (text[used]) throw std::invalid_argument("window, context and port must be integers");
        return n;
    };
    const int chunk=argc>2?dimension(argv[2]):1024,ctx=argc>3?dimension(argv[3]):16384;
    if (chunk<8 || chunk>2048 || chunk>ctx || ctx>262144) throw std::invalid_argument("invalid window or context");
#ifdef AE_SERVER
    const bool http=argc==6 && std::filesystem::path(argv[4])=="--serve";
    server::Options options;
    if (http) {
        int port=dimension(argv[5]);
        if (port<0 || port>65535) throw std::invalid_argument("invalid server port");
        options=listener(port,ctx);
    }
#else
    constexpr bool http=false;
#endif
    if (argc>4 && !http) throw std::invalid_argument("unexpected STQ runner arguments");
    ae::require_cuda_host();
    cuda::check(cudaSetDevice(0));
    stq::Container file(argv[1]);
    stq::Session session(file,ctx,chunk);
#ifdef AE_SERVER
    if (http) {
        options.count_input=[&](const server::Request& req) { return session.input_tokens(req.native()); };
        cli::listen(options,[&](const server::Request& req,const qwen::Callbacks& cb) {
            auto r=req.native();
            r.prefix_cache=true;
            stq::Verification verify;
            verify.draft=true;
            return session.run(r,verify,cb).completion;
        });
        return 0;
    }
#endif
    std::cerr<<"ready\n";
    for (std::string line;std::getline(std::cin,line);) {
        json result;
        try { result=run(session,json::parse(line)); }
        catch (const json::exception& e) { result={{"error",e.what()}}; }
        catch (const std::invalid_argument& e) { result={{"error",e.what()}}; }
        std::cout<<result.dump(-1,' ',false,json::error_handler_t::replace)<<std::endl;
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
