#include <anti_entropy/engine.hpp>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

// Greedy one-row steps make the uninterrupted decode a bitwise reference
// for the first row after a rewind, independent of the prefix lookup.
static void rolling(const ae::Model& model,const ae::Host& host,const ae::Limits& limits) {
    using namespace ae;
    Request req;
    req.context=req.kv_pool_tokens=4096;
    req.window=2048;
    req.parallel=2;
    req.prefix_cache=req.batch_decode=true;
#ifdef AE_CUBLAS
    req.sgemm=true;
#endif
    req.messages={
        {"user","请依次查询首尾工单号，然后按升序逐行列出范围内的全部工单号。包含首尾，不得省略，只输出编号。"},
        {"assistant","","",{{"a","first_ticket",{}}}},
        {"tool","10000",{},{},"a"},
        {"assistant","","",{{"b","last_ticket",{}}}},
        {"tool","10999",{},{},"b"},
        {"user","请用中文详细介绍归并排序的原理、实现、复杂度、稳定性和各种变体，并给出 Python、Java 和 C++ 三种语言的完整实现及测试代码。"}};
    constexpr unsigned cut=513;
    req.max_tokens=cut+2;
    Engine engine(model,host,limits,req);
    Request branch;
    branch.max_tokens=1;
    std::vector<float> uninterrupted;
    unsigned index=0;
    Callbacks trace;
    trace.on_input=[&](auto ids){ branch.ids.assign(ids.begin(),ids.end()); };
    trace.on_sample=[&](auto scores,int) {
        if (index++==cut) uninterrupted.assign(scores.begin(),scores.end());
    };
    auto original=engine.run(req,trace);
    if (original.generated.size()!=req.max_tokens || uninterrupted.empty() || original.cached_tokens)
        throw std::runtime_error("expected a cold decode past the checkpoint, got "+
                                 std::to_string(original.generated.size())+" tokens ("+original.reason+")");
    branch.ids.insert(branch.ids.end(),original.generated.begin(),original.generated.begin()+cut);
    const auto n=branch.ids.size();
    auto sample=[&](size_t hit) {
        std::vector<float> result;
        Callbacks capture;
        capture.on_sample=[&](auto scores,int){ result.assign(scores.begin(),scores.end()); };
        auto out=engine.run(branch,capture);
        if (out.cached_tokens!=hit || result.empty())
            throw std::runtime_error("expected "+std::to_string(hit)+" cached tokens, got "+std::to_string(out.cached_tokens));
        return result;
    };
    auto same=[](const auto& a,const auto& b) {
        return a.size()==b.size() && !std::memcmp(a.data(),b.data(),a.size()*sizeof(float));
    };
    branch.principal="guest";
    const auto cold=sample(0);
    branch.principal=req.principal;
    if (!same(sample(n-1),uninterrupted) || !same(sample(n),uninterrupted))
        throw std::runtime_error("rewind or exact retry differs from uninterrupted decode");

    // A suffix longer than the window reuses this lane's parked residual.
    // Reserve every page to evict the guest's independent cold reference.
    auto fork=branch;
    for (size_t i=0;fork.ids.size()+1<req.context;++i)
        fork.ids.push_back(original.generated[i%cut]);
    auto rewritten=engine.run(fork);
    if (rewritten.cached_tokens!=n || !rewritten.kv_evicted_tokens || rewritten.prompt_tokens-n<=req.window)
        throw std::runtime_error("branch did not reclaim the shared pool");
    if (!same(sample(0),cold)) throw std::runtime_error("stale state after branch and page reuse");
    std::cout << "512 committed tokens restored, retry and cold replay bit-exact after eviction\n";
}

// Native CUDA replay, opt-in. Prompt and reference tokens from llama.cpp
// b12977 on the same Q6_K_XL + Q8_0 shards (both CPU and CUDA greedy).
// Use the same article on each GPU arrangement. Each question gets an
// independent full replay under another account, including every logit.
static void document(const ae::Model& model,const ae::Host& host,const ae::Limits& limits,
                     const std::filesystem::path& article,std::vector<unsigned> cuts,bool solo) {
    using namespace ae;
    std::ifstream in(article,std::ios::binary);
    std::string text(std::istreambuf_iterator<char>{in},{});
    qwen::Tokenizer tokenizer(model.parts.front());
    auto source=tokenizer.chat(text+"\n\n请从性能、资源和局限三个角度详细评价这份材料。");
    constexpr unsigned prefix=16384;
    if (source.size()<prefix+4096) throw std::invalid_argument("supply a document with at least 20480 tokens");
    Request cfg;
    cfg.context=32768;
    cfg.kv_pool_tokens=solo?0:65536;
    cfg.window=4096;
    cfg.parallel=solo?1:2;
    cfg.mtp=2;
    cfg.history_repair=64; // Exercise the rolling cursor while the document remains hot.
    cfg.prefix_cache=cfg.adaptive_mtp=true;
    cfg.batch_decode=!solo;
    cfg.prefill_helper=!cuts.empty();
    cfg.prefill_cuts=std::move(cuts);
#ifdef AE_CUBLAS
    cfg.sgemm=true;
#endif
    Engine engine(model,host,limits,cfg);
    for (auto suffix:{667u,2683u}) {
        Request r;
        r.principal="first-"+std::to_string(suffix);
        r.ids.assign(source.begin(),source.begin()+prefix+suffix-64);
        r.ids.insert(r.ids.end(),source.end()-64,source.end());
        const bool deep=solo && suffix==2683;
        r.max_tokens=solo?24:96;
        const auto index=r.ids.size()-(deep?9216:40);
        const auto original=r.ids[index];
        r.ids[index]=original==42 ? 43 : 42;
        const auto first=engine.run(r);
        if (first.cached_tokens || (!solo && first.generated.size()<=64))
            throw std::runtime_error("expected cold generation with document checkpoints");
        if (solo) {
            auto follow=r;
            follow.ids.push_back(42);
            follow.max_tokens=1;
            if (engine.run(follow).cached_tokens!=r.ids.size())
                throw std::runtime_error("lost exact prompt before edit");
        }
        r.ids[index]=original;
        std::vector<float> ref;
        Callbacks trace;
        trace.on_sample=[&](auto scores,int){ ref.insert(ref.end(),scores.begin(),scores.end()); };
        r.max_tokens=24;
        const auto warm=engine.run(r,trace);
        r.principal="second-"+std::to_string(suffix);
        size_t count=0;
        trace.on_sample=[&](auto scores,int) {
            if (count+scores.size()>ref.size() || std::memcmp(ref.data()+count,scores.data(),scores.size_bytes()))
                throw std::runtime_error("different logits after document rewind at row "+std::to_string(count/scores.size()));
            count+=scores.size();
        };
        const auto cold=engine.run(r,trace);
        const auto expected=deep?8192u:prefix;
        if (first.document_prefix.retained_tokens!=prefix || warm.document_prefix.restored_tokens!=expected ||
            warm.cached_tokens!=expected || cold.cached_tokens || warm.generated!=cold.generated ||
            !count || count!=ref.size() || (!cfg.prefill_cuts.empty() && !cold.document_prefix.relay_bytes))
            throw std::runtime_error("wrong document boundary or different cold execution");
        std::cout<<"suffix="<<suffix<<" reused="<<warm.cached_tokens<<" identical="<<count
                 <<" cold_ms="<<cold.first_ms<<" warm_ms="<<warm.first_ms
                 <<" mark_bytes="<<cold.document_prefix.relay_bytes<<" repaired="<<warm.repaired<<'\n';
    }
}

#ifdef _WIN32
int wmain(int argc,wchar_t** argv) try {
#else
int main(int argc,char** argv) try {
#endif
    using namespace ae;
    const bool checkpoint=argc==3 && std::filesystem::path(argv[2])=="--rolling";
    const bool solo=argc==4 && std::filesystem::path(argv[2])=="--solo-edit";
    const bool branch=solo || (argc>=4 && std::filesystem::path(argv[2])=="--document");
    if (argc!=2 && !checkpoint && !branch)
        throw std::runtime_error("ae_replay_test DIR [--rolling | --solo-edit FILE | --document FILE [HELPER_END ...]]");
    Limits limits;
    limits.gpus={0};
    limits.caps={UINT64_MAX};
    std::vector<unsigned> cuts;
    if (branch) {
        limits.pinned=768*MiB;
        limits.ram=24576*MiB;
        limits.reserve=1536*MiB;
        for (int i=4;i<argc;++i) {
            cuts.push_back(unsigned(std::stoul(std::filesystem::path(argv[i]).string())));
            limits.gpus.push_back(i-3);
            limits.caps.push_back(UINT64_MAX);
        }
    }
    auto host=probe(limits.gpus);
    limit_cores(limits.cores);
    auto model=read_model(std::array{std::filesystem::path(argv[1])});
    if (branch) {
        document(model,host,limits,argv[3],std::move(cuts),solo);
        return 0;
    }
    if (checkpoint) {
        rolling(model,host,limits);
        return 0;
    }
    // This is a planning check. Do not load an extra copy of the model.
    auto small=limits;
    small.caps[0]=8192*MiB;
    small.ram=32768*MiB;
    Request four;
    four.context=4096;
    four.parallel=4;
#ifdef AE_CUBLAS
    // Projection reuse must remain optional throughout the streaming search.
    four.projection_cache=UINT64_MAX;
    four.messages.push_back({"user","只读计划。",{}});
    four.tools={R"({"name":"check","parameters":{"type":"object"}})"};
    four.effort=qwen::Effort::high;
#endif
    auto selected=recommend(model,host,small,four,Goal::balanced);
    if (!selected.ids.empty() || selected.effort!=four.effort || selected.tools!=four.tools ||
        selected.messages.size()!=four.messages.size() ||
        (!four.messages.empty() && selected.messages.front().content!=four.messages.front().content))
        throw std::runtime_error("automatic planning changed the chat input");
    if (selected.context!=4096 || selected.parallel!=4 || selected.window<256 ||
        !selected.batch_decode || selected.mtp || selected.lookup || selected.plan_only)
        throw std::runtime_error("small GPU lost its prefill window or capacity");

    qwen::Request req;
    req.prompt="只回答数字：19加23等于几？";
    req.max_tokens=6;
    std::string output;
    qwen::Callbacks cb;
    cb.emit=[&](std::string_view text){ output.append(text); };
    cb.on_sample=[&](std::span<const float> logits,int id) {
        if (!output.empty()) return;
        double mass=0;
        for (float score : logits) mass+=std::exp(double(score)-logits[id]);
        // Quantized kernels may disagree on tail ordering. The peak and
        // confidence are stable across both independent references.
        if (id!=19 || !(mass<1.002)) throw std::runtime_error("first token drift");
    };
    req.prefix_cache=true;
    qwen::Runtime runtime(model,host,limits,req);
    auto result=runtime.run(req,cb);
    if (result.prompt_tokens!=35 || result.generated!=std::vector{19,17,248046}
        || output!="42" || result.reason!="stop" || result.row_reads!=(35+2)*16)
        throw std::runtime_error("end-to-end Qwen4 replay mismatch");
    auto repeated=runtime.run(req);
    if (repeated.generated!=result.generated || repeated.cached_tokens!=35 || repeated.row_reads!=32)
        throw std::runtime_error("cached prompt did not restore both history and logits");
    req.principal="other";
    auto isolated=runtime.run(req);
    if (isolated.cached_tokens || isolated.generated!=result.generated)
        throw std::runtime_error("prefix escaped its principal");
    int emitted=0;
    cb.on_sample={};
    cb.emit=[&](auto){ ++emitted; };
    cb.cancelled=[&]{ return emitted!=0; };
    // Cancel on the first write, including when it exhausts the budget.
    for (unsigned budget:{6u,1u}) {
        req.max_tokens=budget;
        emitted=0;
        auto cancelled=runtime.run(req,cb);
        if (cancelled.reason!="cancelled" || cancelled.generated.size()!=1 || runtime.run(req).cached_tokens)
            throw std::runtime_error("cancelled continuation left live history");
    }
    std::cout << "35 input tokens, 42, EOS, 592 PLE rows\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
