#include <anti_entropy/engine.hpp>
#include "flash/layers.hpp"
#ifdef AE_CUDA
#include "bonsai/runtime.hpp"
#endif
#include <array>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace ae;
void check(bool ok,const char* detail) {
    if (!ok) throw std::runtime_error(detail);
}

template<class F>
void rejects(F&& run,std::string_view message) {
    try {
        run();
    } catch (const std::exception& e) {
        if (std::string_view(e.what()).find(message)!=std::string_view::npos) return;
        throw;
    }
    throw std::runtime_error("expected rejection: "+std::string(message));
}

struct Fixture {
    std::filesystem::path path;
    explicit Fixture(std::filesystem::path p):path(std::move(p)) {
        // Only one scalar of metadata is read from the file; no tensors or
        // tokenizer are loaded. This is a plan fixture, not valid weights.
        std::ofstream out(path,std::ios::binary|std::ios::trunc);
        const std::array<char,4> one{1,0,0,0};
        out.write(one.data(),one.size());
        if (!out) throw std::runtime_error("cannot write Flash plan metadata");
    }
    ~Fixture() { std::error_code error; std::filesystem::remove(path,error); }
};

Model flash_model(const std::filesystem::path& path) {
    Model m;
    m.parts.resize(2);
    auto& c=m.parts.front();
    c.path=path;
    c.meta={{"general.architecture","qwen4exp"},{"qwen4exp.block_count","48"},
        {"qwen4exp.embedding_length","2560"},{"qwen4exp.hyper_connection.count","4"},
        {"qwen4exp.hyper_connection.low_rank","320"},{"qwen4exp.full_attention_interval","4"},
        {"qwen4exp.attention.head_count","24"},{"qwen4exp.attention.head_count_kv","2"},
        {"qwen4exp.attention.key_length","256"},{"qwen4exp.attention.value_length","256"},
        {"qwen4exp.attention.indexer.top_k","2048"},{"qwen4exp.context_length","262144"},
        {"qwen4exp.attention.indexer.head_count","4"},{"qwen4exp.attention.indexer.key_length","128"},
        {"qwen4exp.rope.dimension_count","64"},{"qwen4exp.ssm.state_size","128"},
        {"qwen4exp.ssm.group_count","16"},{"qwen4exp.ssm.time_step_rank","48"},
        {"qwen4exp.ssm.conv_kernel","4"},{"qwen4exp.ssm.inner_size","6144"},
        {"qwen4exp.expert_count","512"},{"qwen4exp.expert_used_count","10"},
        {"qwen4exp.expert_feed_forward_length","640"},{"qwen4exp.expert_shared_feed_forward_length","640"},
        {"qwen4exp.ple.ngram_size","3"},{"qwen4exp.ple.conv_kernel","4"},
        {"qwen4exp.ple.heads_per_ngram","8"},{"qwen4exp.embedding_length_per_layer_input","160"},
        {"qwen4exp.rope.freq_base","10000000"}};
    c.arrays.emplace("qwen4exp.ple.layers",Container::Array{0,4,1,4}); // GGUF uint32.
    c.tensors.push_back({"output.weight",{32,2},"F16",0,128});
    m.bytes=1024; // 128 packed trunk bytes, 896 remaining on disk.
    return m;
}
}

int main(int argc,char** argv) try {
    using namespace ae;
    check(argc==2,"expected fixture path");
    Fixture fixture(argv[1]);
    const auto m=flash_model(fixture.path);
    const Host h{4,8192*MiB,8192*MiB,{}};
    Limits l;
    l.cores=2;
    Request r;
    r.context=64;
    r.window=32;
    r.plan_only=true;
    r.prefix_cache=true;

    check(features(m).id=="qwen3.8-flash-next-q8g","Flash identity changed");
    check(!boost_matmul(m,h,l,r),"CPU boost must not invent GPU recipes");
#ifndef AE_CUDA
    rejects([&]{recommend(m,h,l,r,Goal::balanced);},"needs the AE_CUDA build");
#endif
    qwen::Plan common{},legacy{};
    unsigned called=0;
    Callbacks cb;
    cb.on_plan=[&](const auto& p){common=p;++called;};
    cb.emit=[](auto){throw std::runtime_error("plan emitted model output");};
    const auto result=infer_once(m,h,l,r,cb);
    check(called==1 && result.generated.empty(),"plan-only completion has invalid callbacks");
    cb.on_plan=[&](const auto& p){legacy=p;};
    flash::generate(m,h,l,r,cb);
    check(common.stages.empty() && common.context==64 && common.window==16 &&
          common.parallel==1 && common.prefix_cache && !common.graph &&
          common.matmul==MatmulMode::strict && !common.cpu_int8 &&
          common.kv_storage()==KvStorage::f32 && common.host_weights==256 &&
          common.disk_weights==896 && common.workspace==legacy.workspace &&
          common.host_weights==legacy.host_weights && common.ple_mapping_bytes==legacy.ple_mapping_bytes,
          "common CPU plan differs from existing Flash placement");

    // The numerical opt-in is still priced by the actual Flash backend.
    // Some hosts cannot run its AVX2/FMA/F16C implementation.
    auto int8=r;
    int8.cpu_int8=true;
    qwen::Plan int8_plan{};
    cb.on_plan=[&](const auto& p){int8_plan=p;};
    bool supports_int8=true;
    try {
        flash::generate(m,h,l,int8,cb);
    } catch (const std::invalid_argument& e) {
        if (std::string_view(e.what()).find("requires AVX2, FMA and F16C")==std::string_view::npos) throw;
        supports_int8=false;
    }
    if (supports_int8) {
        qwen::Plan actual{};
        cb.on_plan=[&](const auto& p){actual=p;};
        infer_once(m,h,l,int8,cb);
        check(actual.cpu_int8 && actual.workspace==int8_plan.workspace && actual.workspace>common.workspace &&
              actual.matmul==MatmulMode::strict && actual.kv_storage()==KvStorage::f32,
              "common CPU INT8 changes the existing numerical opt-in");
    } else {
        rejects([&]{infer_once(m,h,l,int8);},"requires AVX2, FMA and F16C");
    }

    auto deny_both=[&](const Model& model,const Limits& grant,const Request& request,std::string_view reason) {
        rejects([&]{infer_once(model,h,grant,request);},reason);
        rejects([&]{Engine engine(model,h,grant,request);},reason);
    };
    auto q4=m;
    q4.parts.front().meta["qwen4exp.expert_count"]="256";
    q4.parts.front().meta["qwen4exp.block_count"]="41";
    deny_both(q4,l,r,"CPU inference requires Flash Next");
    Model bonsai;
    bonsai.parts.resize(1);
    bonsai.parts.front().meta={{"general.architecture","qwen35"},{"qwen35.block_count","24"},
        {"prism.hadamard.version","2"}};
    deny_both(bonsai,l,r,"CPU inference requires Flash Next");
    // Qwen4-only controls must not be silently accepted as Strict by
    // either the common API or a direct backend entry point.
    auto deny_boost=[&](const Request& request,std::string_view reason) {
        deny_both(m,l,request,reason);
        rejects([&]{flash::generate(m,h,l,request);},reason);
        rejects([&]{flash::detail::plan(m,h,l,request);},reason);
#ifdef AE_CUDA
        auto gpu=l;
        gpu.gpus={0};
        gpu.caps={8*1024*MiB};
        // Reject from the model planner before touching a GPU or tokenizer.
        deny_both(bonsai,gpu,request,reason);
        rejects([&]{ae::bonsai::generate(bonsai,h,gpu,request);},reason);
        // Duet does not configure a new layout for the guest. Validate
        // either lane before looking for a resident graph or GPU state.
        flash::Runtime lazy(m,h,l);
        for (unsigned lane:{0u,1u}) {
            std::array<Request,2> pair{r,r};
            pair[lane]=request;
            rejects([&]{lazy.run_duet(pair);},reason);
        }
#endif
    };
    auto precision=r;
    precision.fast_attention=true;
    deny_boost(precision,"--boost-attention requires Qwen4 guarded Boost");
    precision=r;
    precision.boost_prefix=0;
    deny_boost(precision,"--boost-prefix requires Qwen4 guarded Boost");
#ifndef AE_CUDA
    auto gpu=l;
    gpu.gpus={0};
    deny_both(m,gpu,r,"GPU inference needs the AE_CUDA build");
    rejects([&]{recommend(m,h,gpu,r,Goal::balanced);},"needs the AE_CUDA build");
#endif
    auto tight=l;
    tight.ram=common.workspace+common.host_weights-1;
    deny_both(m,tight,r,"RAM");
    auto too_many=l;
    too_many.cores=h.cores+1;
    deny_both(m,too_many,r,"unavailable Flash CPU cores");
    auto bad=r;
    bad.kv_format=qwen::KvFormat::f16;
    deny_both(m,l,bad,"need CUDA");
    bad=r;
    bad.dispatch=qwen::Dispatch::graph;
    deny_both(m,l,bad,"graph requires CUDA");
    bad=r;
    bad.stream_owner=1;
    deny_both(m,l,bad,"requires Qwen4");
    std::cout<<"common CPU engine dispatch and metadata-only plan passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
