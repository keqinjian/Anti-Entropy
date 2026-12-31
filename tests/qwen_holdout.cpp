// Cold Qwen4 replays. Use identical IDs for every arithmetic profile.
// A one-token probe materializes the entire next-token distribution.
// Free generation writes only token IDs and leaves the sampler on device.
#include <anti_entropy/engine.hpp>
#include <array>
#include <fstream>
#include <iostream>
#include <iterator>

using namespace ae;
namespace fs=std::filesystem;

static void save_ids(const fs::path& file,std::span<const int> ids) {
    std::ofstream out(file);
    for (int id:ids) out<<id<<' ';
    if (!out.flush()) throw std::runtime_error("cannot write token IDs");
}

int main(int argc,char** argv) try {
    const std::string_view option=argc==6 ? argv[5] : "";
    if (argc<5 || argc>6 || (!option.empty() && option!="--mtp" && option!="--no-projection-cache"))
        throw std::runtime_error("ae_qwen_holdout MODEL tokens|MODE SUITE OUT [--mtp|--no-projection-cache]");
    const auto model=read_model(std::array{fs::path(argv[1])});
    const std::string_view mode=argv[2];
    const fs::path suite=argv[3], input=suite.parent_path(), out=argv[4];
    fs::create_directories(out);
    std::ifstream index(suite);
    if (!index) throw std::runtime_error("cannot read manifest");
    std::string name;
    unsigned limit;
    if (mode=="tokens") {
        qwen::Tokenizer tokenizer(model.parts.front());
        while (index>>name>>limit) {
            std::ifstream f(input/(name+".txt"),std::ios::binary);
            std::string text{std::istreambuf_iterator<char>(f),{}};
            if (text.empty()) throw std::runtime_error("empty prompt "+name);
            save_ids(out/(name+".ids"),tokenizer.chat(text,qwen::Effort::xhigh));
        }
        return 0;
    }

    Limits limits;
    limits.cores=4;
    limits.gpus={0};
    limits.ram=24576*MiB;
    limits.caps={45056*MiB};
    limit_cores(limits.cores);
    auto host=probe(limits.gpus);
    Request req;
    req.window=4096;
    req.context=40960;
    req.sgemm=true;
    req.max_tokens=6144;
    req.projection_cache=option=="--no-projection-cache" ? 0 : UINT64_MAX;
    req.matmul=parse_matmul(mode);
    if (option=="--mtp") { req.mtp=2; req.lookup=7; }
    Callbacks audit;
    Engine engine(model,host,limits,req,audit);
    while (index>>name>>limit) {
        std::ifstream file(input/(name+".ids"));
        req.ids.assign(std::istream_iterator<int>(file),{});
        if (req.ids.empty() || !limit) throw std::runtime_error("invalid example "+name);
        req.max_tokens=limit;
        const bool probe=limit==1;
        if (probe && req.mtp) throw std::runtime_error("run distribution probes without MTP");
        Callbacks callbacks;
        bool saved=false;
        if (probe) callbacks.on_sample=[&](std::span<const float> logits,int) {
            std::ofstream f(out/(name+".bin"),std::ios::binary);
            f.write(reinterpret_cast<const char*>(logits.data()),logits.size_bytes());
            if (!f.flush() || logits.empty()) throw std::runtime_error("invalid logits "+name);
            saved=true;
        };
        const auto c=engine.run(req,callbacks);
        if (c.prompt_tokens!=req.ids.size() || c.cached_tokens || c.generated.empty() || (probe && !saved))
            throw std::runtime_error("invalid cold replay "+name);
        save_ids(out/(name+".ids"),c.generated);
        const auto& r=c.prefill_experts;
        std::cout<<name<<" "<<c.prompt_tokens<<" "<<c.generated.size()<<" "<<c.reason<<" "
                 <<r.fp32<<" "<<r.i8x2<<" "<<r.i8x3<<" "<<r.i8x4<<" "<<r.f16<<" "
                 <<c.prefill_dense.f16<<std::endl;
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
