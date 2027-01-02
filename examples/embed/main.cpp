#include <anti_entropy/engine.hpp>
#include <array>
#include <iostream>
#include <stdexcept>

int main(int argc,char** argv) try {
    const bool cpu=argc==3 && std::string_view(argv[2])=="--cpu";
    if (argc!=2 && !cpu) {
        std::cerr<<"usage: embed WEIGHTS_DIRECTORY [--cpu]\n";
        return 2;
    }
    auto model=ae::read_model(std::array{std::filesystem::u8path(argv[1])});
    std::cout<<model.count<<" tensors\n";
    ae::Limits budget;
#ifdef AE_CUDA
    if (!cpu) {
        budget.gpus={0};
        budget.caps={32*1024*ae::MiB};
    }
#else
    if (!cpu) return 0; // Preserve the lightweight catalog example.
#endif
    auto host=ae::probe_limited(budget.gpus,budget.cores);
    if (!budget.cores || budget.cores>host.cores)
        throw std::runtime_error("invalid physical CPU budget");
    ae::Request settings;
    const auto flash=ae::flash::matches(model);
    settings.context=flash?2048:4096;
    settings.prefix_cache=!flash;
    if (!cpu)
        settings=ae::recommend(model,host,budget,settings,ae::Goal::balanced);
    ae::Engine engine(model,host,budget,settings);
    ae::Callbacks cb;
    cb.emit=[](std::string_view piece){ std::cout<<piece<<std::flush; };
    ae::Request query;
    query.prompt="Return only the number. What is 19 + 23?";
    query.max_tokens=16;
    const auto tokens=engine.input_tokens(query);
    auto result=engine.run(query,cb);
    if (result.prompt_tokens!=tokens) return 1;
    std::cout<<'\n';
    if (result.reason!="stop") return 1;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
