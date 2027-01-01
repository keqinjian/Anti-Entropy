#include <anti_entropy/engine.hpp>
#include <array>
#include <iostream>
#include <stdexcept>

int main(int argc,char** argv) try {
    if (argc!=2) {
        std::cerr<<"usage: embed WEIGHTS_DIRECTORY\n";
        return 2;
    }
    auto model=ae::read_model(std::array{std::filesystem::u8path(argv[1])});
    std::cout<<model.count<<" tensors\n";
#ifdef AE_CUDA
    ae::Limits budget;
    budget.gpus={0};
    budget.caps={32*1024*ae::MiB};
    auto host=ae::probe_limited(budget.gpus,budget.cores);
    if (!budget.cores || budget.cores>host.cores)
        throw std::runtime_error("invalid physical CPU budget");
    ae::Request settings;
    const auto flash=ae::flash::matches(model);
    settings.context=flash?2048:4096;
    settings.prefix_cache=!flash;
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
#endif
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
