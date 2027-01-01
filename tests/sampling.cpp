#include "execution/sampling.hpp"

#include <array>
#include <iostream>
#include <stdexcept>

using ae::Sampler;
using ae::Sampling;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() try {
    const std::array scores{2.f, 1.25f, .5f};
    Sampler presence(Sampling{.presence_penalty=2, .penalty_last_n=1});
    for (int id : {0,1,0,1})
        check(presence.sample(scores)==id, "rolling window eviction");
    Sampler freq(Sampling{.frequency_penalty=.5f});
    for (int id : {0,0,1,0})
        check(freq.sample(scores)==id, "frequency count");
    Sampler reward(Sampling{.presence_penalty=-1});
    check(reward.sample(scores)==0 && reward.sample(std::array{1.f,1.5f})==0, "negative penalty");
    Sampler repeat(Sampling{.repetition_penalty=2});
    check(repeat.sample(scores)==0 && repeat.sample(std::array{-1.f,-1.5f})==1,
          "negative logits require multiplication");
    Sampler disabled(Sampling{.presence_penalty=2, .penalty_last_n=0});
    check(!Sampling{}.host_selection() && disabled.sample(scores)==0 && disabled.sample(scores)==0,
          "neutral settings");

    // Only after temperature scaling does the runner-up fall below min-p.
    Sampler floor(Sampling{.temperature=.5f, .min_p=.3f});
    for (int i=0;i<32;++i) check(floor.sample(scores)==0, "relative probability threshold");

    // Verify that a failed GPU prefix proof cannot advance history or RNG.
    constexpr ae::RankedToken rank[]={{2,0},{1.25f,1},{.5f,2},{-5,3},{-10,4}};
    constexpr std::array row{2.f,1.25f,.5f,-5.f,-10.f};
    for (auto k : {0u,1u,2u}) {
        Sampling cfg{.temperature=.9f, .top_p=.95f, .top_k=k, .presence_penalty=.7f,
                     .frequency_penalty=.4f, .repetition_penalty=1.15f, .min_p=.1f, .penalty_last_n=3};
        Sampler full(cfg), ranked(cfg);
        for (int i=0;i<40;++i) {
            check(!ranked.try_ranked(std::span(rank).first(1)), "accepted ambiguous prefix");
            check(ranked.try_ranked(rank)==full.sample(row) && ranked.preview()==full.preview(),
                  "ranked and full sampling diverged");
        }
    }
    for (Sampling s : {Sampling{.presence_penalty=-3}, Sampling{.frequency_penalty=3},
                       Sampling{.repetition_penalty=0}, Sampling{.min_p=2}, Sampling{.penalty_last_n=-2}}) {
        try { s.validate(); } catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("invalid sampling parameter accepted");
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
