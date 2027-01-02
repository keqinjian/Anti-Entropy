#include "execution/sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>
#include <iostream>
#include <stdexcept>

using ae::Sampler;
using ae::Sampling;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

namespace {
constexpr auto masked = -std::numeric_limits<float>::infinity();

struct Score { int id; float logit; };

// Independent sort-all oracle. No heap, partial selection or score floor.
// Reproduce the documented ID-order when all candidates fit and score-order
// after truncation or nucleus filtering, with the same fixed RNG conversion.
void compare_plain(std::span<const float> row, Sampling cfg) {
    std::vector<Score> candidates;
    for (std::size_t i=0; i<row.size(); ++i)
        if (row[i]!=masked) candidates.push_back({int(i),row[i]});
    const bool greedy = !cfg.temperature || cfg.top_k==1;
    const bool truncate = cfg.top_k && cfg.top_k<candidates.size();
    const auto higher=[](const Score& a,const Score& b) {
        return a.logit>b.logit || (a.logit==b.logit && a.id<b.id);
    };
    const auto best=std::min_element(candidates.begin(),candidates.end(),higher)->id;
    if (greedy || truncate || cfg.top_p<1) std::sort(candidates.begin(),candidates.end(),higher);
    if (truncate) candidates.resize(cfg.top_k);
    std::mt19937_64 random(cfg.seed);
    Sampler sampler(cfg);
    if (greedy) {
        check(sampler.sample(row)==best && sampler.preview()==random,"plain greedy changed tie or RNG");
        return;
    }
    std::vector<double> cumulative;
    double total=0;
    for (const auto c:candidates) {
        total+=std::exp((double(c.logit)-row[best])/cfg.temperature);
        cumulative.push_back(total);
    }
    if (cfg.top_p<1) {
        const auto threshold=total*cfg.top_p;
        for (auto x:cumulative) if (x>=threshold) { total=x; break; }
    }
    for (unsigned draw=0;draw<8;++draw) {
        const auto needle=double(random()>>11)*0x1p-53*total;
        auto i=std::find_if(cumulative.begin(),cumulative.end(),[&](double x){return x>needle;});
        check(i!=cumulative.end(),"reference draw out of range");
        check(sampler.sample(row)==candidates[i-cumulative.begin()].id && sampler.preview()==random,
              "plain bounded sampling changed selected ID or RNG");
    }
}

void plain_samples() {
    // Keep boundary and representative vocabulary rows deterministic. A
    // vocabulary-sized mask may leave fewer than, exactly, or more than k
    // legal tokens; preserve ID-order draws until truncation is proved.
    for (unsigned n:{4097u,4098u,4099u,4160u,4161u,32768u,151936u,248320u}) {
        std::vector<float> row(n);
        for (unsigned pattern=0;pattern<8;++pattern) {
            std::mt19937 random(n+pattern);
            for (unsigned i=0;i<n;++i) {
                switch (pattern) {
                case 0: row[i]=float(int(random()%201)-100)/16; break;
                case 1: row[i]=float(i)/1000; break;
                case 2: row[i]=float(n-i)/1000; break;
                case 3: row[i]=1; break;
                case 4: row[i]=(i%7) ? masked : float(i/64)/100; break;
                case 5: row[i]=(i%257) ? masked : float(int(random()%101)-50); break;
                case 6: row[i]=(i%2) ? masked : float(int(random()%101)-50); break;
                case 7: row[i]=(random()%2) ? masked : float(int(random()%101)-50); break;
                }
            }
            compare_plain(row,{});
            compare_plain(row,{.temperature=.8f,.top_k=1});
            for (unsigned k:{2u,8u,40u,64u,65u})
                for (float p:{1.f,.93f}) compare_plain(row,{.temperature=.8f,.top_p=p,.top_k=k});
        }
    }
    std::vector<float> row(4500,masked);
    for (unsigned legal:{1u,3u,4u,5u}) {
        std::fill(row.begin(),row.end(),masked);
        for (unsigned i=0;i<legal;++i) row[5+i*400]=float(legal-i);
        for (float p:{1.f,.5f}) compare_plain(row,{.temperature=1.f,.top_p=p,.top_k=4});
    }
    for (unsigned legal:{64u,65u}) {
        std::fill(row.begin(),row.end(),masked);
        for (unsigned i=0;i<legal;++i) row[i*61]=float(i%7);
        for (float p:{1.f,.5f}) compare_plain(row,{.temperature=1.f,.top_p=p,.top_k=64});
    }
    // Force two trims followed by many ties at the last retained score.
    // The first IDs of the highest plateau must win every time.
    std::vector<float> plateaus(3*4160+32);
    for (std::size_t i=0;i<plateaus.size();++i) plateaus[i]=float(i/4160);
    compare_plain(plateaus,{.temperature=1.f,.top_k=64});
    compare_plain(std::array{1.f,3.f,2.f,masked},{.temperature=1.f});
    // Signed zeros, subnormals and finite extremes (exp may underflow),
    // including ties across selection batches.
    std::fill(row.begin(),row.end(),-0.f);
    row.front()=0.f;
    row.back()=std::numeric_limits<float>::denorm_min();
    compare_plain(row,{.temperature=1.f,.top_k=64});
    row[200]=row[4400]=std::numeric_limits<float>::max();
    row[400]=-std::numeric_limits<float>::max();
    compare_plain(row,{});
    compare_plain(row,{.temperature=.7f,.top_k=64});
    for (Sampling cfg:{Sampling{},Sampling{.temperature=1.f,.top_k=40}}) {
        Sampler sampler(cfg);
        const auto initial=sampler.preview();
        for (float invalid:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),masked}) {
            for (auto at:{row.size()-1,row.size()-4097}) for (bool sparse:{false,true}) {
                // Validate both suffix and prefix, including a malformed
                // score after a long masked run or after a finite cutoff.
                std::fill(row.begin(),row.end(),invalid==masked || sparse ? masked : 1.f);
                row[at]=invalid;
                bool threw=false;
                try { sampler.sample(row); } catch (const std::domain_error&) { threw=true; }
                check(threw && sampler.preview()==initial,"invalid plain score accepted or RNG consumed");
            }
        }
        row.back()=0.f;
        check(sampler.sample(row)==int(row.size()-1),"sampler not reusable after invalid row");
    }
}
} // namespace

int main() try {
    plain_samples();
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
