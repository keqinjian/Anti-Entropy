// An out-of-tree searcher. Only JSON crosses the process boundary.
#include <nlohmann/json.hpp>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#ifndef BUNNY_NEW_TOKENS
#define BUNNY_NEW_TOKENS 0
#endif

using Json = nlohmann::json;

// Minimize panel count, then workspace width. A ranking hint, not a timing.
Json panel(const Json& caps,const Json& live,unsigned tokens) {
    if (!caps.contains("window")) return {};
    const unsigned context=live.at("context_per_lane").get<unsigned>();
    auto rank=[tokens](unsigned w) { return std::pair{1+(tokens-1)/w,w}; };
    unsigned best=0;
    for (const auto& value:caps.at("window")) {
        auto w=value.get<unsigned>();
        if (w && w<=context && (!best || rank(w)<rank(best))) best=w;
    }
    if (!best || best==live.at("prefill_window")) return {};
    return {{"window",best}};
}

Json search(const Json& caps,const Json& live,std::string_view goal) {
    auto offers=[&](const char* key,const Json& value) {
        auto it=caps.find(key);
        return it!=caps.end() && std::find(it->begin(),it->end(),value)!=it->end();
    };
    constexpr unsigned typical=BUNNY_NEW_TOKENS;
    const unsigned fallback=goal=="prefill" ? 4096 : goal=="decode" ? 512 : 1024;
    auto tile=panel(caps,live,typical ? typical : fallback);

    // Adapt to the work the allocator assigned, not a GPU or model name.
    Json layout, draft;
    if (live.value("max_expert_h2d_per_step",0ull)) {
        for (auto mode:{"adaptive","mapped","elastic","residency"}) {
            if (!offers("codec",mode) || live.value("codec_policy",std::string{})==mode) continue;
            layout={{"codec",mode}};
            break;
        }
    } else if (!live.value("sgemm",false) && offers("sgemm","on")) {
        layout={{"sgemm","on"}};
    } else if (!live.value("projection_cache_bytes",0ull) && offers("cache","auto")) {
        layout={{"cache","auto"}};
    } else if (offers("codec","representation") && live.value("codec_policy",std::string{})!="representation") {
        layout={{"codec","representation"}};
    }

    if (live.value("parallel",1)==1 && !live.value("adaptive_mtp",false) && offers("mtp","auto"))
        draft={{"mtp","auto"}};
    else if (live.value("lookup_max",0)>0 && offers("lookup",0))
        draft={{"lookup",0}};
    else if (live.value("mtp_max",0)>1 && offers("mtp","1"))
        draft={{"mtp","1"}};

    // Try two factors jointly and in isolation. The native default is the control.
    if (goal=="decode") std::swap(tile,draft);
    Json picks=Json::array();
    for (const auto& factor:{layout,tile,draft}) {
        if (!factor.empty()) picks.push_back(factor);
        if (picks.size()==2) {
            auto both=picks.front();
            both.update(picks.back());
            picks.insert(picks.begin(),both);
            break;
        }
    }
    return picks;
}

int main(int argc,char** argv) try {
    std::string_view goal=argc==2 ? argv[1] : "interactive";
    if (argc>2 || (goal!="interactive" && goal!="prefill" && goal!="decode"))
        throw std::invalid_argument("usage: propose [interactive|prefill|decode]");
    auto snapshot=Json::parse(std::cin);
    const auto& schema=snapshot.at("proposal");
    if (schema.at("format")!="bunny-proposal-v2" || schema.at("relative_to")!="native_default")
        throw std::invalid_argument("expected a v2 description with native-default recipes");
    auto picks=search(snapshot.at("bunny_capabilities"),snapshot.at("runtime"),goal);
    if (picks.empty()) throw std::runtime_error("no alternative for this workload");
    Json proposal={{"format",schema.at("format")},{"context",snapshot.at("context")},{"candidates",picks}};
    std::cout<<proposal.dump()<<'\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 2;
}
