#pragma once
#include "execution/qwen_plan.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>

namespace ae::qwen::detail {

// The trial owns its resolved plans. No extra request mode or environment
// override is available to the service. All arms run the ordinary scheduler.
struct CodecTrial {
    struct Arm {
        const char* name;
        unsigned fixed;
        bool packed;
        unsigned readers;
    };
    using Clock=std::chrono::steady_clock;
    static double ms(Clock::time_point start) {
        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }
    static uint64_t signature(std::span<const int> ids) {
        uint64_t value=0;
        for (int id:ids) value=value*1000003+id;
        return value;
    }

    Limits limits;
    Request req;
    unsigned fixed=8,input=8192,rounds=2;
    bool reverse=false,plan_only=false;

    explicit CodecTrial(std::span<char*> options) {
        limits.gpus={0};
        limits.caps={24576*MiB};
        limits.ram=16384*MiB;
        req.context=16384;
        req.window=1024;
        req.max_tokens=24;
        req.sgemm=true;
        req.ple_source=PleSource::file;
        while (!options.empty()) {
            std::string_view opt=options.front();
            options=options.subspan(1);
            if (opt=="--reverse") { reverse=true; continue; }
            if (opt=="--plan-only") { plan_only=true; continue; }
            if (options.empty()) throw std::invalid_argument("missing value for "+std::string(opt));
            std::string_view text=options.front();
            options=options.subspan(1);
            unsigned n=0;
            auto [end,ec]=std::from_chars(text.data(),text.data()+text.size(),n);
            if (ec!=std::errc{} || end!=text.data()+text.size() || (!n && opt!="--gpu"))
                throw std::invalid_argument("invalid value for "+std::string(opt));
            if (opt=="--gpu") limits.gpus[0]=int(n);
            else if (opt=="--vram-mib") limits.caps[0]=n*MiB;
            else if (opt=="--ram-mib") limits.ram=n*MiB;
            else if (opt=="--fixed-layers") fixed=n;
            else if (opt=="--window") req.window=n;
            else if (opt=="--context") req.context=n;
            else if (opt=="--input") input=n;
            else if (opt=="--max-tokens") req.max_tokens=n;
            else if (opt=="--rounds") rounds=n;
            else throw std::invalid_argument("unknown codec option "+std::string(opt));
        }
        check_context(input,req.max_tokens,req.context);
    }

    std::array<Arm,6> arms(const Model& m,const Host& host,const ExecutionPlan& base) const {
        auto adaptive=req;
        adaptive.codec_policy=CodecPolicy::residency;
        const auto chosen=resolve(m,host,limits,adaptive);
        const auto& mem=base.stages.front().memory;
        const auto k=unsigned(chosen.summary.resident);
        if (mem.resident || !mem.disk_weights || mem.upload_slots<4 || fixed>=k ||
            k>=blocks || chosen.summary.device_bytes!=base.summary.device_bytes)
            throw std::invalid_argument("need streamed Qwen4 and 0 < fixed layers < adaptive layers "
                                        "at the same capacity: "+chosen.summary.codec_decision);
        // Preserve the exact number of logical expert slots. Reordering only
        // affects the permanent prefix. Both I/O controls use the original LRU.
        std::array<Arm,6> result{{
            {"io.1",0,false,1},{"io.4",0,false,4},
            {"fixed.raw",fixed,false,1},{"fixed.q6x4",fixed,true,1},
            {"adaptive.raw",k,false,1},{"adaptive.q6x4",k,true,1}
        }};
        if (reverse) std::reverse(result.begin(),result.end());
        return result;
    }

    ExecutionPlan prepare(const ExecutionPlan& base,const Arm& arm) const {
        auto plan=base;
        auto& mem=plan.stages.front().memory;
        auto& p=plan.summary;
        mem.promote_experts(arm.fixed);
        mem.file_readers=arm.readers;
        mem.q6x4=arm.packed;
        if (mem.device_total()!=p.device_bytes || mem.slots+256*arm.fixed!=p.slots ||
            mem.projection_bytes || p.device_bytes>limits.caps[0] ||
            mem.host_weights+p.pinned_peak+host_reserve>limits.ram)
            throw std::logic_error("codec arm changed its resource envelope");
        p.slots=p.stages.front().slots=mem.slots;
        p.resident=mem.resident;
        p.host_weights=mem.host_weights;
        p.disk_weights=mem.disk_weights;
        p.expert_h2d=(blocks-p.resident)*bundle_bytes;
        std::cout<<"{\"type\":\"plan\",\"mode\":"<<quote(arm.name)
                 <<",\"resident\":"<<p.resident<<",\"layout\":\""<<(arm.packed?"Q6x4":"Q6_K")
                 <<"\",\"file_readers\":"<<mem.file_readers<<",\"slots\":"<<mem.slots
                 <<",\"logical_slots\":"<<base.summary.slots<<",\"upload_slots\":"<<mem.upload_slots
                 <<",\"device_bytes\":"<<p.device_bytes<<",\"workspace\":"<<p.workspace
                 <<",\"pinned_peak\":"<<p.pinned_peak<<",\"host_weights\":"<<p.host_weights
                 <<",\"disk_weights\":"<<p.disk_weights<<",\"panel_bytes\":"<<mem.projection_bytes
                 <<",\"expert_setup_bytes\":"<<arm.fixed*layer_bytes
                 <<",\"reordered_bytes\":"<<(arm.packed?arm.fixed*layer_bytes:0)<<"}\n";
        return plan;
    }

    std::vector<int> output;
    std::vector<std::vector<float>> scores;
    std::map<std::pair<unsigned,unsigned>,std::array<uint64_t,3>> transfers;

    void measure(const Model& m,const Host& host,ExecutionPlan plan,const Arm& arm) {
        Clock::time_point release;
        const auto begin=Clock::now();
        {
            Runtime runtime(std::move(plan),m,host,limits,req);
            const double load=ms(begin);
            for (unsigned j=0;j<rounds;++j) {
                const auto start=Clock::now();
                auto r=runtime.run(req);
                const double wall=ms(start);
                if (output.empty()) output=r.generated;
                const std::array<uint64_t,3> moved{r.expert_prefill,r.expert_bytes,r.expert_misses};
                auto [it,first]=transfers.emplace(std::pair{arm.fixed,j},moved);
                if (it->second!=moved || r.cached_tokens || r.prompt_tokens!=input ||
                    r.generated.empty() || r.generated!=output)
                    throw std::runtime_error(std::string(arm.name)+": transfers or token sequence changed");
                std::cout<<"{\"type\":\"run\",\"mode\":"<<quote(arm.name)<<",\"round\":"<<j
                         <<",\"load_ms\":"<<load<<",\"first_ms\":"<<r.first_ms
                         <<",\"prompt_ms\":"<<r.prompt_ms<<",\"decode_ms\":"<<r.decode_ms
                         <<",\"wall_ms\":"<<wall<<",\"prefill_bytes\":"<<r.expert_prefill
                         <<",\"expert_bytes\":"<<r.expert_bytes<<",\"miss_layers\":"<<r.expert_misses
                         <<",\"output_tokens\":"<<output.size()<<",\"output_id\":\""<<signature(output)
                         <<"\",\"stop\":"<<quote(r.reason)<<"}\n";
            }
            // Copying logits changes sampling and timing. Compare them on a
            // separate full pass after recording all uncached requests.
            auto audit=req;
            audit.max_tokens=std::min(5u,req.max_tokens);
            const bool capture=scores.empty();
            size_t checked=0;
            Callbacks cb;
            cb.on_sample=[&](std::span<const float> row,int) {
                if (capture) scores.emplace_back(row.begin(),row.end());
                if (row.size()!=vocab || !std::ranges::all_of(row,[](float v){return std::isfinite(v);}) ||
                    std::memcmp(scores.at(checked).data(),row.data(),row.size_bytes()))
                    throw std::runtime_error(std::string(arm.name)+": logits differ at prefix "+std::to_string(checked));
                ++checked;
            };
            auto verified=runtime.run(audit,cb);
            if (!checked || checked!=scores.size() || checked!=verified.generated.size() ||
                checked>output.size() || !std::equal(verified.generated.begin(),verified.generated.end(),output.begin()))
                throw std::runtime_error("missing or divergent audit prefix");
            release=Clock::now();
        }
        std::cout<<"{\"type\":\"audit\",\"mode\":"<<quote(arm.name)<<",\"bitwise\":true,\"prefixes\":"
                 <<scores.size()<<",\"release_ms\":"<<ms(release)<<"}\n";
    }

    int run(const char* model,const char* prompt) {
        limit_cores(limits.cores);
        auto host=probe(limits.gpus);
        const auto& d=host.devices.at(0);
        if (host.free_ram<limits.ram || gpu_budget(d,limits.caps.front(),limits.reserve)<limits.caps.front())
            throw std::runtime_error("requested budget unavailable");
        auto m=read_model(std::array{std::filesystem::path(model)});
        std::ifstream file(prompt,std::ios::binary);
        if (!file) throw std::runtime_error("prompt missing");
        std::string text{std::istreambuf_iterator<char>(file),{}};
        req.ids=Tokenizer(m.parts.front()).chat(text,false);
        if (req.ids.size()<input) throw std::invalid_argument("not enough input tokens");
        req.ids.resize(input);
        const auto base=resolve(m,host,limits,req);
        const auto order=arms(m,host,base);
        std::cout<<std::setprecision(10)<<std::unitbuf
                 <<"{\"schema\":\"ae.qwen_codec/1\",\"type\":\"device\",\"name\":"<<quote(d.name)
                 <<",\"pci\":"<<quote(d.pci)<<",\"sm\":"<<d.sm<<",\"cores\":"<<limits.cores
                 <<",\"vram_mib\":"<<limits.caps[0]/MiB<<",\"ram_mib\":"<<limits.ram/MiB
                 <<",\"window\":"<<req.window<<",\"context\":"<<req.context<<",\"input_tokens\":"<<input
                 <<",\"input_id\":\""<<signature(req.ids)<<"\",\"weight_bytes\":"<<m.bytes
                 <<",\"max_tokens\":"<<req.max_tokens<<",\"rounds\":"<<rounds<<"}\n";
        for (const auto& arm:order) {
            auto plan=prepare(base,arm);
            if (!plan_only) measure(m,host,std::move(plan),arm);
        }
        return 0;
    }
};
} // namespace ae::qwen::detail
