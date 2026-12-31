#pragma once
#include "bunny_recipe.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <charconv>
#include <fstream>
#include <iterator>
#ifdef _WIN32
#include <windows.h>
#endif

namespace ae::bunny {
namespace fs=std::filesystem;

// The controller checks SHA-256 at activation. On each load the engine also
// detects file replacement and re-plans under the operator's actual limits.
inline Json stamp(const fs::path& path) {
    return Json::array({fs::file_size(path),fs::last_write_time(path).time_since_epoch().count()});
}

inline Json binding(const Host& h,const Limits& l,const Model& model,const Request& r,
                    bool v2,std::string_view matrix) {
    if (l.gpus.empty() || l.gpus.size()>2 || h.devices.size()!=l.gpus.size())
        throw std::invalid_argument("Bunny service profiles require one or two CUDA devices");
    if (!v2 && features(model).id!="qwen4-35b-a3b")
        throw std::invalid_argument("Bunny v1 requires Qwen4");
    if (!v2 && r.kv_format!=qwen::KvFormat::f32)
        throw std::invalid_argument("Bunny KV policies require v2");
    if (r.matmul!=MatmulMode::strict &&
        (!v2 || matrix!="boost" || boost_matmul(model,h,l,r)!=r.matmul))
        throw std::invalid_argument("Bunny requires strict or an operator-selected v2 boost mode");
    auto device=[&](int ordinal)->const Device& {
        auto it=std::ranges::find(h.devices,ordinal,&Device::ordinal);
        if (it==h.devices.end()) throw std::invalid_argument("Bunny device unavailable");
        return *it;
    };
    const auto& d=device(l.gpus[0]);
    Json tags{
        {"format",v2 ? "bunny-service-v2" : "bunny-service-v1"}, {"pci",d.pci}, {"sm",d.sm}, {"sms",d.sms}, {"bytes",d.total},
        {"vram",l.caps.at(0)}, {"ram",l.ram}, {"reserve",l.reserve}, {"pinned",l.pinned},
        {"disk",l.disk}, {"cores",l.cores}, {"max_tokens",r.max_tokens}
    };
    if (v2) {
        tags["model_id"]=features(model).id;
        tags["requested_matmul"]=matrix.empty() ? "strict" : matrix;
        tags["requested_kv_format"]=qwen::kv_format_name(r.kv_format);
        tags["matmul"]=matmul_name(r.matmul);
        tags["flash_checkpoint_bytes"]=r.flash_checkpoint_bytes;
        if (r.flash_ahead) tags["flash_ahead"]=true;
        if (!r.flash_draft.empty()) {
            for (auto file:{"dense.bin","dense.txt","experts.bin","experts.txt","draft_vocab.bin"}) {
                auto path=r.flash_draft/file;
                if (fs::exists(path)) tags["flash_draft"][file]=stamp(path);
            }
        }
    }
    if (l.gpus.size()==2) {
        const auto& other=device(l.gpus[1]);
        tags["helper"]={{"pci",other.pci},{"sm",other.sm},{"sms",other.sms},
                        {"bytes",other.total},{"vram",l.caps.at(1)}};
    }
    for (const auto& part:model.parts) tags["weights"].push_back(stamp(part.path));
#ifdef _WIN32
    auto image=[](HMODULE handle) {
        std::wstring path(32768,L'\0');
        auto n=GetModuleFileNameW(handle,path.data(),DWORD(path.size()));
        if (!n || n==path.size()) throw std::runtime_error("cannot identify loaded module");
        path.resize(n);
        return stamp(path);
    };
    tags["build"]=image(nullptr);
    if (auto driver=GetModuleHandleW(L"nvcuda.dll")) tags["driver"]=image(driver);
#else
    tags["build"]=stamp("/proc/self/exe");
    std::ifstream driver("/proc/driver/nvidia/version");
    std::string version;
    if (std::getline(driver,version)) tags["driver"]=version;
#endif
    int version_code=0;
    if (cudaDriverGetVersion(&version_code)==cudaSuccess) tags["cuda"]=version_code;
    return tags;
}

inline Json read_active(const fs::path& dir) {
    auto path=dir/"active.json";
    if (fs::file_size(path)>65536) throw std::invalid_argument("invalid Bunny snapshot size");
    std::ifstream in(path,std::ios::binary);
    std::string body(std::istreambuf_iterator<char>{in},{});
    try {
        return server::detail::read_json(body);
    } catch (const server::detail::Error& e) {
        throw std::invalid_argument("invalid Bunny snapshot: "+e.message);
    }
}

struct Profile {
    fs::path state;
    std::string trial, conflict, name;
    Json scope, approved, axes, recipe;
    uint64_t revision=0;
    std::vector<int> ordinals;

    explicit operator bool() const { return !state.empty() || !trial.empty(); }

    // These options belong to the operator. A profile never contains flags,
    // commands, file names, device ordinals, resource or precision grants.
    void observe(std::string_view key) {
        static constexpr std::string_view allowed[]={
            "--bunny-state","--bunny-trial","--port","--model","--plan","--gpu","--cores","--vram-mib",
            "--ram-mib","--pinned-mib","--reserve-mib","--disk-mib","--context","--parallel",
            "--kv-pool-tokens","--max-tokens","--temperature","--top-k","--top-p","--seed","--effort","--matmul",
            "--flash-draft","--flash-checkpoint-mib","--flash-ahead","--kv-format"
        };
        if (key.starts_with("--") && std::ranges::find(allowed,key)==std::end(allowed)) conflict=key;
    }

    void prepare(Host& h,Limits& l,const Model& m,Request& r,Tuning& tune,std::string_view matrix) {
        if (!conflict.empty()) throw std::invalid_argument("Bunny cannot override "+conflict);
        ordinals=l.gpus;
        name=trial;
        if (!state.empty()) {
            if (!trial.empty()) throw std::invalid_argument("choose a Bunny snapshot or a trial");
            auto active=read_active(state);
            revision=active.at("revision").get<uint64_t>();
            name=active.at("profile").get<std::string>();
            approved=active.at("service_plan");
        }
        const bool v2=name=="v2" || name.starts_with("v2:");
        if (!v2 && (!r.flash_draft.empty() || r.flash_checkpoint_bytes || r.flash_ahead))
            throw std::invalid_argument("Flash options require Bunny v2");
        scope=binding(h,l,m,r,v2,matrix);
        if (!state.empty()) {
            if (!revision || approved.at("bunny")!=scope || approved.at("bunny_profile")!=name ||
                approved.at("context_per_lane")!=r.context || approved.at("parallel")!=r.parallel ||
                approved.at("kv_pool_tokens")!=r.kv_pool_tokens)
                throw std::invalid_argument("STALE_CONTEXT: Bunny scope changed, recalibrate or omit --bunny-state");
        }
        if (v2) {
            axes=capabilities(m,h,l,r);
            recipe=parse_recipe(name,axes);
            apply_recipe(recipe,r,tune);
            if (r.kv_format!=qwen::KvFormat::f32 && r.kv_format!=qwen::KvFormat::prefix8 && flash::matches(m))
                r.dispatch=qwen::Dispatch::graph;
            return;
        }
        recipe=nullptr;
        // Bind the complete grant before narrowing it for this model load.
        // Keep the original limits intact for a later unload / reload.
        if (name=="primary" || name=="primary-cache") {
            if (ordinals.size()!=2) throw std::invalid_argument("primary trials require a helper GPU");
            l.gpus.resize(1);
            l.caps.resize(1);
            std::erase_if(h.devices,[&](const Device& d) { return d.ordinal!=ordinals[0]; });
            if (name=="primary") return;
        }
        if (name=="codec-residency" || name=="codec-representation" || name=="codec-joint") {
            if (ordinals.size()!=1 || r.parallel!=1)
                throw std::invalid_argument("codec trials require one GPU and one lane");
            r.codec_policy=parse_codec_policy(std::string_view{name}.substr(6));
            if (r.codec_policy!=CodecPolicy::residency) r.projection_cache=128ull<<20;
            return;
        }
        auto split=[&](std::string_view digits) {
            const char* end=digits.data()+digits.size();
            const auto [last,ec]=std::from_chars(digits.data(),end,r.split);
            if (ec!=std::errc{} || last!=end || !r.split)
                throw std::invalid_argument("invalid measured prefix");
        };
        // The resolved name carries the baseline tile and cache choice across reloads.
        constexpr std::string_view aligned="prefill-aligned";
        if (name.starts_with(aligned)) {
            auto suffix=std::string_view{name}.substr(aligned.size());
            auto take=[&](std::string_view key) {
                if (!suffix.starts_with(key)) return false;
                suffix.remove_prefix(key.size());
                return true;
            };
            r.prefill_helper=true;
            r.window=1024;
            if (take("-512")) r.window=512;
            else if (take("-2048")) r.window=2048;
            else if (take("-4096")) r.window=4096;
            r.projection_cache=take("-cache")?UINT64_MAX:0;
            if (take("-split-")) split(suffix);
            else if (!suffix.empty()) throw std::invalid_argument("invalid aligned prefill profile");
            tune.window=false;
            return;
        }
        constexpr std::string_view calibrated="prefill-helper-";
        const bool measured=name.starts_with(calibrated);
        if (measured) split(std::string_view{name}.substr(calibrated.size()));
        if (measured || name=="wide" || name=="wide-cache" || name=="primary-cache" || name=="prefill-helper") {
            r.prefill_helper=measured || name=="prefill-helper";
            r.window=measured || (r.prefill_helper && r.parallel>1)?2048:4096;
            r.projection_cache=name=="wide"?0:UINT64_MAX;
            tune.window=false;
        } else if (name=="compact") {
            r.window=512;
            tune.window=false;
        } else if (name=="no-draft") {
            tune.mtp=tune.lookup=false;
        } else if (name!="default") throw std::invalid_argument("unknown Bunny service profile");
    }

    std::string report(const std::string& encoded) const {
        auto plan=Json::parse(encoded);
        plan["bunny_profile"]=name;
        plan["bunny"]=scope;
        if (!recipe.is_null()) {
            check_recipe(recipe,plan,ordinals.front());
            plan["bunny_recipe"]=recipe;
            plan["bunny_capabilities"]=axes;
        }
        if (!approved.is_null()) {
            auto expected=approved;
            // The trial remaps user-selected devices to 0,1 in that order.
            // Keep an approved reversed split reversed on the real host.
            for (auto& stage:expected.at("stages")) {
                auto& gpu=stage.at("gpu");
                gpu=ordinals.at(gpu.get<size_t>());
            }
            if (expected.contains("prefill_helper")) {
                auto& gpu=expected.at("prefill_helper").at("gpu");
                gpu=ordinals.at(gpu.get<size_t>());
            }
            if (expected!=plan) throw std::invalid_argument("STALE_PLAN: Bunny placement changed");
            plan["bunny_revision"]=revision;
        }
        return plan.dump();
    }
};
}
