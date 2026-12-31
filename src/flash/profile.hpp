#pragma once
#include "runtime.hpp"

#include <algorithm>
#include <fstream>
#include <optional>
#include <sstream>

namespace ae::flash {
// Local timing records contain no prompts, generated tokens or model paths.
// Keep this format readable by a tuner without a server or a JSON dependency.
class ProfileFile {
    std::filesystem::path path_;
    std::string header_;
    std::optional<Profile> prior_;
    MatmulMode matmul_;

    [[noreturn]] static void mismatch(std::string_view item) {
        throw std::invalid_argument("incompatible Flash profile ("+std::string(item)+
            "). Omit --flash-profile for hardware defaults or use a new file to recalibrate");
    }

public:
    ProfileFile(const std::filesystem::path& path,const Model& model,const Host& host,
                const Limits& limits,const qwen::Request& r):path_(path),matmul_(r.matmul) {
        if (!matches(model) || limits.gpus.size()<2 || r.split || !r.stage_cuts.empty())
            throw std::invalid_argument("--flash-profile needs Flash Next and at least two GPUs without --split or --stage-cut");
        std::ifstream input;
        if (std::filesystem::exists(path)) {
            input.open(path);
            if (!input) throw std::runtime_error("cannot read Flash profile");
        }
        auto field=[&](std::string_view kind,const auto&... values) {
            std::ostringstream out;
            out<<kind;
            ((out<<'\t'<<values),...);
            const auto line=out.str();
            std::string actual;
            if (input.is_open() && (!std::getline(input,actual) || actual!=line)) mismatch(kind);
            header_+=line+'\n';
        };
        // Existing v1/v3 records are strict. Keep reading those unchanged
        // and prevent either binary from mixing their timings with Boost.
        const bool mixed=matmul_!=MatmulMode::strict;
        field("ae.flash.stages",mixed ? 4 : phase_policy(r.codec_policy) ? 3 : 1);
        if (mixed) field("matmul",matmul_name(matmul_));
        if (phase_policy(r.codec_policy)) {
            field("ram",limits.ram);
            field("phase",codec_policy_name(r.codec_policy),int(r.goal),int(r.dispatch),r.mtp);
            for (auto bytes:limits.caps) field("vram",bytes);
        }
        for (const auto& part:model.parts) {
            const auto name=part.path.filename().u8string();
            field("shard",std::string(name.begin(),name.end()),std::filesystem::file_size(part.path),
                  std::filesystem::last_write_time(part.path).time_since_epoch().count());
        }
        for (auto id:limits.gpus) {
            const auto it=std::ranges::find(host.devices,id,&Device::ordinal);
            if (it==host.devices.end()) mismatch("unavailable GPU");
            field("gpu",id,it->pci,it->name,it->sm,it->sms,it->total);
        }
        field("cores/pinned",limits.cores,limits.pinned);
        field("context/window",r.context,r.window);
        field("sgemm/serial",r.sgemm,r.serial_experts);
        if (!input.is_open()) return;
        auto& p=prior_.emplace();
        p.context=r.context;
        p.sgemm=r.sgemm;
        p.matmul=matmul_;
        input>>p.prompt>>p.window;
        for (auto id:limits.gpus) {
            auto& stage=p.stages.emplace_back();
            auto& l=stage.layout;
            l.device=id;
            input>>l.begin>>l.end>>l.slots>>l.decode_extra_slots>>l.kv_loan_slots;
            for (auto* m:{&stage.first,&stage.repeat,&stage.decode})
                input>>m->rows>>m->expert_bytes>>m->us;
            if (!input || stage.first.us<=0 || stage.repeat.us<=0 || stage.decode.us<0)
                mismatch("timing rows");
        }
        input>>std::ws;
        if (!input.eof() || !p.window || p.window>r.window || p.prompt>p.context || p.prompt<2*p.window)
            mismatch("input length or prefill window");
    }

    const Profile* prior() const { return prior_ ? &*prior_ : nullptr; }

    void save(const Profile& p) const {
        if (p.matmul!=matmul_) mismatch("matmul");
        if (prior_ || !p.window || p.prompt<2*p.window)
            throw std::invalid_argument("Flash calibration requires a new file and at least two full windows");
        if (std::filesystem::exists(path_)) throw std::runtime_error("Flash profile already exists");
        std::ofstream out(path_);
        out<<header_<<p.prompt<<'\t'<<p.window<<'\n'<<std::fixed;
        for (const auto& stage:p.stages) {
            const auto& l=stage.layout;
            out<<l.begin<<'\t'<<l.end<<'\t'<<l.slots<<'\t'<<l.decode_extra_slots<<'\t'<<l.kv_loan_slots;
            for (const auto* m:{&stage.first,&stage.repeat,&stage.decode})
                out<<'\t'<<m->rows<<'\t'<<m->expert_bytes<<'\t'<<m->us;
            out<<'\n';
        }
        out.close();
        if (!out) throw std::runtime_error("cannot write Flash profile");
    }
};
} // namespace ae::flash
