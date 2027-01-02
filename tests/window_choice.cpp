#include "execution/window_choice.hpp"
#include <iostream>
#include <stdexcept>

namespace {
void pull_window_choice() {
    using namespace ae::qwen;
    Plan base{};
    base.window=1024;
    base.mapped_weights=1;
    base.graph=true;
    base.kv_prefix8=true;
    base.document_slots=4;
    base.expert_cache_bytes=500;
    base.expert_full_bytes=40*10;
    Plan wide=base;
    wide.window=4096;
    wide.expert_cache_bytes=400;
    wide.expert_work_bytes=90;
    if (!prefer_pull_window(base,wide)) throw std::runtime_error("missed reclaimable workspace");
    auto reject=[&](const Plan& p) {
        if (prefer_pull_window(base,p)) throw std::runtime_error("unpriced window regression");
    };
    auto trial=wide; --trial.expert_work_bytes; reject(trial);
    trial=wide; trial.kv_prefix8=false; reject(trial);
    trial=wide; --trial.document_slots; reject(trial);
    trial=wide; trial.graph=false; reject(trial);
}

void prompt_window_choice() {
    using namespace ae::qwen;
    Request r;
    r.matmul=ae::MatmulMode::staged;
    r.sgemm=true;
    if (prompt_window_eligible(r,true,1)) throw std::runtime_error("promptless service resized");
    r.ids={1,2,3};
    if (!prompt_window_eligible(r,true,1) || prompt_window_eligible(r,false,1) ||
        prompt_window_eligible(r,true,2)) throw std::runtime_error("window eligibility mismatch");
    r.matmul=ae::MatmulMode::strict;
    if (prompt_window_eligible(r,true,1)) throw std::runtime_error("strict window resized");
    r.matmul=ae::MatmulMode::staged;
    r.codec_policy=ae::CodecPolicy::mapped;
    if (prompt_window_eligible(r,true,1)) throw std::runtime_error("mapped window resized");
    r.codec_policy=ae::CodecPolicy::baseline;
    r.lookup=1;
    if (prompt_window_eligible(r,true,1)) throw std::runtime_error("lookup window resized");
    r.lookup=0;
    r.parallel=2;
    if (prompt_window_eligible(r,true,1)) throw std::runtime_error("concurrent window resized");
    r.parallel=1;
    r.prefix_cache=true;
    if (prompt_window_eligible(r,true,1)) throw std::runtime_error("cached service resized");
    r.prefix_cache=false;
    r.prompt="ambiguous";
    if (prompt_window_eligible(r,true,1)) throw std::runtime_error("ambiguous prompt resized");
    r.ids.clear();
    if (!prompt_window_eligible(r,true,1)) throw std::runtime_error("text prompt not eligible");
    Plan before{};
    before.window=1024;
    before.expert_h2d=1;
    before.expert_cache_bytes=100;
    before.resident=31;
    before.mixed=true;
    before.matmul=ae::MatmulMode::staged;
    before.sgemm=true;
    before.slots=267;
    before.context=2048;
    before.stages.push_back({0,0,40,0,267,false});
    Plan next=before;
    next.window=512;
    next.expert_cache_bytes=110;
    next.slots=313;
    next.stages.front().slots=313;
    if (!prefer_prompt_window(before,next,512) || prefer_prompt_window(before,next,513) ||
        prefer_prompt_window(before,next,0)) throw std::runtime_error("prompt fit mismatch");
    auto reject=[&](Plan p) {
        if (prefer_prompt_window(before,p,64)) throw std::runtime_error("ineligible smaller window");
    };
    auto trial=next; trial.window=64; reject(trial);
    trial=next; trial.expert_cache_bytes=before.expert_cache_bytes; reject(trial);
    trial=next; trial.mtp=2; reject(trial);
    trial=next; trial.lookup=7; reject(trial);
    trial=next; trial.sgemm=false; reject(trial);
    trial=next; --trial.resident; reject(trial);
    trial=next; ++trial.resident; reject(trial);
    trial=next; ++trial.projection_cache_bytes; reject(trial);
    trial=next; ++trial.disk_weights; reject(trial);
    trial=next; trial.mixed=false; reject(trial);
    trial=next; trial.codec_policy=ae::CodecPolicy::mapped; reject(trial);
    trial=next; trial.mapped_weights=1; reject(trial);
    trial=next; trial.decode_extra_slots=1; reject(trial);
    trial=next; trial.expert_down_slots=1; reject(trial);
    trial=next; trial.stages.front().kv_loan_slots=1; reject(trial);
    trial=next; trial.stages.front().decode_extra_slots=1; reject(trial);
    trial=next; ++trial.host_weights; reject(trial);
    trial=next; ++trial.ple_cache_bytes; reject(trial);
    trial=next; trial.matmul=ae::MatmulMode::guarded; reject(trial);
    trial=next; trial.slots=before.slots; reject(trial);
    trial=before; trial.decode_extra_slots=80; trial.expert_down_slots=20;
    if (prefer_prompt_window(trial,next,512)) throw std::runtime_error("decode capacity dropped");
}
}

int main() try {
    pull_window_choice();
    prompt_window_choice();
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
