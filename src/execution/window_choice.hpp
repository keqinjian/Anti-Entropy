#pragma once
#include "execution/qwen.hpp"
#include "model/qwen4_profile.hpp"

namespace ae::qwen {

// The wider prefill scratch can be lent back after prefill. Charge only
// the slots still missing in decode, with one average layer as the limit.
inline bool prefer_pull_window(const Plan& base,const Plan& wide) {
    const auto retained=[](const Plan& p) { return p.expert_cache_bytes+p.expert_work_bytes; };
    return wide.graph && wide.mapped_weights && wide.window>base.window &&
           wide.ple_mapping_bytes>=base.ple_mapping_bytes && wide.document_slots>=base.document_slots &&
           wide.kv_i8_layers==base.kv_i8_layers && wide.kv_half_layers==base.kv_half_layers &&
           wide.kv_prefix8==base.kv_prefix8 &&
           retained(wide)+base.expert_full_bytes/blocks>=retained(base);
}

// Only a known, single invocation can price its workspace by its input.
// Servers and explicitly selected windows retain the original policy.
inline bool prompt_window_eligible(const Request& r,bool automatic,size_t devices) {
    return automatic && devices==1 && r.parallel==1 && r.residency==Residency::automatic &&
           r.codec_policy==CodecPolicy::baseline && r.matmul==MatmulMode::staged && r.sgemm &&
           !r.cpu_experts && !r.mtp && !r.lookup && !r.adaptive_mtp && !r.mtp_cost &&
           !r.prefill_helper && !r.batch_decode && !r.batch_verify && !r.prefix_cache &&
           !r.kv_pool_tokens && r.kv_format==KvFormat::f32 &&
           int(!r.ids.empty())+int(!r.prompt.empty())+int(!r.messages.empty())==1;
}

// Restrict the experiment to the validated single-stage pageable IQ plan.
// Secondary decode loans and alternate codecs have their own cost model.
inline bool pageable_prompt_window_plan(const Plan& p) {
    return p.mixed && p.codec_policy==CodecPolicy::baseline && p.matmul==MatmulMode::staged &&
           p.sgemm && p.stages.size()==1 && !p.graph && !p.mapped_weights && !p.mapped_embedding &&
           !p.elastic_slots && !p.preload_layers && !p.adaptive_layers && !p.decode_extra_slots &&
           !p.expert_down_slots && !p.stages.front().decode_extra_slots && !p.stages.front().kv_loan_slots &&
           !p.cpu_gate_slots && !p.cpu_gate_workers && !p.cpu_upload_workers && !p.projection_cache_bytes &&
           !p.mtp && !p.lookup && !p.adaptive_mtp && !p.mtp_cost && !p.kv_half_layers && !p.kv_i8_layers;
}

// The fallback may cache more experts without splitting the known prompt.
// Keep the same requested numerical recipe and physical placement tier.
inline bool prefer_prompt_window(const Plan& before,const Plan& next,size_t input) {
    // A 128-row floor keeps short SGEMM/verification recipes available.
    if (!pageable_prompt_window_plan(before) || !pageable_prompt_window_plan(next)) return false;
    const auto& old=before.stages.front();
    const auto& replacement=next.stages.front();
    return input && next.window>=128 && next.window>=input && next.window<before.window &&
           before.expert_h2d && next.expert_h2d && next.slots>before.slots &&
           next.expert_cache_bytes>before.expert_cache_bytes && next.resident==before.resident &&
           next.context==before.context && next.host_weights==before.host_weights &&
           next.disk_weights==before.disk_weights && next.expert_full_bytes==before.expert_full_bytes &&
           next.ple_cache_bytes==before.ple_cache_bytes && next.ple_mapping_bytes==before.ple_mapping_bytes &&
           next.file_embedding==before.file_embedding && old.device==replacement.device &&
           old.begin==replacement.begin && old.end==replacement.end;
}

}
