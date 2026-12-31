#pragma once

#include "device.hpp"
#include "backends/cpu_features.hpp"
#include "codec/residency.hpp"
#include "model/container.hpp"
#include <charconv>

namespace ae::flash::detail {

// The resident path can match host softmax and the x64 UCRT expf polynomial.
inline bool packed_host_math(bool packed) {
#if defined(_MSC_VER) && defined(_M_X64)
    static const bool supported=cpu::supports_avx2();
    return packed && supported;
#else
    return false;
#endif
}

struct RetainedPanel {
    const Tensor* tensor;
    unsigned layer;
    bool q8_digits;
    std::uint64_t bytes() const {
        const auto count=tensor->dims[0]*tensor->dims[1];
        return q8_digits ? count+count/32*sizeof(float) : count*sizeof(float);
    }
};

// Price the actual prefill interval and matrix path on this device. A
// short tail may still expand a different view in the Dense workspace.
[[nodiscard]] inline std::vector<RetainedPanel> retained_panels(const Container& part,const qwen::Plan& plan,
                                    const qwen::StageInfo& stage,std::uint64_t slack) {
    const auto mode=plan.codec_policy;
    std::vector<RetainedPanel> panels;
    if (plan.window<128 || !slack || (mode!=CodecPolicy::observe && !codec::changes_layout(mode))) return panels;
    const auto cold=plan.flash_prefill_split;
    const auto first=cold && stage.begin ? cold : unsigned(stage.begin);
    const auto end=cold && !stage.begin ? cold : unsigned(stage.end);
    const bool phase=phase_policy(mode);
    const bool grouped=stage.iq_prefill && packed_host_math(plan.flash_packed_experts);
    // Only SM80+ consumes HC and the wide projections in digit panels.
    const bool boost=stage.iq_prefill && stage.sm!=70 && plan.window>=iq_min_rows;
    for (const auto& t:part.tensors) {
        if (t.dims.size()!=2 || !t.name.starts_with("blk.")) continue;
        unsigned layer;
        const auto last=t.name.data()+t.name.size();
        const auto [p,ec]=std::from_chars(t.name.data()+4,last,layer);
        if (ec!=std::errc{} || layer<first || layer>=end) continue;
        const std::string_view role(p,last);
        const bool input=t.dims[0]==width && (role==".attn_gate.weight" || role==".attn_qkv.weight" ||
            role==".attn_q.weight" || role==".attn_k.weight" || role==".attn_v.weight");
        const bool output=role==".attn_output.weight" || role==".ssm_out.weight";
        // Boost consumes the original BF16 HC matrices and packs large
        // inputs directly into integer tiles. The router and shared FFN
        // instead use dense panels when grouping takes place on device.
        const bool mix=!boost && (role==".hc_attn_down.weight" || role==".hc_attn_up.weight" ||
                                 role==".hc_ffn_down.weight" || role==".hc_ffn_up.weight");
        const bool index=plan.context>full_context && (role==".indexer.q_proj.weight" ||
                                                      role==".indexer.k_proj.weight");
        const bool ple=role==".ple_key.weight" || role==".ple_value.weight";
        const bool shared=(grouped || mode==CodecPolicy::phase_fused) && (role==".ffn_gate_shexp.weight" ||
                            role==".ffn_up_shexp.weight" || role==".ffn_down_shexp.weight");
        const bool custom=(input || (shared && t.dims[0]%256==0)) &&
                          (t.type=="Q4_K" || t.type=="Q5_K" || t.type=="IQ4_XS");
        const bool native=phase && (((input || output || shared) && (t.type=="Q6_K" || t.type=="Q8_0")) ||
            ((mix || index || ple || (boost && grouped && role==".ffn_gate_inp.weight")) && t.type=="BF16"));
        if (!custom && !native) continue;
        if (boost && input && t.dims[1]>=6144 && (custom || t.type=="Q6_K")) continue;
        const bool digits=boost && packed_verification(plan) && output && t.type=="Q8_0" &&
                          t.dims[0]==6144 && t.dims[1]==width;
        const RetainedPanel view{&t,layer,digits};
        if (view.bytes()<=slack) panels.push_back(view);
    }
    // Rank at the second visit, the first window with an avoided expansion.
    // A second pass at materialization with just the awarded bytes must
    // select exactly the same panels in the same order.
    codec::select_panels(panels,{slack,2,2},[](const RetainedPanel& view) {
        return codec::Panel{view.tensor->bytes,view.bytes()};
    });
    return panels;
}

} // namespace ae::flash::detail
