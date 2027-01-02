#pragma once

#include "execution/json_filter.hpp"
#include "execution/qwen_io.hpp"
#include "execution/qwen_cpu_forward.hpp"
#include <chrono>
#include <type_traits>
#include <limits>

namespace ae::qwen {

// Initial CPU text route deliberately excludes work whose state/quality
// contract is not validated. The loaded context/window come from the CPU
// plan, not from per-request attempts to expand a grant.
inline void validate_cpu_text_request(const Request& r) {
    if (r.matmul!=MatmulMode::strict || r.kv_format!=KvFormat::f32 || r.parallel!=1 ||
        r.mtp || r.lookup || r.adaptive_mtp || r.mtp_cost || r.prefix_cache || r.history_repair ||
        r.batch_verify || r.batch_decode || r.kv_pool_tokens || r.cpu_int8 ||
        r.dispatch==Dispatch::graph || r.sgemm || r.projection_cache ||
        r.residency!=Residency::automatic || r.codec_policy!=CodecPolicy::baseline ||
        r.handoff!=codec::TransferMode::serial || r.auto_codec || r.replay ||
        r.cpu_experts || r.split || r.stream_owner || r.prefill_helper ||
        !r.stage_cuts.empty() || !r.prefill_cuts.empty() ||
        r.ple_source==PleSource::map || !r.compact ||
        r.flash_checkpoint_bytes || !r.flash_draft.empty() || r.flash_turn_cache || r.flash_ahead ||
        r.park_refills || r.serial_attention || r.serial_experts || r.goal!=Goal::balanced || r.prefill_slice!=64)
        throw std::invalid_argument("experimental CPU Qwen requires one strict FP32 text lane without GPU placement, speculation or history reuse");
    r.sampling.validate();
    if (!r.tools.empty() || r.json_schema || r.sampling.format!=OutputFormat::text)
        throw std::invalid_argument("experimental CPU Qwen supports ordinary text output without tools or JSON constraints");
    for (const auto& m:r.messages)
        if (!m.images.empty() || !m.tool_calls.empty() || !m.tool_call_id.empty() || m.role=="tool")
            throw std::invalid_argument("experimental CPU Qwen supports text messages only");
}

// The native tokenizer uses int byte offsets and may allocate more than one
// buffer per input byte. Reject a raw request outside the explicitly priced
// text-byte allowance before tokenization (no truncation). Direct token IDs
// are checked against the actual context before copying.
inline void check_cpu_text_input(const Request& r,unsigned context,std::size_t byte_limit) {
    if (!r.max_tokens || r.max_tokens>context)
        throw ContextOverflow("CPU Qwen output budget exceeds loaded context");
    if (!r.ids.empty()) {
        check_context(r.ids.size(),r.max_tokens,context);
        check_ids(r.ids,vocab);
    }
    std::size_t bytes=0;
    auto add=[&](std::size_t n) {
        if (n>byte_limit-bytes) throw std::invalid_argument("CPU Qwen input exceeds planned text-byte budget");
        bytes+=n;
    };
    add(r.prompt.size());
    for (const auto& m:r.messages) {
        add(64); // Account bounded chat framing per message as well as text.
        add(m.role.size()); add(m.content.size()); add(m.reasoning.size());
    }
}

// Concrete CPU model forward is supplied by the private runtime below;
// tests can use a deterministic fixture for this *controller* without
// claiming model execution. The caller supplies its already-priced plan.
// Forward receives only history through the current tile, and returns the
// borrowed final logits (or empty if no output was requested).
// Reset must be noexcept; failed/cancelled state is discarded. Successful
// state is not cached and is cleared at the beginning of the next request.
template<class Forward,class Reset>
Completion cpu_cold_text(const Tokenizer& tokenizer,const Request& request,
                         unsigned context,unsigned window,const Callbacks& cb,
                         Forward&& forward,Reset&& reset,std::size_t input_bytes_limit=MiB) {
    static_assert(noexcept(reset()),"CPU state reset must be noexcept");
    validate_cpu_text_request(request);
    if (request.plan_only || !window || window>context || tokenizer.size()!=vocab)
        throw std::invalid_argument("CPU text generation needs a loaded Qwen4 plan");
    if (cb.project_draft || cb.should_pause || cb.should_pause_layer ||
        cb.should_pause_decode || cb.yield || cb.flash_duet_window)
        throw std::invalid_argument("experimental CPU Qwen cannot yield or accept a peer");
    if (!input_bytes_limit || input_bytes_limit>std::size_t(std::numeric_limits<int>::max()/2))
        throw std::invalid_argument("invalid CPU Qwen text-byte budget");
    check_cpu_text_input(request,context,input_bytes_limit);
    auto history=encode(tokenizer,request);
    check_context(history.size(),request.max_tokens,context);
    const auto prompt=history.size();
    history.reserve(prompt+request.max_tokens);
    JsonFilter grammar(tokenizer,request);
    Sampler sampler(request.sampling,grammar.active());
    Completion out;
    out.prompt_tokens=unsigned(prompt);
    out.reason="length";
    out.generated.reserve(request.max_tokens);
    OutputCursor cursor{tokenizer,out,cb};
    using Clock=std::chrono::steady_clock;
    auto elapsed=[](auto t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();};
    auto start=Clock::now(),first=start;
    reset();
    struct Retire {
        std::remove_reference_t<Reset>& reset;
        bool success=false;
        ~Retire() { if (!success) reset(); }
    } retire{reset};
    if (cb.on_input) cb.on_input(history);
    if (cb.on_prefill) cb.on_prefill(prompt,0,0);
    std::span<const float> logits;
    auto step=[&](std::span<const int> prefix,std::size_t rows,bool want) {
        auto result=forward(prefix,rows,want,cb.cancelled);
        if (result.size()!=(want?std::size_t(vocab):0))
            throw std::logic_error("CPU forward returned unexpected logits extent");
        return result;
    };
    try {
        for (std::size_t done=0;done<prompt;) {
            if (cursor.cancelled()) break;
            const auto rows=std::min<std::size_t>(window,prompt-done);
            logits=step(std::span<const int>(history).first(done+rows),rows,done+rows==prompt);
            done+=rows;
            out.note_prefill(unsigned(rows));
            if (cb.on_prefill) cb.on_prefill(prompt,0,done);
        }
        out.prompt_ms=elapsed(start);
        while (!cursor.cancelled()) {
            const int token=sampler.sample(logits);
            if (cb.on_sample) cb.on_sample(logits,token);
            if (out.generated.empty()) {
                first=Clock::now(); out.first_ms=elapsed(start);
            }
            out.generated.push_back(token);
            // The sampled token has not itself gone through the backbone.
            // No extra decode is performed for an EOS or after max_tokens.
            if (!cursor.flush(request.max_tokens)) break;
            history.push_back(token);
            logits=step(history,1,true);
        }
    } catch (const CpuForwardCancelled&) {
        out.reason="cancelled";
        if (!out.prompt_ms) out.prompt_ms=elapsed(start);
    }
    if (!out.generated.empty()) out.decode_ms=elapsed(first);
    retire.success=out.reason!="cancelled";
    return out;
}

} // namespace ae::qwen
