#pragma once

#include "duet.hpp"
#include "usage.hpp"

#include <atomic>
#include <chrono>

namespace ae::server::detail {

using Clock = std::chrono::steady_clock;

inline double ms(Clock::duration elapsed) {
    return std::chrono::duration<double, std::milli>(elapsed).count();
}

struct Ingress {
    Clock::time_point headers, body, parsed;
};

struct Job {
    Call call;
    Account& owner;
    const Ingress ingress;
    const Clock::time_point received = Clock::now();
    // Only waiting writers may be claimed by a peer. A handoff still holds
    // admission while its writer finishes the previous choice on the wire.
    enum class State { admitted, waiting, running, handoff };
    State state = State::admitted;
    Clock::time_point started{};
    std::atomic<bool> short_arrived{false};
    int replica = -1;
    double image_ms = 0;
    std::size_t image_tokens = 0;
    std::size_t input = 0, cached = 0, cursor = 0;
    std::atomic<std::size_t> emitted{0};
    std::uint64_t first_sequence = 0;
    Clock::time_point first;
    std::atomic<bool> cancelled{false}, waiting_kv{false};
    std::shared_ptr<PeerStream> peer;
    std::function<void()> discard_flash_prefix;
    Job(Call c, Account& account, Ingress times) : call(std::move(c)), owner(account), ingress(times) {}

    bool runnable() const { return (state == State::admitted || state == State::waiting) && !cancelled; }
    bool running() const { return state == State::running; }
    bool handoff() const { return state == State::handoff; }

    // One tick per model token, independent of UTF-8 buffering and SSE
    // framing. Only the first token needs a clock read.
    void emit() {
        const auto tick = owner.sequence.fetch_add(1, std::memory_order_relaxed) + 1;
        const auto n = emitted.load(std::memory_order_relaxed);
        if (!n) {
            first_sequence = tick;
            first = Clock::now();
        }
        // The request thread is the only publisher. Readers that observe
        // a nonzero count may now read the immutable first-token timestamp.
        emitted.store(n + 1, std::memory_order_release);
    }

    // Render the completed turn's immutable fields on its own writer.
    // Cancellation, counters and the final timestamp commit under the queue lock.
    Json record_turn(const Completion& result, size_t n, unsigned thoughts, const Json& visible_ms,
                     Clock::time_point origin) const {
        Json record{
            {"id", call.input.id},
            {"max_tokens", call.input.max_tokens},
            {"reasoning_effort", qwen::effort_name(call.input.effort)},
            {"output_tokens", n}, {"reasoning_tokens", thoughts},
            {"lookup_proposed", result.lookup_proposed}, {"lookup_accepted", result.lookup_accepted},
            {"lookup_batches", result.lookup_batches},
            {"proposed", result.proposed}, {"accepted", result.accepted}, {"replayed", result.replayed},
            {"repaired", result.repaired},
            {"shared_prefix_tokens", result.shared_prefix_tokens},
            {"history_common_tokens", result.history_common_tokens}, {"history_gap_tokens", result.history_gap_tokens()},
            {"history_recomputed", result.history_recomputed}, {"history_repair_ms", result.history_repair_ms},
            {"packed_prefill_tokens", result.packed_prefill_tokens},
            {"wave_prefill_tokens", result.wave_prefill_tokens},
            {"mixed_turns", result.mixed_turns}, {"mixed_prefill_tokens", result.mixed_prefill_tokens},
            {"mixed_decode_rows", result.mixed_decode_rows},
            {"qsa_interval_rows", result.qsa_interval_rows},
            {"kv_reserved_tokens", result.kv_reserved_tokens}, {"kv_evicted_tokens", result.kv_evicted_tokens},
            {"kv_wait_ms", result.kv_wait_ms},
            {"coalesced_tokens", result.coalesced_tokens}, {"coalesced_rows", result.coalesced_rows},
            {"joint_batches", result.joint_batches}, {"joint_proposed", result.joint_proposed},
            {"joint_accepted", result.joint_accepted}, {"pipelined_tokens", result.pipelined_tokens},
            {"verified_batches", result.verified_batches}, {"cpu_picks", result.cpu_picks},
            {"verified_rows", result.verified_rows}, {"drafted", result.drafted},
            {"screened_rows", result.screened_rows},
            {"cpu_gate_batches", result.cpu_gate_batches}, {"cpu_gate_late", result.cpu_gate_late},
            {"expert_cpu_prefill", result.host_experts.experts}, {"expert_cpu_rows", result.host_experts.rows},
            {"expert_cpu_wire_bytes", result.host_experts.wire},
            {"expert_cpu_single", result.host_experts.single},
            {"expert_demand_bytes", result.host_experts.demand.bytes},
            {"image_count", call.images.size()}, {"image_tokens", image_tokens}, {"image_ms", image_ms},
            {"expert_layers", result.expert_layers}, {"expert_device_layers", result.expert_device_layers},
            {"expert_shadow_bytes", result.expert_shadow}, {"expert_down_hits", result.expert_down_hits},
            {"expert_panel_bytes", result.panels.bytes}, {"expert_panel_reuse_bytes", result.panels.reuse},
            {"expert_promoted_bytes", result.panels.promoted},
            {"expert_miss_layers", result.expert_misses}, {"expert_prefetch_bytes", result.expert_prefetch},
            {"decode_warmup_steps", result.decode_warmup.steps}, {"decode_warmup_ms", result.decode_warmup.ms},
            {"decode_warmup_bytes", result.decode_warmup.uploads},
            {"expert_h2d_bytes", result.expert_bytes}, {"expert_prefill_bytes", result.expert_prefill},
            {"expert_host_hit_bytes", result.expert_host_hits},
            {"decoding_on_arrival", result.prefill_relay.decoding_on_arrival},
            {"handoff_bytes", result.prefill_relay.bytes}, {"handoff_wire_bytes", result.prefill_relay.wire},
            {"handoff_ms", result.prefill_relay.copy_ms},
            {"prefix_stage_ms", result.prefill_relay.send_ms}, {"suffix_stage_ms", result.prefill_relay.receive_ms},
            {"helper_stages_ms", result.prefill_relay.helper_ms},
            {"prefill_step", result.prefill_relay.window},
            {"relay_tokens", result.prefill_relay.relay_tokens}, {"relay_ms", result.prefill_relay.relay_ms},
            {"ple_rows", result.row_reads}, {"ple_hits", result.row_hits},
            {"prefill_stage_ms", result.prefill_relay.stage_ms}, {"ple_read_ms", result.prefill_relay.ple_read_ms},
            {"decode_ple_ms", result.decode_ple_ms},
            {"prefill_dense_rows", {{"fp32", result.prefill_dense.fp32}, {"f16", result.prefill_dense.f16},
                                    {"f16x2", result.prefill_dense.f16x2}, {"q8_digits", result.prefill_dense.q8_digits},
                                    {"q8_block32", result.prefill_dense.q8_block32}}},
            {"prefill_expert_rows", {{"fp32", result.prefill_experts.fp32}, {"f16", result.prefill_experts.f16},
                                      {"i8", result.prefill_experts.i8}, {"i8x2", result.prefill_experts.i8x2},
                                      {"i8x3", result.prefill_experts.i8x3},
                                      {"i8x4", result.prefill_experts.i8x4}, {"flash_iq", result.prefill_experts.flash_iq}}},
            {"flash_iq_down_rows", result.flash_iq_down_rows},
            {"http_body_ms", ms(ingress.body - ingress.headers)},
            {"http_parse_ms", ms(ingress.parsed - ingress.body)},
            {"http_admit_ms", ms(received - ingress.parsed)},
            {"scheduler_ms", result.scheduler_ms}, {"prefill_chunks", result.prefill_chunks},
            {"first_sequence", first_sequence}, {"first_at_ms", nullptr},
            {"first_visible_ms", visible_ms}, {"model_first_ms", nullptr}, {"prompt_ms", nullptr},
            {"decode_ms", nullptr}, {"prefill_tps", nullptr}, {"decode_tps", nullptr}};
        const auto& widths = result.draft_cost.widths;
        for (unsigned i = 0; i < widths.size(); ++i) {
            const auto& b = widths[i];
            if (b.batches || b.skipped) record["draft_cost"].push_back({
                {"depth", i + 1}, {"batches", b.batches}, {"verified", b.verified}, {"accepted", b.accepted},
                {"skipped", b.skipped}, {"elapsed_ms", b.elapsed_ms}});
        }
        const auto& bins = result.confidence.bins;
        for (unsigned i = 0; i < bins.size(); ++i) for (unsigned j = 0; j < bins[i].size(); ++j) {
            const auto& b = bins[i][j];
            if (b.issued) record["draft_confidence"].push_back({
                {"depth", i + 1}, {"decile", j}, {"issued", b.issued}, {"verified", b.verified}, {"accepted", b.accepted}});
        }
        if (const auto& doc = result.document_prefix; doc.restored_tokens || doc.retained_tokens || doc.relay_bytes)
            record["document_prefix"] = {{"restored_tokens", doc.restored_tokens},
                                         {"retained_tokens", doc.retained_tokens}, {"relay_bytes", doc.relay_bytes}};
        if (const auto& t = result.flash_triple; t.batches)
            record["flash_triple"] = {{"batches", t.batches}, {"proposed", 2*t.batches},
                                    {"first", t.first}, {"both", t.both},
                                    {"accepted", t.first+t.both}, {"repaired", t.batches-t.both}};
        if (const auto& a = result.flash_ahead; a.depth)
            record["flash_ahead"] = {{"enabled", true}, {"chains", a.chains}, {"drafted", a.drafted}, {"depth", a.depth},
                                   {"attempts", a.attempts}, {"reused", a.reused}, {"wasted", a.attempts-a.reused},
                                   {"pair_chains", a.pair_chains}, {"pair_attempts", a.pair_attempts},
                                   {"pair_reused", a.pair_reused}, {"promoted", a.promoted},
                                   {"initial", a.initial}, {"early", a.early},
                                   {"layers", a.layers}, {"wasted_layers", a.layers-a.depth*a.reused}};
        if (const auto& cp = result.flash_checkpoint; cp.cuts || cp.rewind_bytes)
            record["flash_prefix"] = {{"cuts", cp.cuts}, {"saved_bytes", cp.cut_bytes},
                                      {"restored_bytes", cp.rewind_bytes}};
        if (const auto& cp = result.flash_checkpoint; cp.bytes) {
            const char* kind = !cp.prefill_pauses ? "decode" : cp.committed_tokens == cp.position ? "window" : "layer";
            record["flash_checkpoint"] = {{"kind", kind},
                {"completed_layers", cp.completed_layers}, {"position", cp.position},
                {"committed_tokens", cp.committed_tokens}, {"bytes", cp.bytes},
                {"prefill_pauses", cp.prefill_pauses}, {"decode_pauses", cp.decode_pauses},
                {"saved_bytes", cp.saved_bytes}, {"restored_bytes", cp.restored_bytes},
                {"save_ms", cp.save_ms}, {"restore_ms", cp.restore_ms}, {"max_wait_ms", cp.max_wait_ms}};
        }
        if (replica >= 0) record["replica"] = replica;
        if (first_sequence) record["first_at_ms"] = ms(first - origin);
        if (!result.generated.empty()) {
            record["model_first_ms"] = result.first_ms;
            record["prompt_ms"] = result.prompt_ms;
            record["decode_ms"] = result.decode_ms;
            if (result.decode_ms > 0 && n > 1) record["decode_tps"] = 1000. * (n - 1) / result.decode_ms;
        }
        return record;
    }

    Json snapshot(bool paused, Clock::time_point origin) const {
        // The previous turn lives in recent. The reserved slot has no progress.
        const auto n = handoff() ? 0 : emitted.load(std::memory_order_acquire);
        const auto now = Clock::now();
        Json row{{"id", call.input.id}, {"elapsed_ms", ms(now - received)},
                 {"status", cancelled ? "cancelling" : handoff() ? "queued" : paused ? "paused" :
                            waiting_kv ? "waiting_kv" : running() ? "running" : "queued"},
                 {"input_tokens", handoff() ? 0 : input}, {"cached_tokens", handoff() ? 0 : cached},
                 {"prefilled_tokens", handoff() ? 0 : cursor - cached}, {"output_tokens", n},
                 {"max_tokens", call.input.max_tokens}, {"first_at_ms", nullptr}, {"decode_tps", nullptr}};
        if (handoff()) row["handoff"] = true;
        if (n) row["first_at_ms"] = ms(first - origin);
        if (n > 1 && now > first) row["decode_tps"] = 1000. * (n - 1) / ms(now - first);
        return row;
    }
};
using Ticket = std::shared_ptr<Job>;

} // namespace ae::server::detail
