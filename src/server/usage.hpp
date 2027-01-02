#pragma once
#include "protocol.hpp"
#include "execution/project_draft.hpp"
#include <array>
#include <atomic>
#include <cmath>
#include <deque>
#include <memory>

namespace ae::server::detail {

struct Usage {
    uint64_t completed=0, cancelled=0, failed=0;
    uint64_t inputs=0, cached=0, outputs=0, reasoning=0;
    void add(const qwen::Completion& r, unsigned thoughts, std::size_t output_tokens) {
        if (r.reason=="cancelled") ++cancelled;
        else if (r.reason=="error") ++failed;
        else ++completed;
        inputs+=r.prompt_tokens;
        cached+=r.cached_tokens;
        outputs+=output_tokens;
        reasoning+=thoughts;
    }

    Json report(unsigned parallel, unsigned active, unsigned queued) const {
        return {{"parallel",parallel}, {"active",active}, {"queued",queued},
                {"completed",completed}, {"cancelled",cancelled}, {"failed",failed},
                {"input_tokens",inputs}, {"cached_tokens",cached}, {"output_tokens",outputs},
                {"reasoning_tokens",reasoning}, {"total_tokens",inputs+outputs}};
    }
};

// Per-account sums survive eviction from recent. Only materialize JSON on polling.
struct Observations {
    struct Bucket {
        uint64_t loads=0;
        double load_ms=0, initial_first_ms=0, initial_decode_ms=0;
        uint64_t requests=0, fresh=0, cached=0, steps=0;
        double prompt_ms=0, first_ms=0, decode_ms=0;
        uint64_t proposed=0, accepted=0, lookup_proposed=0, lookup_accepted=0;
        uint64_t verified_batches=0, verified_rows=0, expert_bytes=0, expert_prefill=0;
        uint64_t verify_two=0, verify_three=0;
        codec::HostTraffic host;
    };
    static constexpr std::array names{"cold_short", "cold_long", "follow_short", "follow_long"};
    std::array<Bucket, names.size()> buckets{};
    uint64_t last_epoch=0;

    void add(const qwen::Completion& r, uint64_t epoch=1, double load_ms=0) {
        auto timed = [](double ms) { return ms > 0 && std::isfinite(ms); };
        const bool completed = r.reason == "stop" || r.reason == "length" || r.reason == "tool_calls";
        if (!completed || r.prompt_tokens <= r.cached_tokens || r.generated.size() < 2 ||
            !timed(r.prompt_ms) || !timed(r.first_ms) || !timed(r.decode_ms)) return;

        const auto fresh = r.prompt_tokens - r.cached_tokens;
        auto& b = buckets[(r.cached_tokens ? 2 : 0) + (fresh >= 512)];
        // Charge the first usable completion once per account and load.
        // Never expose the shared epoch or count loads that the account missed.
        if (last_epoch != epoch) {
            last_epoch = epoch;
            ++b.loads;
            b.load_ms += load_ms;
            b.initial_first_ms += r.first_ms;
            b.initial_decode_ms += r.decode_ms;
        }
        ++b.requests;
        b.fresh += fresh;
        b.cached += r.cached_tokens;
        b.steps += r.generated.size() - 1;
        b.prompt_ms += r.prompt_ms;
        b.first_ms += r.first_ms;
        b.decode_ms += r.decode_ms;
        b.proposed += r.proposed;
        b.accepted += r.accepted;
        b.lookup_proposed += r.lookup_proposed;
        b.lookup_accepted += r.lookup_accepted;
        b.verified_batches += r.verified_batches;
        b.verified_rows += r.verified_rows;
        b.verify_two += r.verify_two;
        b.verify_three += r.verify_three;
        b.expert_bytes += r.expert_bytes;
        b.expert_prefill += r.expert_prefill;
        b.host.accumulate(r.host_experts);
    }

    Json report() const {
        auto out = Json::object();
        for (size_t i=0; i<buckets.size(); ++i) {
            const auto& b = buckets[i];
            if (!b.requests) continue;
            out[names[i]] = {
                {"loads", b.loads}, {"load_ms", b.load_ms},
                {"initial_first_ms", b.initial_first_ms}, {"initial_decode_ms", b.initial_decode_ms},
                {"requests", b.requests}, {"fresh_tokens", b.fresh}, {"cached_tokens", b.cached},
                {"decode_steps", b.steps}, {"prompt_ms", b.prompt_ms}, {"model_first_ms", b.first_ms},
                {"decode_ms", b.decode_ms}, {"proposed", b.proposed}, {"accepted", b.accepted},
                {"lookup_proposed", b.lookup_proposed}, {"lookup_accepted", b.lookup_accepted},
                {"verified_batches", b.verified_batches}, {"verified_rows", b.verified_rows},
                {"verify_two", b.verify_two}, {"verify_three", b.verify_three},
                {"expert_h2d_bytes", b.expert_bytes}, {"expert_prefill_bytes", b.expert_prefill},
                {"expert_cpu_prefill", b.host.experts}, {"expert_cpu_wire_bytes", b.host.wire},
                {"expert_demand_bytes", b.host.demand.bytes}};
        }
        return out;
    }
};

// The sequence advances at emission time. Totals include terminal tokens
// and are charged once, even if the client disconnects during SSE.
struct Account {
    Usage usage;
    Observations observations;
    std::atomic<uint64_t> sequence{0};
    std::deque<std::shared_ptr<const Json>> recent;
    draft::ProjectStore drafts;
};
} // namespace ae::server::detail
