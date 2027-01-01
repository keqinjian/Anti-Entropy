#include "protocol.hpp"
#include "response_store.hpp"
#include "duet.hpp"
#include "usage.hpp"
#include "model/qwen_vision.hpp"
#include "execution/stream_health.hpp"
#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <utility>

namespace ae::server {
namespace {
using namespace detail;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Http = httplib::Server;
using In = httplib::Request;
using Out = httplib::Response;
constexpr std::array levels{"off", "low", "high", "xhigh"};

void reply(Out& out, const Json& data, int status = 200) {
    out.status = status;
    out.set_content(encode(data), "application/json; charset=utf-8");
}

void reject(Out& out, const Error& e) {
    if (e.status == 401) out.set_header("WWW-Authenticate", "Bearer");
    if (e.status == 429) out.set_header("Retry-After", "1");
    reply(out, error_body(e), e.status);
}

bool authorized(const In& req, const std::string& key) {
    if (req.get_header_value_count("Authorization") != 1) return false;
    auto header = req.get_header_value("Authorization");
    if (!header.starts_with("Bearer ") || header.size() != 7 + key.size()) return false;
    unsigned diff = 0;
    for (std::size_t i = 0; i < key.size(); ++i)
        diff |= static_cast<unsigned char>(header[i + 7] ^ key[i]);
    return diff == 0;
}

const std::string& principal(Out& out) {
    return *out.user_data.get<std::string>("principal");
}

constexpr auto project_header = "X-AE-Draft-Project";

std::string project_id(const In& req) {
    auto id = req.get_header_value(project_header);
    if (req.get_header_value_count(project_header) != 1 || id.empty() || id.size() > 64 ||
        id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") != id.npos)
        invalid("Supply a single X-AE-Draft-Project identifier (1..64 letters, digits, dots, dashes or underscores).");
    return id;
}

double ms(Clock::duration elapsed) {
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
    std::optional<Clock::time_point> started;
    bool waiting = false, handoff = false; // Between choices: counts toward admission, but cannot run.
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
};
using Ticket = std::shared_ptr<Job>;

// Bound both the prompt and the output without tokenizing on the GPU worker.
bool short_text(const Call& call) {
    if (call.input.max_tokens > 128 || !call.images.empty()) return false;
    size_t bytes = 0;
    for (const auto& definition : call.input.tools) {
        bytes += definition.size();
        if (bytes > 1024) return false;
    }
    for (const auto& m : call.input.messages) {
        bytes += m.role.size() + m.content.size() + m.reasoning.size() + m.tool_call_id.size();
        if (bytes > 1024 || !m.images.empty()) return false;
        for (const auto& fn : m.tool_calls) {
            bytes += fn.id.size() + fn.name.size() + 32;
            for (const auto& [key, value] : fn.arguments) bytes += key.size() + value.size() + 24;
            if (bytes > 1024) return false;
        }
    }
    return true;
}

// One credential, one cache and telemetry domain. Never store prompts or
// credentials in the ledger. Account addresses stay stable across admissions.
class Queue {
    std::mutex mutex;
    std::condition_variable change;
    std::deque<Ticket> line;
    std::map<std::string, Account> accounts;
    Usage aggregate;
    uint64_t load_epoch = 1;
    double load_ms;
    const unsigned slots, parallel;
    const bool single_flash;
    unsigned active = 0, counting = 0, submitting = 0;
    Clock::time_point last_work = Clock::now();
    std::string_view phase = "ok";
    Ticket projecting, paused, borrower;

    Json status() const {
        // A duet submitter can outlive both writers during the final restore.
        // This is a model hold, not an additional active request.
        return {{"status", phase}, {"loaded", phase == "ok" || phase == "draining"},
                {"parallel", parallel}, {"active", active}, {"queued", line.size() - active},
                {"counting", counting}, {"submitting", submitting}};
    }

    void require_ready() const {
        if (phase != "ok") throw Error{503, "model_unavailable", "Model is not accepting requests."};
        // Counting and generation share the HTTP pool. Reserve a control worker.
        if (line.size() + counting + submitting >= parallel + 2)
            throw Error{429, "queue_full", "Generation and input counting queue full."};
    }
    static void assign_id(Call& call) {
        static std::atomic<std::uint64_t> next{1};
        call.input.id = (call.api == Api::chat ? "chatcmpl-" : "resp_")
                      + std::to_string(Clock::now().time_since_epoch().count()) + "_" + std::to_string(next++);
        if (call.choices && !call.index) call.choices->id = call.input.id;
    }

    const Clock::time_point origin = Clock::now();

public:
    explicit Queue(const Options& options)
        : load_ms(options.initial_load_ms), slots(options.parallel), parallel(capacity(options)),
          single_flash(parallel == 1 && options.runtime.flash_checkpoint_bytes) {}

    void progress(Job& job, size_t total, size_t reused, size_t done) {
        std::lock_guard lock(mutex);
        job.input = total;
        job.cached = reused;
        job.cursor = done;
    }

    // One tick per model token, independent of UTF-8 buffering and SSE
    // framing. Only the first token needs a clock read.
    void emitted(Job& job) {
        const auto tick = job.owner.sequence.fetch_add(1, std::memory_order_relaxed) + 1;
        const auto n = job.emitted.load(std::memory_order_relaxed);
        if (!n) {
            job.first_sequence = tick;
            job.first = Clock::now();
        }
        // The request thread is the only publisher. Readers that observe
        // a nonzero count may now read the immutable first-token timestamp.
        job.emitted.store(n + 1, std::memory_order_release);
    }

    std::shared_ptr<draft::ProjectDraft> open_project(const std::string& user, std::string id) {
        std::lock_guard lock(mutex);
        require_ready();
        return accounts[user].drafts.open(std::move(id));
    }

    void clear_project(const std::string& user, const std::string& id) {
        std::lock_guard lock(mutex);
        accounts[user].drafts.clear(id);
    }

    Ticket admit(Call call, Ingress times) {
        std::lock_guard lock(mutex);
        require_ready();
        assign_id(call);
        auto& account = accounts[call.input.principal];
        line.push_back(std::make_shared<Job>(std::move(call), account, times));
        return line.back();
    }

    Ticket continue_choice(const Ticket& job) {
        // Copy and allocate outside the queue mutex. The old ticket holds
        // the one logical admission until this replacement is ready.
        auto candidate = job->call;
        ++candidate.index;
        ++candidate.input.sampling.seed;
        assign_id(candidate);
        const auto now = Clock::now();
        auto next = std::make_shared<Job>(std::move(candidate), job->owner, Ingress{now, now, now});
        std::lock_guard lock(mutex);
        const auto it = std::find(line.begin(), line.end(), job);
        if (it == line.end() || !job->handoff)
            throw Error{500, "inference_error", "Generation failed."};
        if (job->cancelled)
            throw Error{409, "cancelled", "Request cancelled."};
        // An already admitted logical request can finish even during
        // drain. Rotate to the tail without allocating another queue slot.
        *it = next;
        std::rotate(it, it + 1, line.end());
        change.notify_all();
        return next;
    }

    bool abandon_choice(const Ticket& job) {
        std::lock_guard lock(mutex);
        if (!job->handoff || !std::erase(line, job)) return false;
        last_work = Clock::now();
        change.notify_all();
        return job->cancelled;
    }

    bool acquire(const Ticket& job, const std::function<bool()>& stopped) {
        for (;;) {
            const bool offline = stopped();
            std::unique_lock lock(mutex);
            // A disconnect can race the claim. Drain the committed result
            // even when no more bytes can be written to this socket.
            if (job->peer) {
                if (offline) job->cancelled = true;
                return true;
            }
            if (offline) {
                job->waiting = false;
                return false;
            }
            // The tower has a single host memory reservation. While busy,
            // let text requests pass queued images without blocking decode.
            auto eligible = [&](const Ticket& t) {
                return !t->handoff && !t->started && !t->cancelled && (!projecting || t->call.images.empty())
                       && (!paused || (t == borrower && !paused->cancelled));
            };
            auto next = std::find_if(line.begin(), line.end(), eligible);
            const bool available = submitting ? paused && borrower == job && active < parallel : active < slots;
            if (available && next != line.end() && *next == job) {
                job->started = Clock::now();
                ++active;
                if (!job->call.images.empty()) projecting = job;
                change.notify_all();
                return true;
            }
            // Signal once, after the visitor has a writer. Only the long
            // decoder can act on this hint, under the usual queue lock.
            if (!job->waiting && single_flash && active && !paused) {
                const auto front = std::find_if(line.begin(), line.end(), [](const Ticket& t) { return !t->handoff; });
                if (front != line.end() && (*front)->started && (*front)->call.input.max_tokens > 128 &&
                    short_text(job->call))
                    (*front)->short_arrived.store(true, std::memory_order_relaxed);
            }
            job->waiting = true;
            change.wait_for(lock, 50ms);
        }
    }

    Ticket partner(const Ticket& owner) {
        std::lock_guard lock(mutex);
        if (active != 1 || line.size() < 2 || paused || projecting || owner->cancelled || owner->handoff) return {};
        auto it = std::find_if(line.begin(), line.end(), [](const Ticket& t) {
            return !t->handoff && !t->started && !t->cancelled;
        });
        if (it == line.end()) return {};
        const auto& next = *it;
        if (!next->waiting || !duet_text(next->call) ||
            short_text(owner->call) != short_text(next->call)) return {};
        return next;
    }

    bool claim(const Ticket& owner, const Ticket& next, bool first) {
        std::lock_guard lock(mutex);
        if (phase != "ok" || active != 1 || paused || owner->cancelled || next->cancelled ||
            owner->handoff || next->handoff || next->started || !next->waiting ||
            std::find(line.begin(), line.end(), next) == line.end()) return false;
        next->peer = std::make_shared<PeerStream>();
        next->started = Clock::now();
        ++active;
        if (first) ++submitting;
        change.notify_all();
        return true;
    }

    // The two writers may already have sent their terminal frames. Keep
    // the model pinned until the runtime has restored its primary state.
    void submitted() {
        std::lock_guard lock(mutex);
        --submitting;
        last_work = Clock::now();
        change.notify_all();
    }

    Ticket short_waiter(const Job& owner, unsigned committed, bool decode = false) {
        std::lock_guard lock(mutex);
        // A pipelined prefill can offer to drain a window before the last
        // stage has published any progress. The runtime excludes the tail.
        if (owner.handoff || !owner.started || owner.cancelled || (owner.input && committed >= owner.input)) return {};
        if (paused) {
            if (submitting) return {}; // A short visitor must finish before the pair resumes.
            // Only two decoding workers may alternate. A prefill guest must
            // finish before the long prompt can reclaim its slot.
            if (decode && borrower.get() == &owner && paused->emitted.load()) return paused;
            return {};
        }
        for (const auto& t : line) {
            if (t->handoff || t->started || t->cancelled) continue;
            if (t->waiting && short_text(t->call)) return t;
            if (submitting) break; // A later visitor cannot pass the head of a duet queue.
        }
        return {};
    }

    // Give the reserved slot to a waiting job or directly back to its
    // suspended peer. Normal FIFO admission resumes when the pair drains.
    void lend(const Ticket& owner, const Ticket& next, const std::function<bool()>& stopped) {
        std::unique_lock lock(mutex);
        if (!next || owner->cancelled || owner->handoff || next->handoff) return;
        if (paused) {
            if (paused != next || borrower != owner) return;
            std::swap(paused, borrower);
        } else {
            if (next->cancelled || std::find(line.begin(), line.end(), next) == line.end()) return;
            // An arrival during the save must not shorten a paired turn.
            owner->short_arrived.store(false, std::memory_order_relaxed);
            paused = owner;
            borrower = next;
            --active;
        }
        change.notify_all();
        const auto deadline = Clock::now() + 500ms;
        while (paused == owner && borrower) {
            // Only an unclaimed grant can expire. Once started, even a
            // cancelled owner must wait for release before touching the GPU.
            if (!borrower->started && (owner->cancelled || borrower->cancelled || Clock::now() >= deadline)) break;
            if (change.wait_for(lock, 50ms) != std::cv_status::timeout || owner->cancelled) continue;
            lock.unlock();
            try { if (stopped()) owner->cancelled = true; }
            catch (...) { owner->cancelled = true; } // Lost transport during a keep-alive.
            lock.lock();
        }
        if (paused != owner) return; // The other worker yielded back.
        borrower.reset();
        paused.reset();
        ++active;
        change.notify_all();
    }

    void projected() {
        std::lock_guard lock(mutex);
        projecting.reset();
        change.notify_all();
    }

    bool cancel(std::string_view id, std::string_view user) {
        std::lock_guard lock(mutex);
        for (auto& job : line) {
            const auto& call = job->call;
            if (call.input.principal != user ||
                (call.input.id != id && (!call.choices || call.choices->id != id))) continue;
            job->cancelled = true;
            change.notify_all();
            return true;
        }
        return false;
    }

    std::size_t release(const Ticket& job, qwen::Completion& result, unsigned thoughts, const Json& visible_ms,
                        bool reserve_choice = false) {
        std::lock_guard lock(mutex);
        const auto it = std::find(line.begin(), line.end(), job);
        if (it == line.end()) return result.generated.size();
        if (job->handoff) {
            // A transport cleanup must not account the completed turn twice.
            line.erase(it);
            last_work = Clock::now();
            change.notify_all();
            return result.generated.size();
        }
        if (job->cancelled) result.reason = "cancelled";
        job->handoff = reserve_choice && job->call.more() &&
            (result.reason == "stop" || result.reason == "length" || result.reason == "tool_calls");
        if (!job->handoff) line.erase(it);
        last_work = Clock::now();
        if (job->started) --active;
        if (borrower == job) borrower.reset();
        if (projecting == job) projecting.reset();
        change.notify_all();
        // Revoke a failed visitor before the waiting owner can park its history.
        auto discard = std::move(job->discard_flash_prefix);
        if (discard && (result.reason == "cancelled" || result.reason == "error")) discard();
        if (job->peer) job->peer->settle(result.reason == "stop" || result.reason == "length");
        // A throwing generator loses its Completion, but progress and emitted
        // tokens are already observable. Count those once, without inventing IDs.
        if (!result.prompt_tokens && job->input) {
            result.prompt_tokens = static_cast<unsigned>(job->input);
            result.cached_tokens = static_cast<unsigned>(job->cached);
        }
        const auto emitted = job->emitted.load();
        const auto n = std::max(result.generated.size(), emitted);
        aggregate.add(result, thoughts, n);
        job->owner.usage.add(result, thoughts, n);
        job->owner.observations.add(result, load_epoch, load_ms);
        // Terminal tokens do not enter the text callback.
        const auto silent = n - emitted;
        const auto end_sequence = job->owner.sequence.fetch_add(silent, std::memory_order_relaxed) + silent;
        const auto now = Clock::now();
        Json record{
            {"id", job->call.input.id}, {"reason", result.reason}, {"input_tokens", result.prompt_tokens},
            {"max_tokens", job->call.input.max_tokens},
            {"reasoning_effort", levels.at(static_cast<int>(job->call.input.effort))},
            {"cached_tokens", result.cached_tokens}, {"output_tokens", n}, {"reasoning_tokens", thoughts},
            {"lookup_proposed",result.lookup_proposed}, {"lookup_accepted",result.lookup_accepted},
            {"lookup_batches",result.lookup_batches},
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
            {"screened_rows",result.screened_rows},
            {"cpu_gate_batches", result.cpu_gate_batches}, {"cpu_gate_late", result.cpu_gate_late},
            {"expert_cpu_prefill", result.host_experts.experts}, {"expert_cpu_rows", result.host_experts.rows},
            {"expert_cpu_wire_bytes", result.host_experts.wire},
            {"expert_cpu_single", result.host_experts.single},
            {"expert_demand_bytes", result.host_experts.demand.bytes},
            {"image_count", job->call.images.size()}, {"image_tokens", job->image_tokens}, {"image_ms", job->image_ms},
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
            {"http_body_ms", ms(job->ingress.body - job->ingress.headers)},
            {"http_parse_ms", ms(job->ingress.parsed - job->ingress.body)},
            {"http_admit_ms", ms(job->received - job->ingress.parsed)},
            {"queue_ms", ms(job->started.value_or(now) - job->received)}, {"total_ms", ms(now - job->received)},
            {"scheduler_ms", result.scheduler_ms}, {"prefill_chunks", result.prefill_chunks},
            {"first_sequence", job->first_sequence}, {"first_at_ms", nullptr},
            {"end_sequence", end_sequence}, {"end_at_ms", ms(now - origin)},
            {"first_visible_ms", visible_ms}, {"model_first_ms", nullptr}, {"prompt_ms", nullptr},
            {"decode_ms", nullptr}, {"prefill_tps", nullptr}, {"decode_tps", nullptr}};
        const auto& widths=result.draft_cost.widths;
        for (unsigned i=0;i<widths.size();++i) {
            const auto& b=widths[i];
            if (b.batches || b.skipped) record["draft_cost"].push_back({
                {"depth",i+1},{"batches",b.batches},{"verified",b.verified},{"accepted",b.accepted},
                {"skipped",b.skipped},{"elapsed_ms",b.elapsed_ms}});
        }
        const auto& bins=result.confidence.bins;
        for (unsigned i=0;i<bins.size();++i) for (unsigned j=0;j<bins[i].size();++j) {
            const auto& b=bins[i][j];
            if (b.issued) record["draft_confidence"].push_back({
                {"depth",i+1},{"decile",j},{"issued",b.issued},{"verified",b.verified},{"accepted",b.accepted}});
        }
        if (auto& d = job->call.project) {
            record["project_draft"] = {{"sources", d->snapshot.size()}, {"batches", d->batches},
                {"proposed", d->proposed}, {"accepted", d->accepted}, {"revoked", d->revoked.load()},
                {"query_us", d->query_us}, {"index_us", d->index_us}};
            if (result.reason == "stop" && !thoughts) job->owner.drafts.publish(*d);
            d.reset();
        }
        if (const auto& doc = result.document_prefix; doc.restored_tokens || doc.retained_tokens || doc.relay_bytes)
            record["document_prefix"] = {{"restored_tokens",doc.restored_tokens},
                                         {"retained_tokens",doc.retained_tokens},{"relay_bytes",doc.relay_bytes}};
        if (const auto& t=result.flash_triple; t.batches)
            record["flash_triple"]={{"batches",t.batches},{"proposed",2*t.batches},
                                    {"first",t.first},{"both",t.both},
                                    {"accepted",t.first+t.both},{"repaired",t.batches-t.both}};
        if (const auto& a=result.flash_ahead; a.depth)
            record["flash_ahead"]={{"enabled",true},{"chains",a.chains},{"drafted",a.drafted},{"depth",a.depth},
                                   {"attempts",a.attempts},{"reused",a.reused},{"wasted",a.attempts-a.reused},
                                   {"pair_chains",a.pair_chains},{"pair_attempts",a.pair_attempts},
                                   {"pair_reused",a.pair_reused},{"promoted",a.promoted},
                                   {"initial",a.initial},{"early",a.early},
                                   {"layers",a.layers},{"wasted_layers",a.layers-a.depth*a.reused}};
        if (const auto& cp = result.flash_checkpoint; cp.cuts || cp.rewind_bytes)
            record["flash_prefix"] = {{"cuts",cp.cuts},{"saved_bytes",cp.cut_bytes},
                                      {"restored_bytes",cp.rewind_bytes}};
        if (const auto& cp = result.flash_checkpoint; cp.bytes) {
            const char* kind = !cp.prefill_pauses ? "decode" : cp.committed_tokens == cp.position ? "window" : "layer";
            record["flash_checkpoint"] = {{"kind", kind},
                {"completed_layers", cp.completed_layers}, {"position", cp.position},
                {"committed_tokens", cp.committed_tokens}, {"bytes", cp.bytes},
                {"prefill_pauses", cp.prefill_pauses}, {"decode_pauses", cp.decode_pauses},
                {"saved_bytes", cp.saved_bytes}, {"restored_bytes", cp.restored_bytes},
                {"save_ms", cp.save_ms}, {"restore_ms", cp.restore_ms}, {"max_wait_ms", cp.max_wait_ms}};
        }
        if (job->replica >= 0) record["replica"] = job->replica;
        if (emitted) record["first_at_ms"] = ms(job->first - origin);
        if (!result.generated.empty()) {
            record["model_first_ms"] = result.first_ms;
            record["prompt_ms"] = result.prompt_ms;
            record["decode_ms"] = result.decode_ms;
            if (result.prompt_ms > 0 && result.prompt_tokens > result.cached_tokens)
                record["prefill_tps"] = 1000. * (result.prompt_tokens - result.cached_tokens) / result.prompt_ms;
            if (result.decode_ms > 0 && n > 1) record["decode_tps"] = 1000. * (n - 1) / result.decode_ms;
        }
        auto& history = job->owner.recent;
        history.push_front(std::move(record));
        if (history.size() > 32) history.pop_back();
        if (job->handoff) {
            job->started.reset();
            job->waiting = false;
        }
        return n;
    }

    Json health() {
        std::lock_guard lock(mutex);
        return status();
    }

    size_t count(const Options& options, const Request& request) {
        {
            std::lock_guard lock(mutex);
            require_ready();
            ++counting;
        }
        struct Reader {
            Queue& q;
            ~Reader() {
                std::lock_guard lock(q.mutex);
                --q.counting;
                q.last_work = Clock::now();
            }
        } reader{*this};
        return options.count_input(request);
    }

    // Admission, drain and release are linearized under the same lock.
    // Never hold that lock while waiting for a device or the file system.
    Json control(std::string_view action, const Options& options) {
        std::unique_lock lock(mutex);
        // Check all principals and close admission in the same critical section.
        // A quiet poll on Studio's own account cannot establish global idleness.
        const bool idle = action == "try-unload";
        if (idle && (phase != "ok" || !line.empty() || counting || submitting ||
                     Clock::now() - last_work < 90s)) {
            auto result = status();
            result["acquired"] = false;
            return result;
        }
        if (phase == "loading" || phase == "unloading")
            throw Error{409, "transition_in_progress", "A weight transition is in progress."};
        if (action == "drain" || action == "resume") {
            if (phase == "unloaded") throw Error{409, "model_unloaded", "Load the model first."};
            phase = action == "drain" ? "draining" : "ok";
            last_work = Clock::now();
            return status();
        }
        const bool load = action == "load";
        if (load == (phase != "unloaded")) return status();
        if (!line.empty() || counting || submitting)
            throw Error{409, "model_busy", "Drain first and wait for all requests to finish."};
        for (auto& [_, account] : accounts) account.drafts.clear();
        phase = load ? "loading" : "unloading";
        lock.unlock();
        auto failed = [&](const char* message) {
            lock.lock();
            phase = "unloaded";
            return Error{503, "model_transition_failed", message};
        };
        const auto start = Clock::now();
        try {
            options.set_loaded(load);
        } catch (const std::exception& e) {
            throw failed(e.what());
        } catch (...) {
            // Keep the model unloaded even if a custom runtime throws a non-std exception.
            throw failed("Model transition interrupted.");
        }
        const auto elapsed = ms(Clock::now() - start);
        lock.lock();
        if (load) {
            ++load_epoch;
            load_ms = elapsed;
        }
        phase = load ? "ok" : "unloaded";
        last_work = Clock::now();
        auto result = status();
        if (idle) result["acquired"] = true;
        return result;
    }

    Json stats(const std::string& user) {
        std::lock_guard lock(mutex);
        auto report = [&](const std::string& name, const Account& account) {
            unsigned running = 0, waiting = 0;
            for (auto& job : line) if (job->call.input.principal == name) {
                if (!job->handoff && job->started && job != paused) ++running;
                else ++waiting;
            }
            return account.usage.report(parallel, running, waiting);
        };
        if (!user.empty()) return report(user, accounts[user]);
        auto all = aggregate.report(parallel, active, unsigned(line.size()) - active);
        auto clients = Json::object();
        for (const auto& [name, account] : accounts) clients[name] = report(name, account);
        all["clients"] = std::move(clients);
        return all;
    }

    Json requests(const std::string& user) {
        std::lock_guard lock(mutex);
        auto jobs = Json::array();
        for (auto& job : line) {
            if (job->call.input.principal != user) continue;
            const auto n = job->emitted.load(std::memory_order_acquire);
            const auto now = Clock::now();
            Json row{{"id", job->call.input.id}, {"elapsed_ms", ms(now - job->received)},
                     {"status", job->cancelled ? "cancelling" : job->handoff ? "queued" :
                                job == paused ? "paused" : job->waiting_kv ? "waiting_kv" :
                                job->started ? "running" : "queued"},
                     {"input_tokens", job->input}, {"cached_tokens", job->cached},
                     {"prefilled_tokens", job->cursor - job->cached}, {"output_tokens", n},
                     {"max_tokens", job->call.input.max_tokens}, {"first_at_ms", nullptr}, {"decode_tps", nullptr}};
            if (n) row["first_at_ms"] = ms(job->first - origin);
            if (n > 1 && now > job->first) row["decode_tps"] = 1000. * (n - 1) / ms(now - job->first);
            jobs.push_back(std::move(row));
        }
        auto& account = accounts[user];
        return {{"requests", jobs}, {"recent", account.recent}, {"observations", account.observations.report()},
                {"token_sequence", account.sequence.load()}, {"at_ms", ms(Clock::now() - origin)}};
    }
};

// Discovery clients import max_tokens as the default completion budget.
// A larger explicit request is still valid whenever it fits with the input.
Json describe(const Options& options) {
    const bool vision = !options.vision_reader.empty();
    const auto f = options.features;
    const auto runtime = options.active_features ? options.active_features() : options.runtime;
    Json formats = Json::array({"text","json_object","json_array","json_schema"});
    Json efforts = f.graded_reasoning ? Json(levels) : Json::array({"off","high"});
    Json aliases{{"none","off"},{"medium","high"}};
    if (f.graded_reasoning) aliases["max"]="xhigh";
    return {{"id", options.model}, {"object", "model"}, {"owned_by", "local"},
            {"reasoning_efforts", efforts}, {"default_effort", levels.at(static_cast<int>(options.effort))},
            {"effort_aliases", aliases},
            {"parallel", capacity(options)}, {"context_length", options.context},
            {"flash_duet", bool(options.duet)}, {"duet_short_limit", options.duet ? 128 : 0},
            {"flash_duet_peer_tokens", runtime.flash_duet_peer_tokens},
            {"flash_duet_peer_prompt", runtime.flash_duet_peer_prompt},
            {"flash_duet_streaming_lead", bool(options.duet)},
            {"model_id", f.id}, {"response_formats", formats},
            {"json_with_reasoning", true},
            {"response_storage", "memory"}, {"previous_response_id", true},
            {"max_chat_choices", 8}, {"strict_function_arguments", f.tools},
            {"mtp_max", runtime.mtp}, {"lookup_max", runtime.lookup},
            {"adaptive_mtp", runtime.adaptive_mtp}, {"mtp_cost", runtime.mtp_cost},
            {"project_draft", options.project_draft},
            {"http_keep_alive", options.http_keep_alive},
            {"flash_checkpoint_limit", options.runtime.flash_checkpoint_bytes},
            {"flash_checkpoint_bytes", runtime.flash_checkpoint_bytes},
            {"flash_checkpoint_full_bytes", runtime.flash_checkpoint_full_bytes},
            {"flash_checkpoint_tokens", runtime.flash_checkpoint_tokens},
            {"kv_pool_tokens", options.kv_pool_tokens},
            {"matmul", options.cpu_int8 ? std::string_view("cpu-int8") : matmul_name(options.matmul)},
            {"cpu_int8", options.cpu_int8},
            {"codec_policy", codec_policy_name(options.codec_policy)},
            {"max_tokens", options.max_tokens},
            {"batch_decode", runtime.batch_decode}, {"batch_verify", runtime.batch_verify}, {"vision", vision},
            {"max_images", vision ? std::min(qwen::max_images, int(options.image_tokens / 4)) : 0},
            {"max_image_tokens", vision ? options.image_tokens : 0},
            {"tools", f.tools}, {"parallel_tool_calls", f.tools}, {"preserve_thinking", f.preserve_thinking}};
}

const Error internal{500, "inference_error", "Generation failed."};

struct Service {
    const Options& options;
    Generate generate;
    std::stop_token stop;
    Queue queue;
    ResponseStore records;

    Completion infer(const Ticket& owner, const Callbacks& cb, const auto& finish) {
        if (cb.cancelled()) return {};
        if (options.run_replica) return options.run_replica(owner->call.input, cb, owner->replica);
        // A regular HTTP response is sent only after this handler returns.
        // Only an SSE owner can finish early while still driving its peer.
        if (options.duet && owner->call.stream && duet_text(owner->call))
            return run_duet(options, stop, queue, owner, cb, finish);
        return generate(owner->call.input, cb);
    }

    // Non-streaming and streaming use the same admission and completion path.
    // The chunk provider is synchronous: a slow reader applies backpressure.
    bool execute(Ticket job, const std::function<bool()>& disconnected,
                 Out* response, httplib::DataSink* sink) {
        for (;;) {
            Ticket next;
            const bool ok = execute_one(job, disconnected, response, sink, next);
            if (!next) return ok;
            job = std::move(next);
        }
    }

    bool execute_one(const Ticket& job, const std::function<bool()>& disconnected,
                     Out* response, httplib::DataSink* sink, Ticket& next) {
        auto last_write = Clock::now();
        bool writable = true;
        Output::Write send;
        if (sink) send = [&](std::string_view bytes) {
            last_write = Clock::now();
            try { return writable = writable && sink->write(bytes.data(), bytes.size()); }
            catch (...) { return writable = false; }
        };
        std::optional<Output> output(std::in_place, job->call, options.model, send);
        qwen::Callbacks cb;
        cb.discard_flash_prefix = &job->discard_flash_prefix;
        cb.project_draft = job->call.project.get();
        cb.flash_duet_window = options.duet && duet_text(job->call);
        cb.on_prefill = [&](size_t total, size_t reused, size_t done) { queue.progress(*job, total, reused, done); };
        cb.on_kv_wait = [&](bool waiting) { job->waiting_kv = waiting; };
        Json visible_ms = nullptr;
        std::exception_ptr output_error;
        cb.cancelled = [&] {
            try {
                if (stop.stop_requested() || job->cancelled || output_error || !writable || disconnected()) return true;
                return sink && Clock::now() - last_write >= 10s && !send(": keep-alive\n\n");
            } catch (...) {
                output_error = std::current_exception();
                return true;
            }
        };
        Ticket selected;
        if (options.parallel == 1) {
            // Selection is local until the engine commits its checkpoint.
            // A cancelled or failed save leaves the queue untouched.
            auto offer = [&](unsigned committed, bool decode = false) {
                if (selected || stop.stop_requested()) return false;
                selected = queue.short_waiter(*job, committed, decode);
                return bool(selected);
            };
            cb.should_pause = [offer](unsigned pos) { return pos && offer(pos); };
            // Early in the first tile no input token has committed yet.
            cb.should_pause_layer = [offer](unsigned, unsigned) { return offer(0); };
            cb.flash_prefill_pauses = 2; // A tool call and its return.
            cb.should_pause_decode = [offer, &job, turn = 0u](unsigned emitted) mutable {
                const auto written = emitted - turn;
                const bool fresh = job->short_arrived.load(std::memory_order_relaxed);
                // Keep two tokens of progress between new visitors and avoid
                // extra saves in the final quantum of the output budget.
                if (written % 8 && (!fresh || written < 2 || emitted + 8 > job->call.input.max_tokens))
                    return false;
                if (fresh) job->short_arrived.store(false, std::memory_order_relaxed);
                if (!offer(0, true)) return false;
                turn = emitted; // Subsequent exchanges get a full eight tokens.
                return true;
            };
            cb.yield = [&] { queue.lend(job, std::exchange(selected, {}), cb.cancelled); };
        }
        cb.emit = [&](std::string_view bytes) {
            queue.emitted(*job);
            if (job->cancelled || stop.stop_requested() || output_error || !writable) return;
            // Let the runtime reach its own cancellation boundary and return
            // actual token counts even on malformed output.
            try { output->token(bytes); }
            catch (...) { output_error = std::current_exception(); }
            if (visible_ms.is_null() && output->visible()) visible_ms = ms(Clock::now() - job->received);
        };
        auto finish = [&](Completion result, std::optional<Error> error = {}) {
            if (!output) return false;
            auto attempt = [&](auto&& action) {
                if (error) return;
                try { action(); }
                catch (const Error& e) { error = e; }
                catch (...) { error = internal; }
            };
            attempt([&] {
                if (output_error) std::rethrow_exception(output_error);
                if (cb.cancelled()) result.reason = "cancelled";
                if (result.reason != "stop" && result.reason != "length" && result.reason != "cancelled") throw internal;
                output->validate(result);
            });
            if (error) result.reason = error->status == 409 ? "cancelled" : "error";
            // Release serializes cancellation with the ledger. Use its final
            // reason on the wire even if the generator failed after a 202.
            // The scope holds at most one non-runnable admission across
            // the terminal write of a nonfinal choice. It also releases the
            // reservation on a failed write, cancellation, or exception.
            struct Reservation {
                Queue& queue;
                const Ticket& job;
                bool pending;
                bool close() {
                    if (!std::exchange(pending, false)) return false;
                    return queue.abandon_choice(job);
                }
                ~Reservation() { close(); }
            } reservation{queue, job, job->call.more()};
            const auto n = queue.release(job, result, output->reasoning_tokens(), visible_ms, reservation.pending);
            const bool committed = result.reason == "stop" || result.reason == "length";
            if (result.reason == "cancelled") error.reset();
            attempt([&] {
                auto body = output->finish(result, n, &records);
                if (job->call.more() && writable) {
                    if (cb.cancelled()) throw Error{409, "cancelled", "Request cancelled."};
                    next = queue.continue_choice(job);
                    reservation.pending = false;
                } else if (response) reply(*response, body);
            });
            if (reservation.close()) error = Error{409, "cancelled", "Request cancelled."};
            if (error) {
                if (response) reject(*response, *error);
                else if (writable) output->fail(*error);
            }
            output.reset();
            if (job->peer) job->call.input.messages.clear();
            if (sink && writable && !next) {
                try { sink->done(); }
                catch (...) { writable = false; }
            }
            return committed;
        };
        try {
            Completion result;
            output->start();
            const bool admitted = queue.acquire(job, cb.cancelled);
            if (admitted && job->peer) result = job->peer->receive(cb, job->cancelled);
            else if (admitted && !cb.cancelled()) {
                auto& call = job->call;
                if (!call.images.empty()) {
                    const auto start = Clock::now();
                    std::vector<std::string_view> urls;
                    for (auto& picture : call.images) urls.push_back(picture.url);
                    auto images = qwen::encode_images(options.vision_reader, options.mmproj, urls,
                                                       options.image_tokens, cb.cancelled);
                    queue.projected();
                    if (images.empty()) job->cancelled = true;
                    for (std::size_t i = 0; i < images.size(); ++i) {
                        auto& picture = call.images[i];
                        auto& user = call.input.messages.at(picture.message);
                        job->image_tokens += images[i]->rows.size() / 2048;
                        user.images.push_back({picture.offset, std::move(images[i])});
                        std::string{}.swap(picture.url);
                    }
                    job->image_ms = ms(Clock::now() - start);
                }
                result = infer(job, cb, finish);
            }
            if (output) finish(std::move(result));
        } catch (const Error& e) {
            finish({}, e);
        } catch (const qwen::detail::StreamUnavailable& e) {
            finish({}, Error{503, "runtime_unavailable", e.what()});
        } catch (const qwen::ContextOverflow& e) {
            finish({}, Error{400, "context_length_exceeded", e.what()});
        } catch (const std::invalid_argument& e) {
            finish({}, Error{400, "invalid_request", e.what()});
        } catch (...) {
            finish({}, internal);
        }
        return writable;
    }

    void post(Api api, const In& req, Out& out, bool count = false) try {
        const auto body = Clock::now();
        auto type = req.get_header_value("Content-Type");
        if (type.substr(0, type.find(';')) != "application/json")
            throw Error{415, "invalid_content_type", "Send application/json."};
        std::shared_ptr<draft::ProjectDraft> project;
        if (req.has_header(project_header)) {
            if (!options.project_draft || api != Api::chat || count)
                invalid("Project drafts are unavailable on this endpoint.");
            project = queue.open_project(principal(out), project_id(req));
        }
        auto call = parse(api, req.body, options, std::move(project), &records, principal(out));
        call.input.principal = principal(out);
        if (count) {
            if (!call.images.empty())
                throw Error{400, "invalid_request", "Input counting supports text and tools only."};
            size_t n;
            try { n = queue.count(options, call.input); }
            catch (const std::invalid_argument& e) { throw Error{400, "invalid_request", e.what()}; }
            return reply(out, {{"object", "response.input_tokens"}, {"input_tokens", n},
                               {"remaining_tokens", n < options.context ? options.context - n : 0}});
        }
        auto job = queue.admit(std::move(call), {*out.user_data.get<Clock::time_point>("headers"), body, Clock::now()});
        out.set_header("X-Request-Id", job->call.input.id);
        if (!job->call.stream) {
            execute(job, req.is_connection_closed, &out, nullptr);
            return;
        }
        out.set_chunked_content_provider("text/event-stream",
            [this, job, closed = req.is_connection_closed](std::size_t, httplib::DataSink& sink) {
                return execute(job, closed, nullptr, &sink);
            },
            [this, job](bool success) {
                // A client can drop the socket before the provider is called.
                if (!success) {
                    qwen::Completion result;
                    result.reason = "cancelled";
                    queue.release(job, result, 0, nullptr);
                }
            });
    } catch (const Error& e) {
        reject(out, e);
    }
};
}

#ifdef AE_HTTP_QUEUE_TEST
namespace detail {
// Exercise the exact interleaving without socket timing or test hooks in
// the runtime: a successful first turn has released GPU work, but its
// terminal output has not yet finished and the next turn is not runnable.
void test_choice_handoff() {
    auto require = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };
    Options options;
    Queue queue(options);
    Call call{Api::chat, {}};
    call.choices = std::make_shared<Choices>();
    call.choices->count = 2;
    const auto now = Clock::now();
    auto first = queue.admit(std::move(call), {now, now, now});
    require(queue.acquire(first, [] { return false; }), "first choice admission");
    Completion result;
    result.reason = "stop";
    result.generated.push_back(1);
    queue.release(first, result, 0, nullptr, true);
    require(queue.health()["active"] == 0 && queue.health()["queued"] == 1,
            "handoff lost its logical admission");
    const auto& id = first->call.choices->id;
    require(!queue.cancel(id, "guest") && queue.cancel(id, "local"), "handoff lost owner cancellation");
    bool cancelled = false;
    try { queue.continue_choice(first); }
    catch (const Error& e) { cancelled = e.status == 409 && e.code == "cancelled"; }
    require(cancelled && queue.abandon_choice(first), "cancelled handoff started another turn");
    result.reason = "cancelled"; // A subsequent transport cleanup is idempotent.
    queue.release(first, result, 0, nullptr);
    const auto total = queue.stats("local");
    require(queue.health()["queued"] == 0 && !queue.cancel(id, "local") &&
            total["completed"] == 1 && total["cancelled"] == 0 && total["output_tokens"] == 1,
            "handoff cleanup leaked a reservation or accounted the same turn twice");
}
} // namespace detail
#endif

void read_clients(Options& options, std::string_view json) {
    // Parser messages can contain the input. Never print credential material.
    try {
        auto data = detail::read_json(json);
        if (data.is_object() && data.size() <= 64) {
            options.clients = data.get<decltype(options.clients)>();
            return;
        }
    } catch (const detail::Error&) {
    } catch (const detail::Json::exception&) {
    }
    throw std::invalid_argument("AE_CLIENT_KEYS must be a JSON object with up to 64 named credentials.");
}

void validate(const Options& options) {
    std::unordered_set<std::string_view> unique{options.key, options.control_key};
    for (const auto& [name, token] : options.clients) {
        if (name.empty() || name == "local" || name.size() > 64 ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") != name.npos)
            throw std::invalid_argument("Expected a unique client ID using letters, digits, dots, dashes or underscores.");
        if (token.empty() || !unique.insert(token).second)
            throw std::invalid_argument("Each client requires a distinct, nonempty key.");
    }
    if (!options.control_key.empty() && (!options.set_loaded || options.control_key == options.key))
        throw std::invalid_argument("Model management requires a separate control key and a loader.");
    if (options.model.empty() || options.port < 0 || options.port > 65535)
        throw std::invalid_argument("Expected a nonempty model name and a local port in 0..65535.");
    const bool vision = !options.vision_reader.empty() || !options.mmproj.empty();
    if (vision && !options.features.vision) throw std::invalid_argument("This model supports text only.");
    if (!options.features.graded_reasoning && options.effort != qwen::Effort::off &&
        options.effort != qwen::Effort::high) throw std::invalid_argument("This model supports reasoning off or high.");
    if (vision && (!std::filesystem::is_regular_file(options.vision_reader) ||
                   !std::filesystem::is_regular_file(options.mmproj) ||
                   options.image_tokens < 4 || options.image_tokens > 4096))
        throw std::invalid_argument("Vision needs a local reader, a projector and 4..4096 image tokens.");
#ifndef _WIN32
    if (vision) throw std::invalid_argument("Vision reader integration currently requires Windows.");
#endif
    if (options.cpu_int8 && (options.features.id!="qwen3.8-flash-next-q8g" ||
        options.matmul!=MatmulMode::strict || options.parallel!=1 || options.duet || options.run_replica))
        throw std::invalid_argument("CPU INT8 requires a single CPU-only Flash Next runtime.");
    if (options.project_draft && (options.features.id != "qwen4-35b-a3b" || options.parallel != 1 ||
        options.matmul != MatmulMode::strict || options.duet || options.run_replica ||
        !options.runtime.mtp || !options.runtime.lookup))
        throw std::invalid_argument("Project drafts require single-lane strict Qwen4 with MTP and lookup.");
    if (options.parallel < 1 || options.parallel > 8)
        throw std::invalid_argument("Expected parallel in 1..8.");
}

void serve(const Options& options, Generate generate, std::stop_token stop) {
    validate(options);
    if (!generate || options.key.empty())
        throw std::invalid_argument("Expected a nonempty API key and a runtime.");
    if (options.duet && options.parallel != 1)
        throw std::invalid_argument("Flash duet requires a single submitter.");
    Service service{options, std::move(generate), stop, Queue(options)};
    Http http;
    // Leave room for a serial client's idle socket alongside the control worker.
    const auto workers = capacity(options) + 3 + unsigned(options.http_keep_alive);
    http.new_task_queue = [workers] { return new httplib::ThreadPool(workers, workers, 12); };
    http.set_tcp_nodelay(true).set_keep_alive_max_count(options.http_keep_alive ? 16 : 1);
    if (options.http_keep_alive) http.set_keep_alive_timeout(1);
    http.set_payload_max_length(4 << 20).set_read_timeout(10).set_write_timeout(5);
    http.set_default_headers({{"Cache-Control", "no-store"}, {"X-Content-Type-Options", "nosniff"}});
    http.set_pre_routing_handler([&](const In& req, Out& out) {
        const bool admin = req.path.starts_with("/v1/admin/");
        const auto host = req.get_header_value("Host");
        const auto port = ":" + std::to_string(req.local_port);
        if ((host != "127.0.0.1" + port && host != "localhost" + port &&
             host != "127.0.0.1" && host != "localhost") ||
            (req.has_header("Origin") && req.get_header_value("Origin") != "http://" + host))
            reject(out, {403, "local_only", "Loopback clients only."});
        else if (admin && options.control_key.empty())
            reject(out, {404, "not_found", "Management is disabled."});
        else if (req.has_header("Range"))
            reject(out, {400, "invalid_request", "Range requests are unsupported."});
        else {
            if (req.path == "/health") return Http::HandlerResponse::Unhandled;
            if (admin) {
                if (authorized(req, options.control_key)) return Http::HandlerResponse::Unhandled;
            } else {
                std::string name;
                if (authorized(req, options.key)) name = "local";
                for (const auto& [user, token] : options.clients)
                    if (authorized(req, token)) name = user;
                if (!name.empty()) {
                    out.user_data.set("principal", std::move(name));
                    // Pre-routing runs after headers and before the library reads the body.
                    out.user_data.set("headers", Clock::now());
                    return Http::HandlerResponse::Unhandled;
                }
            }
            reject(out, {401, "invalid_api_key", "A valid bearer key is required."});
        }
        return Http::HandlerResponse::Handled;
    });
    http.set_exception_handler([](const In&, Out& out, std::exception_ptr) { reject(out, internal); });
    http.set_error_handler([](const In&, Out& out) {
        if (out.body.empty()) reject(out, {out.status, "http_error", httplib::status_message(out.status)});
    });
    http.Get("/health", [&](const In&, Out& out) { reply(out, service.queue.health()); });
    if (!options.control_key.empty()) {
        http.Get("/v1/admin/stats", [&](const In&, Out& out) { reply(out, service.queue.stats({})); });
        http.Post(R"(/v1/admin/(drain|resume|load|unload|try-unload))", [&](const In& req, Out& out) {
            try { reply(out, service.queue.control(req.matches[1].str(), options)); }
            catch (const Error& error) { reject(out, error); }
        });
    }
    http.Get("/v1/models", [&](const In&, Out& out) {
        reply(out, {{"object", "list"}, {"data", Json::array({describe(options)})}});
    });
    http.Get(R"(/v1/models/(.+))", [&](const In& req, Out& out) {
        if (req.matches[1].str() == options.model) reply(out, describe(options));
        else reject(out, {404, "model_not_found", "Unknown model."});
    });
    http.Get("/v1/stats", [&](const In&, Out& out) { reply(out, service.queue.stats(principal(out))); });
    http.Get("/v1/requests", [&](const In&, Out& out) { reply(out, service.queue.requests(principal(out))); });
    constexpr auto stored = R"(/v1/responses/(resp_[A-Za-z0-9_-]+))";
    http.Get(stored, [&](const In& req, Out& out) {
        try {
            auto entry = service.records.get(principal(out), req.matches[1].str());
            out.set_content(entry->response, "application/json; charset=utf-8");
        } catch (const Error& e) { reject(out, e); }
    });
    http.Delete(stored, [&](const In& req, Out& out) {
        try {
            auto id = req.matches[1].str();
            service.records.erase(principal(out), id);
            reply(out, {{"id", id}, {"object", "response.deleted"}, {"deleted", true}});
        } catch (const Error& e) { reject(out, e); }
    });
    http.Post(R"(/v1/(requests|responses)/([A-Za-z0-9_-]+)/cancel)", [&](const In& req, Out& out) {
        auto id = req.matches[2].str();
        if (service.queue.cancel(id, principal(out))) reply(out, {{"id", id}, {"status", "cancelling"}}, 202);
        else reject(out, {404, "not_running", "No active or queued request with this ID."});
    });
    if (options.project_draft) {
        http.Post("/v1/project-draft/clear", [&](const In& req, Out& out) {
            try {
                service.queue.clear_project(principal(out), project_id(req));
                reply(out, {{"status", "cleared"}});
            } catch (const Error& error) { reject(out, error); }
        });
    }
    http.Post("/v1/chat/completions", [&](const In& req, Out& out) { service.post(Api::chat, req, out); });
    http.Post("/v1/responses", [&](const In& req, Out& out) { service.post(Api::responses, req, out); });
    if (options.count_input) {
        http.Post("/v1/responses/input_tokens", [&](const In& req, Out& out) { service.post(Api::responses, req, out, true); });
        http.Post("/v1/chat/completions/input_tokens", [&](const In& req, Out& out) { service.post(Api::chat, req, out, true); });
    }

    constexpr auto local = "127.0.0.1";
    int port = options.port;
    if (!port) port = http.bind_to_any_port(local);
    else if (!http.bind_to_port(local, port)) port = -1;
    if (port < 1) throw std::runtime_error("Cannot bind local HTTP port.");
    if (options.on_ready) http.set_start_handler([&] { options.on_ready(port); });
    std::stop_callback shutdown(stop, [&] { http.stop(); });
    if (!http.listen_after_bind() && !stop.stop_requested()) throw std::runtime_error("HTTP listener failed.");
}

} // namespace ae::server
