#pragma once

#include "protocol.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <utility>

namespace ae::server::detail {
// The second lane counts as a live request, never as a second submitter.
inline unsigned capacity(const Options& options) {
    if (options.duet) return 2;
    return options.parallel;
}

// Only the owning HTTP worker may touch its socket or Output. Keep at
// most one undelivered token here so slow readers still exert backpressure.
class PeerStream {
    std::mutex mutex;
    std::condition_variable change;
    std::optional<std::string> token;
    std::optional<Completion> result;
    std::optional<bool> committed;
public:
    void emit(std::string_view text, const std::atomic<bool>& cancelled) {
        std::unique_lock lock(mutex);
        while (token && !cancelled && !committed) change.wait_for(lock, std::chrono::milliseconds(50));
        if (cancelled || committed) return;
        token.emplace(text);
        change.notify_one();
    }

    bool finish(Completion value) {
        std::unique_lock lock(mutex);
        if (!result) result.emplace(std::move(value));
        change.notify_one();
        change.wait(lock, [&] { return committed.has_value(); });
        return *committed;
    }

    // The queue serializes this decision with explicit cancellation.
    void settle(bool success) {
        std::lock_guard lock(mutex);
        committed = success;
        change.notify_one();
    }

    Completion receive(const Callbacks& cb, std::atomic<bool>& cancelled) {
        for (;;) {
            if (cb.cancelled()) cancelled = true;
            std::unique_lock lock(mutex);
            change.wait_for(lock, std::chrono::milliseconds(50), [&] { return token || result; });
            if (token) {
                auto text = std::move(*token);
                token.reset();
                change.notify_one();
                lock.unlock();
                cb.emit(text);
            } else if (result) {
                return std::move(*result);
            }
        }
    }
};

inline bool duet_text(const Call& call) {
    const auto& input = call.input;
    if (call.choices || !call.images.empty() || input.max_tokens <= 1 || !input.tools.empty() ||
        input.sampling.format != OutputFormat::text || input.messages.empty() ||
        input.messages.back().role != "user") return false;
    return std::all_of(input.messages.begin(), input.messages.end(), [](const auto& m) {
        return m.images.empty() && m.tool_calls.empty() && m.role != "tool";
    });
}

template<class Queue, class Ticket, class Finish>
Completion run_duet(const Options& options, std::stop_token stop, Queue& queue,
                    const Ticket& owner, const Callbacks& cb, const Finish& finish) {
    // A single submitter can serve several successive guests. Keep the
    // runtime pinned across empty intervals and through its final restore.
    struct Submission {
        Queue& queue;
        bool active = false;
        ~Submission() { if (active) queue.submitted(); }
    } submission{queue};
    std::weak_ptr<typename Ticket::element_type> candidate;
    Ticket guest, visitor;
    bool owner_done = false;
    Duet dispatch;
    dispatch.partner = [&]() -> std::optional<ae::Request> {
        if (guest || owner_done) return {};
        // A declined prompt stays in FIFO order. Remember its identity
        // without retaining the request after its writer leaves.
        auto waiting = queue.partner(owner);
        if (!waiting || waiting == candidate.lock()) return {};
        candidate = waiting;
        return waiting->call.input.native();
    };
    auto& b = dispatch.peer;
    b.emit = [&](std::string_view text) { guest->peer->emit(text, guest->cancelled); };
    b.on_prefill = [&](size_t n, size_t reused, size_t pos) { queue.progress(*guest, n, reused, pos); };
    b.cancelled = [&] { return stop.stop_requested() || guest->cancelled; };
    dispatch.claim = [&] {
        auto waiting = candidate.lock();
        if (!waiting || guest || owner_done || cb.cancelled() ||
            !queue.claim(owner, waiting, !submission.active)) return false;
        submission.active = true;
        guest = std::move(waiting);
        return true;
    };
    dispatch.short_rows = [&](unsigned lane) {
        visitor = queue.short_waiter(lane ? *guest : *owner, 0, true);
        if (!visitor || !options.count_input) return 0u;
        const auto& input = visitor->call.input;
        if (input.sampling.format != OutputFormat::text ||
            (input.sampling.temperature && input.sampling.top_k != 1)) return 0u;
        try {
            const auto rows = options.count_input(input);
            return rows + input.max_tokens <= options.context ? unsigned(rows) : 0u;
        } catch (const std::invalid_argument&) { return 0u; }
    };
    dispatch.lend = [&](unsigned lane) {
        queue.lend(lane ? guest : owner, std::exchange(visitor, {}), lane ? b.cancelled : cb.cancelled);
    };
    dispatch.finish = [&](unsigned lane, Completion value) {
        if (lane) {
            const bool committed = guest->peer->finish(std::move(value));
            guest.reset();
            return committed;
        }
        owner_done = true;
        const bool committed = finish(std::move(value));
        owner->call.input.messages.clear();
        return committed;
    };
    try {
        return options.duet(owner->call.input, cb, dispatch);
    } catch (...) {
        if (!submission.active) throw;
        // A declined or cancelled candidate has no attached writer.
        if (guest) guest->peer->finish({});
        throw Error{500, "inference_error", "Generation failed."};
    }
}
} // namespace ae::server::detail
