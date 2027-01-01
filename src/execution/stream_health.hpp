#pragma once

#include <atomic>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ae::qwen::detail {

class StreamUnavailable : public std::runtime_error {
public:
    explicit StreamUnavailable(bool restart) : std::runtime_error(restart ?
        "Streamed Qwen runtime failed to drain. Restart the inference process before retrying." :
        "Streamed Qwen runtime is invalid after an execution failure. Unload and reload before retrying.") {}
};

// A streamed plan publishes expert identities before all projection copies
// retire. An execution failure is not a recoverable cache miss. The caller
// must own the scheduler turn here, and check again after any parked turn
// reacquires it. The atomic is a failure latch, not a GPU exclusion lock.
class StreamHealth {
    enum class State : unsigned { healthy, failed, drain_failed };
    static_assert(std::atomic<State>::is_always_lock_free);
    const bool streamed_;
    std::atomic<State> state_{State::healthy};

public:
    explicit StreamHealth(bool streamed) : streamed_(streamed) {}

    void require() const {
        if (!streamed_) return;
        const auto state=state_.load(std::memory_order_acquire);
        if (state==State::drain_failed)
            throw StreamUnavailable(true);
        if (state==State::failed)
            throw StreamUnavailable(false);
    }

    template<class Work,class Drain>
    decltype(auto) execute(Work&& work,Drain&& drain) {
        static_assert(std::is_nothrow_invocable_r_v<bool,Drain&&>);
        require();
        try {
            return std::forward<Work>(work)();
        } catch (...) {
            // Publish failure while still owning the turn, before draining
            // pending copies or allowing another queued request to resume.
            auto expected=State::healthy;
            if (streamed_ && state_.compare_exchange_strong(expected,State::failed,
                                                              std::memory_order_acq_rel)) {
                if (!std::forward<Drain>(drain)())
                    state_.store(State::drain_failed,std::memory_order_release);
            }
            throw;
        }
    }
};

}
