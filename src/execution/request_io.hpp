#pragma once
#include "execution/qwen.hpp"
#include <span>

namespace ae::qwen {

// Counting, planning and generation must agree on the form of the input.
inline void validate_input(const Request& r) {
    if (int(!r.messages.empty())+int(!r.prompt.empty())+int(!r.ids.empty())!=1)
        throw std::invalid_argument("supply exactly one prompt, message history or token list");
    if (!r.plain && r.ids.empty()) return;
    if (r.effort!=Effort::off) throw std::invalid_argument("effort only applies to chat");
    if (!r.messages.empty() || !r.tools.empty())
        throw std::invalid_argument("messages and tools require chat input");
}

inline void check_ids(std::span<const int> ids,unsigned vocabulary) {
    for (int id:ids) if (unsigned(id)>=vocabulary) throw std::invalid_argument("invalid token id");
}

// A verified window can contain multiple tokens. Check cancellation before
// each write, and keep the stop token for accounting but off the wire.
struct OutputCursor {
    const Tokenizer& tokenizer;
    Completion& result;
    const Callbacks& callbacks;
    size_t sent=0;

    bool cancelled() const {
        if (result.reason=="cancelled") return true;
        if (!callbacks.cancelled || !callbacks.cancelled()) return false;
        result.reason="cancelled";
        return true;
    }

    bool flush(unsigned limit) {
        while (sent<result.generated.size()) {
            if (cancelled()) {
                result.generated.resize(sent);
                return false;
            }
            int id=result.generated[sent++];
            if (tokenizer.is_stop(id)) { result.reason="stop"; return false; }
            if (callbacks.emit) callbacks.emit(tokenizer.decode(id));
        }
        // A failed final write can be the only signal of a disconnect.
        // Observe it before either backend publishes reusable history.
        return !cancelled() && sent<limit;
    }
};

} // namespace ae::qwen
