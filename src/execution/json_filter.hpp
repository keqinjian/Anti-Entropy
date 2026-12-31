#pragma once

#include "execution/json_constraint.hpp"
#include "execution/qwen.hpp"

namespace ae::qwen {

// One state machine per request. Draft IDs never advance the grammar.
// Models sharing the text tokenizer also share the reasoning boundary.
class JsonFilter final : public TokenFilter {
    const Tokenizer& tokenizer_;
    JsonConstraint state_;
    bool enabled_,thinking_;
public:
    JsonFilter(const Tokenizer& tokenizer,const Request& r)
        : tokenizer_(tokenizer),state_(r.sampling.format),
          enabled_(r.sampling.format!=OutputFormat::text),thinking_(r.effort!=Effort::off) {
        if (enabled_ && !r.tools.empty()) throw std::invalid_argument("JSON output requires no tools");
    }
    TokenFilter* active() { return enabled_ ? this : nullptr; }

    bool allows(int id) const override {
        if (thinking_) return !tokenizer_.is_stop(id);
        if (state_.complete()) return tokenizer_.is_stop(id);
        const auto bytes=tokenizer_.text_bytes(id);
        return !bytes.empty() && state_.accepts(bytes);
    }
    void commit(int id) override {
        if (thinking_) {
            thinking_=!tokenizer_.ends_thinking(id);
            return;
        }
        if (!tokenizer_.is_stop(id) && !state_.push(tokenizer_.text_bytes(id)))
            throw std::logic_error("sampler committed an invalid JSON token");
    }
};

} // namespace ae::qwen
