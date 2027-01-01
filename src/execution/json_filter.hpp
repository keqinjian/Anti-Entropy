#pragma once

#include "execution/json_schema.hpp"
#include "execution/qwen.hpp"

namespace ae::qwen {

// One state machine per request. Draft IDs never advance the grammar.
// Models sharing the text tokenizer also share the reasoning boundary.
class JsonFilter final : public TokenFilter {
    const Tokenizer& tokenizer_;
    JsonConstraint state_;
    std::unique_ptr<JsonSchemaConstraint> schema_;
    bool enabled_,thinking_;
public:
    JsonFilter(const Tokenizer& tokenizer,const Request& r)
        : tokenizer_(tokenizer),state_(r.sampling.format),
          enabled_(r.sampling.format!=OutputFormat::text),thinking_(r.effort!=Effort::off) {
        if (enabled_ && !r.tools.empty()) throw std::invalid_argument("JSON output requires no tools");
        if (r.json_schema) schema_ = std::make_unique<JsonSchemaConstraint>(*r.json_schema);
    }
    TokenFilter* active() { return enabled_ ? this : nullptr; }

    bool allows(int id) const override {
        if (thinking_) return !tokenizer_.is_stop(id);
        if (schema_ ? schema_->complete() : state_.complete()) return tokenizer_.is_stop(id);
        const auto bytes=tokenizer_.text_bytes(id);
        return !bytes.empty() && (schema_ ? schema_->accepts(bytes) : state_.accepts(bytes));
    }
    void commit(int id) override {
        if (thinking_) {
            thinking_=!tokenizer_.ends_thinking(id);
            return;
        }
        if (tokenizer_.is_stop(id)) return;
        const auto bytes=tokenizer_.text_bytes(id);
        if (!(schema_ ? schema_->push(bytes) : state_.push(bytes)))
            throw std::logic_error("sampler committed an invalid JSON token");
    }
};

} // namespace ae::qwen
