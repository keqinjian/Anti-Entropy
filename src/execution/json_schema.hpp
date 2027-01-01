#pragma once

#include "json_constraint.hpp"
#include <array>
#include <bit>
#include <limits>
#include <string>
#include <vector>

namespace ae {

// Immutable once compiled. Property names and scalar alternatives use canonical
// JSON spelling, so token probes need no unescaping, hashing or allocation.
struct JsonSchema {
    static constexpr unsigned max_depth = 16, max_choices = 64;
    enum Kind { Object, Array, String, Number, Integer, Boolean, Null } kind;
    bool nullable = false;
    std::vector<JsonSchema> children;
    std::vector<std::string> labels;
    std::uint64_t required = 0;
    unsigned minimum = 0, maximum = std::numeric_limits<unsigned>::max();

    std::uint64_t choices() const noexcept {
        return labels.size() == max_choices ? ~std::uint64_t(0) : (std::uint64_t(1) << labels.size()) - 1;
    }
    OutputFormat format() const noexcept {
        return kind == Array ? OutputFormat::json_array : OutputFormat::json_object;
    }
};

// JsonConstraint owns syntax, escapes and UTF-8. Track only the shape of open
// containers and a single unfinished property name or scalar.
class JsonSchemaConstraint {
    struct Frame {
        const JsonSchema* node;
        std::uint64_t used; // Object presence bits or number of array elements.
    };
    JsonConstraint syntax_;
    const JsonSchema* current_;
    std::uint64_t candidates_ = 0;
    std::size_t offset_ = 0;
    std::array<Frame, JsonSchema::max_depth> stack_{};

    bool match(unsigned char c) noexcept {
        if (!candidates_) return true;
        for (auto bits = candidates_; bits; bits &= bits - 1) {
            const auto i = std::countr_zero(bits);
            const auto& word = current_->labels[i];
            if (offset_ == word.size() || static_cast<unsigned char>(word[offset_]) != c)
                candidates_ &= ~(std::uint64_t(1) << i);
        }
        ++offset_;
        return candidates_ != 0;
    }

    bool finish() noexcept {
        if (!candidates_) return true;
        for (auto bits = candidates_; bits; bits &= bits - 1) {
            const auto i = std::countr_zero(bits);
            if (current_->labels[i].size() != offset_) continue;
            if (current_->kind == JsonSchema::Object) {
                stack_[syntax_.depth_ - 1].used |= std::uint64_t(1) << i;
                current_ = &current_->children[i];
            }
            candidates_ = 0;
            return true;
        }
        return false;
    }

    bool step(unsigned char c) noexcept {
        using Lex = JsonConstraint::Lex;
        using Want = JsonConstraint::Want;
        const auto lex = syntax_.lex_;
        const auto want = syntax_.want_;
        const auto depth = syntax_.depth_;
        if (!syntax_.step(c)) return false;
        if (lex != Lex::Space) {
            const bool integer = current_->kind == JsonSchema::Integer;
            if (integer && (c == '.' || c == 'e' || c == 'E')) return false;
            if (syntax_.lex_ != Lex::Space) return match(c);
            // A number ends with a delimiter belonging to the parent.
            if (lex == Lex::Null || (!integer && current_->kind != JsonSchema::Number))
                return match(c) && finish();
            if (!finish()) return false;
        }
        if (c <= ' ' || c == ':') return true;
        if (c == ']' || c == '}' || c == ',') {
            const auto& [node, used] = stack_[depth - 1];
            if (node->kind == JsonSchema::Array)
                return c == ',' ? used < node->maximum : used >= node->minimum;
            return c == ',' ? used != node->choices() : (used & node->required) == node->required;
        }

        offset_ = 0;
        if (depth) {
            auto& [parent, used] = stack_[depth - 1];
            if (parent->kind == JsonSchema::Array) {
                if (used == parent->maximum) return false;
                ++used;
                current_ = &parent->children.front();
            } else if (want == Want::First || want == Want::Key) {
                current_ = parent;
                candidates_ = parent->choices() & ~used;
                return candidates_ && match(c);
            }
        }

        if (c == 'n' && current_->nullable) return true;
        switch (current_->kind) {
        case JsonSchema::Object:
        case JsonSchema::Array:
            if (c != (current_->kind == JsonSchema::Object ? '{' : '[')) return false;
            stack_[depth] = {current_, 0};
            return true;
        case JsonSchema::String: if (c != '"') return false; break;
        case JsonSchema::Boolean: if (c != 't' && c != 'f') return false; break;
        case JsonSchema::Null: if (c != 'n') return false; break;
        case JsonSchema::Integer:
        case JsonSchema::Number: if (c != '-' && !JsonConstraint::digit(c)) return false; break;
        }
        candidates_ = current_->choices();
        return match(c);
    }

    bool consume(std::string_view bytes) noexcept {
        for (unsigned char c : bytes)
            if (!step(c)) return false;
        return true;
    }

public:
    explicit JsonSchemaConstraint(const JsonSchema& root) : syntax_(root.format()), current_(&root) {}
    bool complete() const noexcept { return syntax_.complete(); }
    bool accepts(std::string_view bytes) const noexcept {
        auto next = *this;
        return next.consume(bytes);
    }
    bool push(std::string_view bytes) noexcept {
        auto next = *this;
        if (!next.consume(bytes)) return false;
        *this = next;
        return true;
    }
};

} // namespace ae
