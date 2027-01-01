#pragma once

#include "sampling.hpp"

#include <bitset>
#include <cstdint>
#include <string_view>

namespace ae {

// Incremental recognizer for one UTF-8 JSON object or array. Token boundaries need
// not coincide with JSON lexemes, escapes or even Unicode code points.
class JsonConstraint {
public:
    static constexpr unsigned max_depth = 256; // including the root

    explicit JsonConstraint(OutputFormat format = OutputFormat::json_object)
        : want_(format == OutputFormat::json_array ? Want::Array : Want::Object) {}

    [[nodiscard]] bool complete() const noexcept { return want_ == Want::Done; }

    [[nodiscard]] bool accepts(std::string_view bytes) const noexcept {
        auto next = *this;
        return next.consume(bytes);
    }

    [[nodiscard]] bool push(std::string_view bytes) noexcept {
        auto next = *this;
        if (!next.consume(bytes)) return false;
        *this = next;
        return true;
    }

private:
    friend class JsonSchemaConstraint;

    // A nested container always returns to Separator. Only its kind must
    // be stacked. First permits an empty container, unlike the post-comma state.
    enum class Want : std::uint8_t { Object, Array, First, Key, Colon, Value, Separator, Done };
    enum class Lex : std::uint8_t {
        Space, Text, Utf8, Escape, Hex, LowSlash, LowU, LowHex, True, False, Null,
        Minus, Zero, Integer, Point, Fraction, Exponent, Sign, Power
    };
    std::bitset<max_depth> arrays_;
    std::uint16_t depth_ = 0;
    Want want_;
    Lex lex_ = Lex::Space;
    std::uint8_t left_ = 0, lo_ = 0, hi_ = 0, prefix_ = 0;

    bool open(bool array) noexcept {
        if (depth_ == max_depth) return false;
        arrays_[depth_++] = array;
        want_ = Want::First;
        return true;
    }

    static bool digit(unsigned char c) noexcept { return '0' <= c && c <= '9'; }

    bool syntax(unsigned char c) noexcept {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') return true;
        if (!depth_) {
            if (want_ == Want::Object) return c == '{' && open(false);
            return want_ == Want::Array && c == '[' && open(true);
        }
        if (want_ == Want::First || want_ == Want::Separator) {
            const bool array = arrays_[depth_ - 1];
            if (c == (array ? ']' : '}')) {
                want_ = --depth_ ? Want::Separator : Want::Done;
                return true;
            }
            const bool comma = want_ == Want::Separator;
            want_ = array ? Want::Value : Want::Key;
            if (comma) return c == ',';
        }
        if (want_ == Want::Key) {
            want_ = Want::Colon;
            lex_ = Lex::Text;
            return c == '"';
        }
        if (want_ == Want::Colon) {
            want_ = Want::Value;
            return c == ':';
        }

        want_ = Want::Separator;
        switch (c) {
        case '{': return open(false);
        case '[': return open(true);
        case '"': lex_ = Lex::Text; return true;
        case 't': lex_ = Lex::True;  left_ = 3; return true;
        case 'f': lex_ = Lex::False; left_ = 4; return true;
        case 'n': lex_ = Lex::Null;  left_ = 3; return true;
        case '-': lex_ = Lex::Minus; return true;
        default:
            lex_ = c == '0' ? Lex::Zero : Lex::Integer;
            return digit(c);
        }
    }

    bool text(unsigned char c) noexcept {
        if (c < 0x80) {
            if (c == '"') lex_ = Lex::Space;
            if (c == '\\') lex_ = Lex::Escape;
            return c >= 0x20;
        }
        if (c < 0xc2 || c > 0xf4) return false;
        // Restrict the first continuation byte to exclude overlong encodings,
        // surrogate code points, and values beyond U+10FFFF immediately.
        lo_ = c == 0xe0 ? 0xa0 : c == 0xf0 ? 0x90 : 0x80;
        hi_ = c == 0xed ? 0x9f : c == 0xf4 ? 0x8f : 0xbf;
        left_ = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        lex_ = Lex::Utf8;
        return true;
    }

    bool hex(unsigned char c) noexcept {
        const int lower = c | 32;
        if (!digit(c) && (lower < 'a' || lower > 'f')) return false;
        const auto nibble = digit(c) ? c - '0' : lower - 'a' + 10;
        // The first two nibbles distinguish both surrogate ranges. Reject
        // a dead prefix even if a token ends before the fourth nibble.
        if (left_ == 4) {
            if (lex_ == Lex::LowHex && nibble != 0xd) return false;
            prefix_ = std::uint8_t(nibble);
        } else if (left_ == 3) {
            prefix_ = std::uint8_t((prefix_ << 4) | nibble);
            const bool low = 0xdc <= prefix_ && prefix_ <= 0xdf;
            if (low != (lex_ == Lex::LowHex)) return false;
        }
        if (!--left_)
            lex_ = 0xd8 <= prefix_ && prefix_ <= 0xdb ? Lex::LowSlash : Lex::Text;
        return true;
    }

    bool literal(unsigned char c, std::string_view rest) noexcept {
        if (c != rest[rest.size() - left_]) return false;
        if (!--left_) lex_ = Lex::Space;
        return true;
    }

    bool step(unsigned char c) noexcept {
        switch (lex_) {
        case Lex::Space: return syntax(c);
        case Lex::Text: return text(c);
        case Lex::Utf8:
            if (c < lo_ || c > hi_) return false;
            lo_ = 0x80;
            hi_ = 0xbf;
            if (!--left_) lex_ = Lex::Text;
            return true;
        case Lex::Escape:
            if (c == 'u') { lex_ = Lex::Hex; left_ = 4; return true; }
            lex_ = Lex::Text;
            return std::string_view("\"\\/bfnrt").find(char(c)) != std::string_view::npos;
        case Lex::LowSlash: lex_ = Lex::LowU; return c == '\\';
        case Lex::LowU: lex_ = Lex::LowHex; left_ = 4; return c == 'u';
        case Lex::Hex:
        case Lex::LowHex: return hex(c);
        case Lex::True:  return literal(c, "rue");
        case Lex::False: return literal(c, "alse");
        case Lex::Null:  return literal(c, "ull");
        case Lex::Minus:
            lex_ = c == '0' ? Lex::Zero : Lex::Integer;
            return digit(c);
        case Lex::Integer:
            if (digit(c)) return true;
            [[fallthrough]];
        case Lex::Zero:
            if (c == '.') { lex_ = Lex::Point; return true; }
            break;
        case Lex::Point: lex_ = Lex::Fraction; return digit(c);
        case Lex::Fraction:
            if (digit(c)) return true;
            break;
        case Lex::Exponent:
            if (c == '+' || c == '-') { lex_ = Lex::Sign; return true; }
            [[fallthrough]];
        case Lex::Sign: lex_ = Lex::Power; return digit(c);
        case Lex::Power:
            if (digit(c)) return true;
            lex_ = Lex::Space;
            return syntax(c);
        }
        if (c == 'e' || c == 'E') { lex_ = Lex::Exponent; return true; }
        // The delimiter that ends a number also belongs to the container.
        lex_ = Lex::Space;
        return syntax(c);
    }

    bool consume(std::string_view bytes) noexcept {
        for (unsigned char c : bytes)
            if (!step(c)) return false;
        return true;
    }
};

} // namespace ae
