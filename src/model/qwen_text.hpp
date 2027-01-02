#pragma once

#include "container.hpp"
#include "vision_grid.hpp"

#include <array>
#include <memory>
#include <string_view>

namespace ae::qwen {

// Each history ends at the current token. Earlier tokens than the last three
// need not be retained by callers.
class PleIndex {
public:
    explicit PleIndex(const Container& model);
    PleIndex(int boundary, std::array<std::uint64_t, 3> factors,
             std::array<int, 16> bases, std::array<int, 16> sizes, int rows);
    std::array<int, 16> ple_rows(std::span<const int> history) const;

private:
    void validate(int rows) const;
    std::array<std::uint64_t, 3> factors_;
    std::array<int, 16> bases_, sizes_;
    int boundary_;
};

enum class Effort { off, low, high, xhigh };
inline constexpr std::array effort_names{"off", "low", "high", "xhigh"};
constexpr const char* effort_name(Effort value) { return effort_names.at(static_cast<unsigned>(value)); }
Effort parse_effort(std::string_view name);

struct ToolCall {
    std::string id, name;
    // Values are unquoted for strings, canonical JSON for other types.
    std::vector<std::pair<std::string, std::string>> arguments;
};

struct Image {
    int nx, ny;
    std::vector<float> rows;
};

struct Picture {
    std::size_t offset; // Byte offset in UTF-8 content, before tokenization.
    std::shared_ptr<const Image> image;
};

struct Message {
    std::string role, content, reasoning;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
    std::vector<Picture> images;
};

struct ImageView {
    int start = -1, nx = 0, ny = 0; // Physical cell of the first image pad.
    std::span<const float> rows;
};
std::vector<ImageView> find_images(std::span<const Message> messages, std::span<const int> ids);

// Return a non-owning view in model order. Each contiguous run of results
// follows its originating assistant's call order, even after parallel calls.
std::vector<const Message*> ordered_history(std::span<const Message> messages);

class Tokenizer {
public:
    explicit Tokenizer(const Container& model);
    Tokenizer(std::string_view pre, std::vector<std::string> pieces,
              std::vector<std::string> types, std::vector<std::string> pairs);
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    Tokenizer(Tokenizer&&) noexcept = default;
    Tokenizer& operator=(Tokenizer&&) noexcept = default;

    // Literal UTF-8 input. Only the chat formatter inserts control tokens.
    std::vector<int> encode(std::string_view text) const;
    // Returns text tokens as the next chat template would encode them.
    // An empty result excludes tool calls, controls and incomplete UTF-8.
    std::vector<int> assistant_text(std::span<const int> generated) const;
    std::vector<int> chat(std::span<const Message> messages, Effort effort,
                          std::span<const std::string> tools = {}, bool preserve_thinking = false) const;
    std::vector<int> chat(std::string_view prompt, Effort effort) const;
    std::vector<int> chat(std::string_view prompt, bool thinking = false) const {
        return chat(prompt, thinking ? Effort::high : Effort::off);
    }

    // A token may contain part of a UTF-8 sequence. Concatenate before display.
    std::string decode(int token) const;
    // A borrowed byte view for token constraints. Template controls are never text.
    std::string_view text_bytes(int token) const {
        return text_.at(token) ? std::string_view(pieces_[token]) : std::string_view{};
    }
    bool ends_thinking(int token) const { return token==end_think_; }
    bool is_stop(int token) const;
    int size() const { return static_cast<int>(pieces_.size()); }

private:
    struct Merge { std::uint64_t key; int rank = -1, token; };
    std::size_t merge_slot(std::uint64_t key) const;

    std::vector<std::string> pieces_;
    std::vector<bool> text_;
    std::unordered_map<std::string_view, int> words_;
    std::vector<Merge> merges_;
    std::array<int, 256> bytes_;
    int end_text_, start_, end_, think_, end_think_, tool_, end_tool_;
};

} // namespace ae::qwen
