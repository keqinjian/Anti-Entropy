#pragma once
#include "server.hpp"
#include <nlohmann/json.hpp>
#include <optional>
#include <unordered_set>

namespace ae::server::detail {
using Json = nlohmann::json;
enum class Api { chat, responses };

struct Error {
    int status;
    std::string code, message;
};
[[noreturn]] void invalid(std::string message);
void fields(const Json& object, std::initializer_list<std::string_view> allowed);
Json read_json(std::string_view text, std::vector<std::string>* root_keys = nullptr);
Json error_body(const Error& e);
std::string encode(const Json& data);

struct Call {
    Api api;
    Request input;
    bool stream = false, include_usage = false;
    bool parallel = true, require_tool = false;
    Json schemas = Json::object();
    struct Picture { std::size_t message, offset; std::string url; };
    std::vector<Picture> images;
    std::shared_ptr<draft::ProjectDraft> project;
};
Call parse(Api api, std::string_view body, const Options& options,
           std::shared_ptr<draft::ProjectDraft> project = {});
void configure_tools(Call& call, const Json& body);
qwen::ToolCall previous_call(const Json& function, const Json& id);
// Incremental Qwen argument parser. Only a validated </tool_call> closes
// the JSON object, so truncation cannot publish an executable call.
class ToolDecoder {
public:
    std::string name, arguments;
    void push(std::string_view bytes, const Json& schemas);
private:
    enum Stage { function, parameter, value, done } stage = function;
    const Json *schema = nullptr, *property = nullptr;
    std::unordered_set<std::string> keys;
    std::string pending;
    std::size_t scanned = 0;
    bool literal = false, first_line = false;
    bool consume_value(std::string_view& rest);
};

// The engine emits token bytes. SSE must emit complete UTF-8 strings.
class Output {
public:
    using Write = std::function<bool(std::string_view)>;
    Output(const Call& call, const std::string& model, Write send);
    void start();
    void token(std::string_view bytes);
    void validate(qwen::Completion& result) const;
    Json finish(const qwen::Completion& result, std::size_t output_tokens);
    void fail(const Error& error);
    bool visible() const { return functions || (tool && !tool->name.empty()) || !text.empty() || !thoughts.empty(); }
    unsigned reasoning_tokens() const { return reasoning; }

private:
    const Call& call;
    const std::string &id, &model;
    const bool chat, include_usage;
    const std::int64_t created;
    Write send;
    bool thinking, open = true;
    std::optional<ToolDecoder> tool;
    unsigned reasoning = 0, sequence = 0, functions = 0;
    std::string pending, text, thoughts;
    Json calls = Json::array(), items = Json::array();

    void event(std::string_view name, Json data);
    void append(std::string_view chunk);
    void finish_part(bool truncated);
    void emit_tool(std::string_view bytes);
    void finish_function(bool incomplete);
    void delta(Json fields);
    Json chunk(Json choices) const;
    Json response(std::string_view state) const;
};
} // namespace ae::server::detail
