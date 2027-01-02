#include "protocol.hpp"
#include "response_store.hpp"
#include "execution/json_schema.hpp"

#include <chrono>

namespace ae::server::detail {
namespace {
// Hold only the trailing prefix of a split code point. Invalid complete
// sequences are replaced consistently by the JSON serializer.
std::size_t complete_prefix(std::string_view s) {
    if (s.empty()) return 0;
    auto start = s.size() - 1;
    while (start && (s[start] & 0xc0) == 0x80 && s.size() - start < 4) --start;
    const auto c = static_cast<unsigned char>(s[start]);
    unsigned n = c < 0xc2 || c > 0xf4 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
    return s.size() - start < n ? start : s.size();
}

Json part(std::string_view text) {
    return {{"type", "output_text"}, {"text", text}, {"annotations", Json::array()}};
}

Json usage(const qwen::Completion& result, std::size_t n, unsigned reasoning, bool chat) {
    return {{chat ? "prompt_tokens" : "input_tokens", result.prompt_tokens},
            {chat ? "completion_tokens" : "output_tokens", n},
            {"total_tokens", result.prompt_tokens + n},
            {chat ? "prompt_tokens_details" : "input_tokens_details", {{"cached_tokens", result.cached_tokens}}},
            {chat ? "completion_tokens_details" : "output_tokens_details", {{"reasoning_tokens", reasoning}}}};
}
}

Json error_body(const Error& e) {
    const char* type = e.status == 401 ? "authentication_error" : e.status == 429 ? "rate_limit_error"
                     : e.status >= 500 ? "server_error" : "invalid_request_error";
    return {{"error", {{"message", e.message}, {"type", type}, {"code", e.code}, {"param", nullptr}}}};
}

std::string encode(const Json& data) {
    return data.dump(-1, ' ', false, Json::error_handler_t::replace);
}

Output::Output(const Call& request, const std::string& model_id, Write writer)
    : call(request), id(call.choices ? call.choices->id : call.input.id), model(model_id), chat(call.api == Api::chat),
      include_usage(call.include_usage),
      created(call.index ? call.choices->created : std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())),
      send(std::move(writer)), thinking(call.input.effort != qwen::Effort::off) {
    if (call.choices && !call.index) call.choices->created = created;
}

void Output::event(std::string_view name, Json data) {
    if (!send || !open) return;
    std::string frame;
    if (!chat) {
        data["type"] = name;
        data["sequence_number"] = sequence++;
        frame = "event: " + std::string(name) + "\n";
    }
    frame += "data: " + encode(data) + "\n\n";
    open = send(frame);
}

Json Output::chunk(Json choices) const {
    Json out{{"id", id}, {"object", "chat.completion.chunk"}, {"created", created},
             {"model", model}, {"choices", std::move(choices)}};
    if (include_usage) out["usage"] = nullptr;
    return out;
}

void Output::delta(Json fields) {
    event({}, chunk({{{"index", call.index}, {"delta", std::move(fields)}, {"finish_reason", nullptr}}}));
}

Json Output::response(std::string_view state) const {
    return {{"id", id}, {"object", "response"}, {"created_at", created}, {"model", model}, {"status", state},
            {"parallel_tool_calls", call.parallel}, {"tool_choice", call.tool_choice}, {"tools", call.response_tools},
            {"store", !call.stored_input.empty()}, {"previous_response_id", call.previous_id.empty() ? Json(nullptr) : Json(call.previous_id)},
            {"output", Json::array()}, {"usage", nullptr}, {"error", nullptr}, {"incomplete_details", nullptr}};
}

void Output::start() {
    if (!send) return;
    if (chat) delta({{"role", "assistant"}, {"content", ""}});
    else {
        event("response.created", {{"response", response("in_progress")}});
        event("response.in_progress", {{"response", response("in_progress")}});
    }
}

void Output::append(std::string_view bytes) {
    if (bytes.empty()) return;
    auto& value = thinking ? thoughts : text;
    if (chat) {
        value += bytes;
        if (send) delta({{thinking ? "reasoning_content" : "content", bytes}});
        return;
    }

    // Open a Responses item only on its first real byte. This avoids empty
    // assistant messages before a tool call or between reasoning and text.
    if (value.empty()) {
        const auto index = items.size();
        const auto item_id = (thinking ? "rs_" : "msg_") + id + "_" + std::to_string(index);
        Json item{{"id", item_id}, {"type", thinking ? "reasoning" : "message"},
                  {"status", "in_progress"}, {"content", Json::array()}};
        if (thinking) item["summary"] = Json::array();
        else item["role"] = "assistant";
        event("response.output_item.added", {{"output_index", index}, {"item", item}});
        if (!thinking) event("response.content_part.added", {{"item_id", item_id}, {"output_index", index},
                                                             {"content_index", 0}, {"part", part("")}});
        items.push_back(std::move(item));
    }
    value += bytes;
    if (send) {
        Json data{{"item_id", items.back().at("id")}, {"output_index", items.size() - 1},
                  {"content_index", 0}, {"delta", bytes}};
        if (!thinking) data["logprobs"] = Json::array();
        event(thinking ? "response.reasoning_text.delta" : "response.output_text.delta", std::move(data));
    }
}

void Output::finish_part(bool truncated) {
    if (!after_tool) append(pending);
    pending.clear();
    if (chat) return;
    auto& value = thinking ? thoughts : text;
    if (value.empty()) return;
    auto& item = items.back();
    item["status"] = truncated ? "incomplete" : "completed";
    auto p = thinking ? Json{{"type", "reasoning_text"}, {"text", value}} : part(value);
    item["content"].push_back(p);
    if (send) {
        const auto index = items.size() - 1;
        event(thinking ? "response.reasoning_text.done" : "response.output_text.done",
              {{"item_id", item.at("id")}, {"output_index", index}, {"content_index", 0}, {"text", value}});
        if (!thinking) event("response.content_part.done", {{"item_id", item.at("id")}, {"output_index", index},
                                                            {"content_index", 0}, {"part", p}});
        event("response.output_item.done", {{"output_index", index}, {"item", item}});
    }
    value.clear();
}

void Output::emit_tool(std::string_view bytes) {
    auto& fn = *tool;
    const bool fresh = fn.name.empty();
    const auto old = fn.arguments.size();
    const bool done = bytes == "</tool_call>";
    fn.push(bytes, call.schemas);
    if (done) {
        if (auto it = call.strict_tools.find(fn.name); it != call.strict_tools.end()) {
            JsonSchemaConstraint check(*it->second);
            if (!check.push(fn.arguments) || !check.complete())
                throw Error{502, "invalid_tool_call", "Generated arguments do not match the function schema."};
        }
    }
    if (fn.name.empty() || (!fresh && !done && old == fn.arguments.size())) return;
    const auto index = chat ? calls.size() : fresh ? items.size() : items.size() - 1;
    const auto suffix = call.input.id + "_" + std::to_string(index);
    const auto call_id = "call_" + suffix;
    const auto item_id = "fc_" + suffix;
    if (fresh && chat && send) {
        delta({{"tool_calls", {{{"index", index}, {"type", "function"}, {"id", call_id},
                                {"function", {{"name", fn.name}, {"arguments", ""}}}}}}});
    } else if (fresh && !chat) {
        items.push_back({{"type", "function_call"}, {"id", item_id}, {"call_id", call_id}, {"name", fn.name},
                         {"arguments", ""}, {"status", "in_progress"}});
        if (send) event("response.output_item.added", {{"output_index", index}, {"item", items.back()}});
    }
    std::string_view rest = std::string_view(fn.arguments).substr(old);
    while (send && !rest.empty() && open) {
        const auto n = complete_prefix(rest.substr(0, 1024));
        const auto piece = rest.substr(0, n);
        if (chat) delta({{"tool_calls", {{{"index", index}, {"function", {{"arguments", piece}}}}}}});
        else event("response.function_call_arguments.delta",
                   {{"output_index", index}, {"item_id", item_id}, {"delta", piece}});
        rest.remove_prefix(n);
    }
    if (!done) return;
    if (chat) calls.push_back({{"type", "function"}, {"id", call_id},
                               {"function", {{"name", fn.name}, {"arguments", fn.arguments}}}});
    else finish_function(false);
    ++functions;
    after_tool = true;
    tool.reset();
}

void Output::finish_function(bool incomplete) {
    auto& item = items.back();
    item["arguments"] = std::move(tool->arguments);
    item["status"] = incomplete ? "incomplete" : "completed";
    if (!send) return;
    const auto index = items.size() - 1;
    if (!incomplete)
        event("response.function_call_arguments.done", {{"output_index", index}, {"item_id", item.at("id")},
              {"name", tool->name}, {"arguments", item.at("arguments")}});
    event("response.output_item.done", {{"output_index", index}, {"item", item}});
}

void Output::token(std::string_view bytes) {
    // Delimiters are reserved single-token IDs. Never search ordinary user
    // text, code examples or reasoning for a substring that looks like a tool.
    if (thinking) {
        if (bytes == "</think>") {
            finish_part(false);
            thinking = false;
            return;
        }
        ++reasoning;
    } else if (tool) {
        emit_tool(bytes);
        return;
    } else if (bytes == "<tool_call>") {
        if (call.schemas.empty() || (functions && !call.parallel))
            throw Error{502, "unexpected_tool_call", "The model generated a disallowed function call."};
        finish_part(false);
        tool.emplace();
        return;
    }
    pending += bytes;
    if (after_tool) {
        // Hold separators until we know whether another call or indented text follows.
        if (bytes.find_first_not_of("\r\n\t ") == bytes.npos) return;
        if (pending.starts_with("\r\n")) pending.erase(0, 2);
        else if (pending.starts_with('\n')) pending.erase(0, 1);
        after_tool = false;
    }
    const auto n = complete_prefix(pending);
    append(std::string_view(pending).substr(0, n));
    pending.erase(0, n);
}

void Output::validate(qwen::Completion& result) const {
    if (result.reason != "stop") return;
    if (tool) throw Error{502, "invalid_tool_call", "The model stopped inside a tool call."};
    if (call.require_tool && !functions)
        throw Error{502, "missing_tool_call", "The model stopped without making the required function call."};
    if (functions) result.reason = "tool_calls";
}

Json Output::finish(const qwen::Completion& result, std::size_t output_tokens, ResponseStore* records) {
    if (result.reason == "cancelled" && chat) throw Error{409, "cancelled", "Request cancelled."};
    finish_part(result.reason == "length" || result.reason == "cancelled");
    auto total_reasoning = reasoning;
    if (auto& batch = call.choices) {
        if (!call.index) batch->cached = result.cached_tokens;
        output_tokens = batch->tokens += output_tokens;
        total_reasoning = batch->thinking += reasoning;
    }
    auto cost = usage(result, output_tokens, total_reasoning, chat);
    if (call.choices) cost["prompt_tokens_details"]["cached_tokens"] = call.choices->cached;
    if (chat) {
        Json choice{{"index", call.index}, {"finish_reason", result.reason}};
        if (!send) {
            Json message{{"role", "assistant"}, {"content", text}};
            if (!thoughts.empty()) message["reasoning_content"] = thoughts;
            if (!calls.empty()) {
                message["tool_calls"] = std::move(calls);
                if (text.empty()) message["content"] = nullptr;
            }
            choice["message"] = std::move(message);
            if (call.choices) call.choices->results.push_back(std::move(choice));
            if (call.more()) return {};
            return {{"id", id}, {"object", "chat.completion"}, {"created", created}, {"model", model},
                    {"choices", call.choices ? std::move(call.choices->results) : Json::array({choice})}, {"usage", cost}};
        }
        choice["delta"] = Json::object();
        event({}, chunk(Json::array({choice})));
        if (call.more()) return {};
        if (include_usage) {
            auto last = chunk(Json::array());
            last["usage"] = cost;
            event({}, std::move(last));
        }
        if (open) open = send("data: [DONE]\n\n");
        return {};
    }
    const std::string state = result.reason == "length" ? "incomplete"
                            : result.reason == "cancelled" ? "cancelled" : "completed";
    auto out = response(state);
    // Cancellation can win after the decoder read a name but rejected the
    // function. Close only an item that was actually opened on this stream.
    if (tool && !items.empty() && items.back().at("type") == "function_call" &&
        items.back().at("status") == "in_progress") finish_function(true);
    out["output"] = std::move(items);
    out["usage"] = cost;
    if (state == "incomplete") out["incomplete_details"] = {{"reason", "max_output_tokens"}};
    // A client may start the next turn as soon as the terminal SSE event arrives.
    if (records && !call.stored_input.empty() && state != "cancelled") records->save(call, out);
    if (send) event("response." + state, {{"response", out}});
    return out;
}

void Output::fail(const Error& error) {
    auto e = error_body(error);
    if (chat) event({}, std::move(e));
    else event("error", e.at("error"));
}
} // namespace ae::server::detail
