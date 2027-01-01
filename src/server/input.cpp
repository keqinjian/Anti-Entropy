#include "protocol.hpp"
#include "execution/json_schema_compile.hpp"
#include "response_store.hpp"

#include <algorithm>
#include <limits>
#include <optional>
#include <unordered_set>

namespace ae::server::detail {

[[noreturn]] void invalid(std::string message) {
    throw Error{400, "invalid_request", std::move(message)};
}

void fields(const Json& object, std::initializer_list<std::string_view> allowed) {
    if (!object.is_object()) invalid("Expected a JSON object.");
    for (auto& [key, value] : object.items())
        if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
            invalid("Unsupported field: " + key.substr(0, 80));
}

Json read_json(std::string_view text, std::vector<std::string>* root_keys) {
    // A literal NUL would make the JSON lexer ignore the rest of the body.
    if (text.find('\0') != text.npos) invalid("Unexpected NUL in JSON.");
    // Reject duplicate object keys. Conflicting parameter fields must not
    // silently become last-writer-wins, including in nested tool arguments.
    std::vector<std::unordered_set<std::string>> keys;
    return Json::parse(text, [&](int depth, Json::parse_event_t event, Json& value) {
        using Event = Json::parse_event_t;
        if (depth > 32) invalid("JSON nesting limit exceeded.");
        if (event == Event::object_start) keys.emplace_back();
        if (event == Event::object_end) keys.pop_back();
        if (event == Event::key) {
            const auto& key = value.get_ref<const std::string&>();
            if (!keys.back().insert(key).second) invalid("Duplicate JSON key.");
            if (root_keys && depth == 1) root_keys->push_back(key);
        }
        return true;
    });
}

namespace {

bool provided(const Json& object, const char* key) {
    const auto value = object.find(key);
    return value != object.end() && !value->is_null();
}

unsigned integer(const Json& value, const char* name, unsigned min = 0) {
    if (!value.is_number_integer() || value < min || value > std::numeric_limits<unsigned>::max())
        invalid(std::string("Out of range integer: ") + name);
    return value.get<unsigned>();
}

qwen::Effort effort(const Json& value) {
    using E = qwen::Effort;
    if (value == "none" || value == "off") return E::off;
    if (value == "low") return E::low;
    if (value == "high" || value == "medium") return E::high;
    if (value == "xhigh" || value == "max") return E::xhigh;
    invalid("Supported reasoning efforts: off (none), low, high, xhigh.");
}

void configure_thinking(Request& input, const Json& j) {
    std::optional<qwen::Effort> choice;
    if (provided(j, "reasoning_effort")) choice = effort(j.at("reasoning_effort"));
    if (provided(j, "reasoning")) {
        const auto& reasoning = j.at("reasoning");
        fields(reasoning, {"effort"});
        if (provided(reasoning, "effort")) choice = effort(reasoning.at("effort"));
    }
    std::optional<bool> enabled;
    if (j.contains("enable_thinking")) enabled = j.at("enable_thinking").get<bool>();
    if (j.contains("chat_template_kwargs")) {
        const auto& opts = j.at("chat_template_kwargs");
        fields(opts, {"reasoning_effort", "enable_thinking", "preserve_thinking"});
        if (provided(opts, "reasoning_effort")) {
            const auto other = effort(opts.at("reasoning_effort"));
            if (choice && *choice != other) invalid("Conflicting reasoning_effort settings.");
            choice = other;
        }
        if (provided(opts, "enable_thinking")) {
            const bool other = opts.at("enable_thinking").get<bool>();
            if (enabled && *enabled != other) invalid("Conflicting enable_thinking settings.");
            enabled = other;
        }
        if (provided(opts, "preserve_thinking"))
            input.preserve_thinking = opts.at("preserve_thinking").get<bool>();
    }
    if (enabled && choice && *enabled == (*choice == qwen::Effort::off))
        invalid("enable_thinking conflicts with reasoning_effort.");
    if (choice) input.effort = *choice;
    else if (enabled) input.effort = *enabled ? qwen::Effort::high : qwen::Effort::off;
}

OutputFormat output_format(Call& call, const Json& body) {
    const bool chat = call.api == Api::chat;
    const auto field = body.find(chat ? "response_format" : "text");
    if (field == body.end() || field->is_null()) return OutputFormat::text;
    if (!chat) {
        fields(*field, {"format"});
        if (!provided(*field, "format")) return OutputFormat::text;
    }
    const auto& format = chat ? *field : field->at("format");
    const auto& type = format.at("type");
    if (type == "json_schema") {
        if (chat) fields(format, {"type", "json_schema"});
        else fields(format, {"type", "name", "description", "schema", "strict"});
        const auto& spec = chat ? format.at("json_schema") : format;
        if (chat) fields(spec, {"name", "description", "schema", "strict"});
        const auto& name = spec.at("name").get_ref<const std::string&>();
        if (name.empty() || name.size() > 64 ||
            name.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_-") != name.npos)
            invalid("Invalid json_schema name.");
        if (provided(spec, "strict") && !spec.at("strict").is_boolean()) invalid("Expected boolean strict.");
        if (provided(spec, "description") && !spec.at("description").is_string())
            invalid("Expected a schema description string.");
        call.input.json_schema = std::make_shared<JsonSchema>(compile_json_schema(spec.at("schema")));
    } else fields(format, {"type"});
    if (type == "text") return OutputFormat::text;
    if (!call.input.json_schema && type != "json_object" && type != "json_array")
        invalid("Supported output formats: text, json_object, json_array and json_schema.");
    if (!call.input.tools.empty()) invalid("JSON output does not support tools.");
    if (!call.images.empty()) invalid("JSON output requires text input without images.");
    if (call.input.json_schema) return call.input.json_schema->format();
    return type == "json_array" ? OutputFormat::json_array : OutputFormat::json_object;
}

std::string content(const Json& parts, Api api, bool assistant = false,
                    Call* multimodal = nullptr) {
    if (parts.is_string()) return parts.get<std::string>();
    if (!parts.is_array() || parts.empty()) invalid("Expected text or a nonempty array of text parts.");
    std::string result;
    for (auto& part : parts) {
        const auto type = part.at("type").get<std::string>();
        if (type == (api == Api::chat ? "image_url" : "input_image")) {
            if (!multimodal) invalid("Only user messages may contain an image.");
            if (multimodal->images.size() >= qwen::max_images) invalid("At most four images per request.");
            if (api == Api::chat) fields(part, {"type", "image_url"});
            else fields(part, {"type", "image_url", "detail"});
            const auto& image = api == Api::chat ? part.at("image_url") : part;
            if (api == Api::chat) fields(image, {"url", "detail"});
            if (image.value("detail", "auto") != "auto") invalid("Only detail=auto is supported.");
            auto url = image.at(api == Api::chat ? "url" : "image_url").get<std::string>();
            if (!url.starts_with("data:image/png;base64,") && !url.starts_with("data:image/jpeg;base64,"))
                invalid("Only inline PNG and JPEG data URLs are supported.");
            multimodal->images.push_back({multimodal->input.messages.size(), result.size(), std::move(url)});
            continue;
        }
        if (type == "output_text" && assistant && api == Api::responses) {
            fields(part, {"type", "text", "annotations", "parsed", "logprobs"});
            if (provided(part, "parsed") || provided(part, "logprobs"))
                invalid("Expected plain output text without parsed data or logprobs.");
            if (part.contains("annotations") && part.at("annotations") != Json::array())
                invalid("Text annotations are unavailable.");
        } else if (type == "text" || (type == "input_text" && api == Api::responses))
            fields(part, {"type", "text"});
        else invalid("Unsupported message part. Use text or an inline PNG/JPEG image.");
        result += part.at("text").get_ref<const std::string&>();
    }
    return result;
}

qwen::Message message(const Json& m, Call& call, const Json* definitions) {
    const auto api = call.api;
    qwen::Message result;
    result.role = m.at("role").get<std::string>();
    const bool assistant = result.role == "assistant";
    if (result.role == "tool" && api == Api::chat) {
        fields(m, {"role", "tool_call_id", "content", "name"});
        result.tool_call_id = m.at("tool_call_id").get<std::string>();
        if (m.contains("name")) {
            const auto& name = m.at("name").get_ref<const std::string&>();
            const auto& history = call.input.messages;
            const auto previous = std::find_if(history.rbegin(), history.rend(),
                [](const auto& item) { return item.role != "tool"; });
            if (previous == history.rend() || std::ranges::none_of(previous->tool_calls, [&](const auto& fn) {
                return fn.id == result.tool_call_id && fn.name == name;
            })) invalid("Tool result name does not match tool_call_id.");
        }
    } else if (assistant && api == Api::chat) {
        fields(m, {"role", "content", "reasoning_content", "reasoning", "reasoning_text", "tool_calls",
                   "refusal", "audio", "function_call", "annotations", "parsed"});
        // Clients may serialize empty optional fields when replaying an assistant reply.
        for (auto key : {"refusal", "audio", "function_call", "parsed"})
            if (provided(m, key)) invalid(std::string("Unsupported assistant field: ") + key);
        if (provided(m, "annotations") && m.at("annotations") != Json::array())
            invalid("Text annotations are unavailable.");
        for (auto key : {"reasoning_content", "reasoning", "reasoning_text"}) {
            if (!provided(m, key) || m.at(key) == "") continue;
            if (!result.reasoning.empty() && Json(result.reasoning) != m.at(key))
                invalid("Conflicting assistant reasoning fields.");
            result.reasoning = m.at(key).get<std::string>();
        }
        if (provided(m, "tool_calls")) {
            const auto& calls = m.at("tool_calls");
            if (!calls.is_array()) invalid("tool_calls must be an array.");
            for (auto& item : calls) {
                fields(item, {"id", "type", "function", "index"});
                if (item.at("type") != "function") invalid("Expected a function call.");
                // The Python SDK retains the stream index in its assembled message.
                if (provided(item, "index") && integer(item.at("index"), "index") != result.tool_calls.size())
                    invalid("Tool call index does not match its position.");
                result.tool_calls.push_back(previous_call(item.at("function"), item.at("id"), definitions, api));
            }
        }
        if (!result.tool_calls.empty() && (!m.contains("content") || m.at("content").is_null())) return result;
    } else {
        if (!assistant && result.role != "user" && result.role != "system" && result.role != "developer")
            invalid("Unsupported message role.");
        if (api == Api::chat) fields(m, {"role", "content"});
        else {
            fields(m, {"type", "id", "status", "role", "content", "phase"});
            if (provided(m, "phase")) invalid("Message phases are unavailable.");
        }
    }
    result.content = content(m.at("content"), api, assistant, result.role == "user" ? &call : nullptr);
    return result;
}

void responses_history(Call& call, const Json& items, const Json* definitions) {
    auto& history = call.input.messages;
    std::string reasoning;
    for (auto& item : items) {
        const auto type = item.value("type", "message");
        if (type == "reasoning") {
            fields(item, {"type", "id", "content", "status", "summary", "encrypted_content"});
            if (provided(item, "encrypted_content")) invalid("Encrypted reasoning is unavailable.");
            if ((item.contains("summary") && item.at("summary") != Json::array()) || !item.at("content").is_array())
                invalid("Expected a local reasoning_text item.");
            for (const auto& p : item.at("content")) {
                fields(p, {"type", "text"});
                if (p.at("type") != "reasoning_text") invalid("Expected reasoning_text.");
                reasoning += p.at("text").get_ref<const std::string&>();
            }
            continue;
        }
        if (type == "function_call") {
            fields(item, {"type", "name", "arguments", "status", "id", "call_id",
                          "async", "async_", "caller", "namespace", "parsed_arguments"});
            for (auto key : {"async", "async_", "caller", "namespace", "parsed_arguments"})
                if (provided(item, key)) invalid(std::string("Unsupported function call field: ") + key);
            if (provided(item, "status") && item.at("status") != "completed")
                invalid("Only completed function calls can be replayed.");
            if (history.empty() || history.back().role != "assistant") history.push_back({"assistant"});
            Json fn{{"name", item.at("name")}, {"arguments", item.at("arguments")}};
            history.back().tool_calls.push_back(previous_call(fn, item.at("call_id"), definitions, call.api));
        } else if (type == "function_call_output") {
            fields(item, {"type", "id", "call_id", "status", "output"});
            history.push_back({"tool", content(item.at("output"), Api::responses), {}, {},
                               item.at("call_id").get<std::string>()});
        } else if (type == "message") {
            auto m = message(item, call, definitions);
            // Responses can emit text between calls or after the last call.
            // Keep it in the same assistant turn until the results arrive.
            if (m.role == "assistant" && !history.empty() && !history.back().tool_calls.empty())
                history.back().content += m.content;
            else history.push_back(std::move(m));
        } else invalid("Unsupported Responses input item.");
        if (!reasoning.empty()) {
            auto& turn = history.back();
            if (turn.role != "assistant") invalid("Reasoning must precede an assistant output.");
            if (turn.reasoning.empty()) turn.reasoning = std::move(reasoning);
            else turn.reasoning += reasoning;
            reasoning.clear();
        }
    }
    if (!reasoning.empty()) invalid("Missing assistant output after reasoning.");
}

}

Call parse(Api api, std::string_view body, const Options& options,
           std::shared_ptr<draft::ProjectDraft> project,
           const ResponseStore* records, std::string_view principal) try {
    auto j = read_json(body);
    const bool chat = api == Api::chat;
    if (chat)
        fields(j, {"model", "messages", "stream", "stream_options", "temperature", "top_p", "top_k",
                   "seed", "max_tokens", "max_completion_tokens", "reasoning_effort", "response_format", "n", "store",
                   "tools", "tool_choice", "parallel_tool_calls", "chat_template_kwargs", "enable_thinking",
                   "presence_penalty", "frequency_penalty", "repetition_penalty", "penalty_last_n", "min_p"});
    else
        fields(j, {"model", "instructions", "input", "previous_response_id", "stream", "temperature", "top_p", "top_k", "seed",
                   "presence_penalty", "frequency_penalty", "repetition_penalty", "penalty_last_n", "min_p",
                   "max_output_tokens", "reasoning", "text", "store", "tools", "tool_choice", "parallel_tool_calls"});
    if (j.at("model") != options.model) throw Error{404, "model_not_found", "Unknown model."};
    // SDKs may serialize unset options as null. Keep required fields and message payloads intact.
    for (auto it = j.begin(); it != j.end();) {
        if (it->is_null() && it.key() != "messages" && it.key() != "input") it = j.erase(it);
        else ++it;
    }
    const bool store = j.value("store", false);
    if (chat && store) invalid("Use /v1/responses for stored conversations.");
    Call call{api, {}};
    if (provided(j, "n")) {
        auto n = integer(j.at("n"), "n", 1);
        if (n > 8) invalid("Expected n in 1..8.");
        if (n > 1) {
            call.choices = std::make_shared<Choices>();
            call.choices->count = n;
        }
    }
    call.stream = j.value("stream", false);
    if (j.contains("stream_options")) {
        if (!call.stream) invalid("stream_options requires stream=true.");
        fields(j.at("stream_options"), {"include_usage"});
        const auto& opts = j.at("stream_options");
        call.include_usage = provided(opts, "include_usage") && opts.at("include_usage").get<bool>();
    }
    auto& input = call.input;
    input.max_tokens = options.max_tokens;
    input.sampling = options.sampling;
    input.effort = options.effort;
    input.preserve_thinking = options.features.preserve_thinking;
    if (j.contains("max_tokens") && j.contains("max_completion_tokens"))
        invalid("Specify only one output token limit.");
    for (auto key : {"max_tokens", "max_completion_tokens", "max_output_tokens"})
        if (j.contains(key)) input.max_tokens = integer(j.at(key), key, 1);
    if (input.max_tokens >= options.context)
        throw Error{400, "context_length_exceeded", "The requested output budget of " +
            std::to_string(input.max_tokens) + " tokens leaves no room for input in the " +
            std::to_string(options.context) + " token context window. Reduce the output limit."};
    auto& s = input.sampling;
    if (j.contains("seed")) s.seed = integer(j.at("seed"), "seed");
    if (j.contains("top_k")) s.top_k = integer(j.at("top_k"), "top_k");
    if (j.contains("penalty_last_n")) {
        const auto& n = j.at("penalty_last_n");
        if (!n.is_number_integer() || n < -1 || n > std::numeric_limits<int>::max())
            invalid("penalty_last_n must be -1 or a nonnegative integer.");
        s.penalty_last_n = n.get<int>();
    }
    for (auto key : {"temperature", "top_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "min_p"})
        if (j.contains(key) && !j.at(key).is_number()) invalid(std::string("Expected a number: ") + key);
    s.temperature = j.value("temperature", s.temperature);
    s.top_p = j.value("top_p", s.top_p);
    s.presence_penalty = j.value("presence_penalty", s.presence_penalty);
    s.frequency_penalty = j.value("frequency_penalty", s.frequency_penalty);
    s.repetition_penalty = j.value("repetition_penalty", s.repetition_penalty);
    s.min_p = j.value("min_p", s.min_p);
    if (s.temperature > 2) invalid("Expected temperature in [0,2].");
    try { s.validate(); } catch (const std::invalid_argument& e) { invalid(e.what()); }
    configure_thinking(input, j);
    if (!options.features.graded_reasoning && input.effort != qwen::Effort::off &&
        input.effort != qwen::Effort::high) invalid("This model supports reasoning off or high.");
    configure_tools(call, j);
    // History may refer to tools filtered from the next model turn.
    const Json* definitions = j.contains("tools") ? &j.at("tools") : nullptr;
    if (!options.features.tools && !input.tools.empty()) invalid("This model does not support tools.");
    if (provided(j, "instructions"))
        input.messages.push_back({"system", j.at("instructions").get<std::string>(), {}});
    auto& items = j.at(chat ? "messages" : "input");
    if (!chat && (store || provided(j, "previous_response_id"))) {
        if (items.is_string()) items = Json::array({{{"role", "user"}, {"content", items}}});
        if (!items.is_array() || items.empty()) invalid("Expected a nonempty input.");
        if (provided(j, "previous_response_id")) {
            call.previous_id = j.at("previous_response_id").get<std::string>();
            if (call.previous_id.empty() || !records) invalid("Invalid previous_response_id.");
            auto history = records->history(principal, call.previous_id);
            for (auto& item : items) history.push_back(std::move(item));
            items = std::move(history);
        }
        if (store) {
            call.stored_input = encode(items);
            if (call.stored_input.size() > (4u << 20))
                throw Error{413, "history_too_large", "Stored input exceeds 4 MiB. Start a shorter history."};
        }
    }
    if (!chat && items.is_string()) input.messages.push_back({"user", items.get<std::string>(), {}});
    else {
        if (!items.is_array() || items.empty()) invalid("Expected a nonempty message array.");
        if (chat) for (auto& m : items) input.messages.push_back(message(m, call, definitions));
        else responses_history(call, items, definitions);
    }
    s.format = output_format(call, j);
    if (call.choices && (!call.images.empty() || project))
        invalid("Images and project drafts require n=1.");
    if (call.images.size() * 4 > options.image_tokens) invalid("Insufficient image token budget.");
    if (!call.images.empty() && options.vision_reader.empty())
        throw Error{400, "vision_unavailable", "This instance has no configured vision reader and projector."};
    if (input.messages.empty()) invalid("No input messages.");
    if (!options.features.tools)
        for (const auto& m : input.messages)
            if (m.role == "tool" || !m.tool_calls.empty()) invalid("Tool history is unsupported by this model.");
    qwen::ordered_history(input.messages);
    if (project) {
        if (j.contains("store") || (j.contains("tools") && !j.at("tools").empty()) ||
            !call.images.empty() || input.effort != qwen::Effort::off || input.preserve_thinking ||
            (s.temperature && s.top_k != 1) || std::ranges::any_of(input.messages, [](const auto& m) {
                return m.role == "tool" || !m.tool_calls.empty() || !m.reasoning.empty();
            }))
            invalid("Project drafts require greedy text chat without store, reasoning, images or tools.");
        call.project = std::move(project);
    }
    return call;
} catch (const std::invalid_argument& e) {
    invalid(e.what());
} catch (const Json::exception&) {
    invalid("Malformed JSON, missing required field or incorrect field type.");
}

} // namespace ae::server::detail
