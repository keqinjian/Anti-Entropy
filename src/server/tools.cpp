#include "protocol.hpp"

namespace ae::server::detail {
namespace {

bool valid_name(std::string_view name) {
    return !name.empty() && name.size() <= 256 && name.find_first_of("<>\r\n") == name.npos;
}

std::string selected_function(const Json& choice, bool chat) {
    if (choice == "auto" || choice == "none" || choice == "required") return {};
    if (!choice.is_object() || choice.at("type") != "function")
        invalid("Expected tool_choice auto, none, required or a named function.");
    if (chat) {
        fields(choice, {"type", "function"});
        fields(choice.at("function"), {"name"});
    } else fields(choice, {"type", "name"});
    const auto name = (chat ? choice.at("function") : choice).at("name").get<std::string>();
    if (!valid_name(name)) invalid("Invalid function name in tool_choice.");
    return name;
}

[[noreturn]] void malformed() {
    throw Error{502, "invalid_tool_call", "The model returned an incomplete or invalid tool call."};
}

// Qwen4 emits strings literally and most typed arguments as JSON.
// Without a type, never guess that a numeric-looking path, SKU or ID is an integer.
Json argument(const Json& schema, std::string_view raw) {
    if (!schema.contains("type")) return std::string(raw);
    const auto& type = schema.at("type");
    const auto accepts = [&](const char* name) {
        return type == name || (type.is_array() && std::find(type.begin(), type.end(), name) != type.end());
    };
    if (accepts("string")) return std::string(raw);
    // XML parameter values may use Python boolean literals. Normalize only
    // explicitly typed booleans, never arbitrary text or embedded JSON.
    if (accepts("boolean") && (raw == "True" || raw == "False")) return raw == "True";
    try {
        auto value = read_json(raw);
        if ((accepts("integer") && value.is_number_integer()) || (accepts("number") && value.is_number()) ||
            (accepts("boolean") && value.is_boolean()) || (accepts("array") && value.is_array()) ||
            (accepts("object") && value.is_object()) || (accepts("null") && value.is_null()))
            return value;
    } catch (const Json::exception&) {
    } catch (const Error&) {}
    malformed();
}

void skip_space(std::string_view& text) {
    text.remove_prefix(std::min(text.size(), text.find_first_not_of(" \t\r\n")));
}

std::string take_name(std::string_view& text, std::string_view tag) {
    if (!text.starts_with(tag)) malformed();
    text.remove_prefix(tag.size());
    const auto end = text.find('>');
    if (end == text.npos || !valid_name(text.substr(0, end))) malformed();
    std::string name(text.substr(0, end));
    text.remove_prefix(end + 1);
    return name;
}

void append_string(std::string& out, std::string_view text) {
    try {
        const auto quoted = Json(text).dump();
        out.append(quoted, 1, quoted.size() - 2);
    } catch (const Json::exception&) {
        malformed();
    }
}
}

void configure_tools(Call& call, const Json& body) {
    const bool chat = call.api == Api::chat;
    const auto choice = body.value("tool_choice", Json("auto"));
    const auto selected = selected_function(choice, chat);
    call.require_tool = choice == "required" || !selected.empty();
    call.parallel = body.value("parallel_tool_calls", true) && selected.empty();
    if (!body.contains("tools")) {
        if (call.require_tool) invalid("tool_choice requires a nonempty tools array.");
        return;
    }
    const auto& tools = body.at("tools");
    if (!tools.is_array()) invalid("tools must be an array of functions.");
    std::unordered_set<std::string> names;
    for (const auto& tool : tools) {
        if (tool.at("type") != "function") invalid("Only function tools are available.");
        if (chat) fields(tool, {"type", "function"});
        auto definition = chat ? tool.at("function") : tool;
        if (!chat) definition.erase("type");
        fields(definition, {"name", "description", "parameters", "strict"});
        if (definition.value("strict", false)) invalid("Strict schema-constrained generation is unavailable.");
        const auto name = definition.at("name").get<std::string>();
        if (!valid_name(name) || !names.insert(name).second) invalid("Invalid or duplicate tool name.");
        auto schema = definition.value("parameters", Json::object());
        if (!schema.is_object() || schema.value("type", "object") != "object" ||
            (schema.contains("properties") && !schema.at("properties").is_object()) ||
            (schema.contains("required") && !schema.at("required").is_array()))
            invalid("Tool parameters must describe an object.");
        if (schema.contains("required"))
            for (const auto& key : schema.at("required"))
                if (!key.is_string() || !valid_name(key.get_ref<const std::string&>()))
                    invalid("Expected a parameter name in required.");
        // Validate every definition, then give the prompt and decoder the same allowed set.
        if (choice == "none" || (!selected.empty() && name != selected)) continue;
        call.schemas[name] = std::move(schema);
        call.input.tools.push_back(encode({{"type", "function"}, {"function", definition}}));
    }
    if (call.require_tool) {
        if (call.schemas.empty()) invalid("tool_choice must select a function declared in tools.");
        call.input.messages.push_back({"system", call.parallel
            ? "In your next response, you must call at least one of the available functions."
            : "In your next response, you must make exactly one call to an available function."});
    }
}

qwen::ToolCall previous_call(const Json& function, const Json& id) {
    fields(function, {"name", "arguments", "parsed_arguments"});
    if (function.contains("parsed_arguments") && !function.at("parsed_arguments").is_null())
        invalid("Expected function arguments without parsed data.");
    qwen::ToolCall call{id.get<std::string>(), function.at("name").get<std::string>(), {}};
    if (!valid_name(call.name) || call.id.empty()) invalid("Invalid function name or call ID.");
    const auto& raw = function.at("arguments");
    // The Qwen template emits parameters in order. Reordering the model's
    // own arguments alphabetically breaks prefix reuse on the tool result.
    std::vector<std::string> order;
    auto args = raw.is_string() ? read_json(raw.get_ref<const std::string&>(), &order) : raw;
    if (!args.is_object()) invalid("Function arguments must be a JSON object.");
    if (!raw.is_string()) for (const auto& [key, value] : args.items()) order.push_back(key);
    for (const auto& key : order) {
        if (!valid_name(key)) invalid("Invalid parameter name.");
        const auto& value = args.at(key);
        call.arguments.emplace_back(key, value.is_string() ? value.get<std::string>() : encode(value));
    }
    return call;
}

bool ToolDecoder::consume_value(std::string_view& rest) {
    // Strip only the framing newlines. Keep indentation, blank lines, and
    // literal </parameter> inside code when no structural tag follows.
    if (first_line) {
        if (rest.empty() || rest == "\r") return false;
        if (rest.starts_with("\r\n")) rest.remove_prefix(2);
        else if (rest.starts_with('\n')) rest.remove_prefix(1);
        first_line = false;
    }
    constexpr std::string_view close = "</parameter>";
    constexpr std::string_view next = "<parameter=", end = "</function>";
    while (true) {
        const auto off = rest.find(close, scanned);
        if (off == rest.npos) {
            scanned = rest.size() > close.size() ? rest.size() - close.size() : 0;
            break;
        }
        auto tail = rest.substr(off + close.size());
        skip_space(tail);
        if (tail.starts_with(next) || tail.starts_with(end)) {
            auto raw = rest.substr(0, off);
            if (raw.ends_with("\r\n")) raw.remove_suffix(2);
            else if (raw.ends_with('\n')) raw.remove_suffix(1);
            if (literal) {
                append_string(arguments, raw);
                arguments += '"';
            } else arguments += argument(*property, raw).dump();
            rest = tail;
            scanned = 0;
            return true;
        }
        if (next.starts_with(tail) || end.starts_with(tail)) {
            scanned = off;
            break;
        }
        scanned = off + close.size();
    }
    // Long text parameters are the common case for an agent writing code.
    // Stream small batches, retaining UTF-8 and any possible delimiter prefix.
    if (literal && scanned >= 128) {
        auto n = scanned - 2;
        while (n && (rest[n] & 0xc0) == 0x80) --n;
        append_string(arguments, rest.substr(0, n));
        rest.remove_prefix(n);
        scanned -= n;
    }
    return false;
}

void ToolDecoder::push(std::string_view bytes, const Json& schemas) {
    if (bytes == "</tool_call>") {
        if (stage != done) malformed();
        if (schema->contains("required"))
            for (const auto& key : schema->at("required"))
                if (!keys.contains(key.get_ref<const std::string&>())) malformed();
        arguments += '}';
        return;
    }
    pending += bytes;
    std::string_view rest(pending);
    while (true) {
        if (stage == value) {
            if (!consume_value(rest)) break;
            stage = parameter;
        }
        skip_space(rest);
        if (rest.empty()) break;
        if (stage == done) malformed();
        if (rest.find('>') == rest.npos) {
            if (rest.size() > 270) malformed();
            break;
        }
        if (stage == function) {
            name = take_name(rest, "<function=");
            if (!schemas.contains(name)) malformed();
            schema = &schemas.at(name);
            arguments = "{";
            stage = parameter;
        } else if (rest.starts_with("</function>")) {
            rest.remove_prefix(std::string_view("</function>").size());
            stage = done;
        } else {
            auto key = take_name(rest, "<parameter=");
            if (!keys.insert(key).second) malformed();
            property = nullptr;
            if (schema->contains("properties") && schema->at("properties").contains(key))
                property = &schema->at("properties").at(key);
            else if (schema->contains("additionalProperties") && schema->at("additionalProperties") == false)
                malformed();
            literal = !property || !property->contains("type") || property->at("type") == "string";
            if (keys.size() > 1) arguments += ',';
            arguments += Json(key).dump() + ":";
            if (literal) arguments += '"';
            stage = value;
            first_line = true;
        }
    }
    pending.erase(0, pending.size() - rest.size());
}
} // namespace ae::server::detail
