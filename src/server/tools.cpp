#include "protocol.hpp"
#include "execution/json_schema_compile.hpp"

#include <algorithm>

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

// Resolve the type of an XML parameter using the same local references as
// the strict compiler. Non-strict tools can also use type arrays and unions;
// they retain literal text for string alternatives rather than guessing JSON.
enum ParameterType : unsigned {
    text_type = 1u << 0, integer_type = 1u << 1, number_type = 1u << 2,
    boolean_type = 1u << 3, array_type = 1u << 4, object_type = 1u << 5, null_type = 1u << 6,
    unspecified_type = 1u << 7
};

unsigned type_bit(const Json& type) {
    if (type == "string") return text_type;
    if (type == "integer") return integer_type;
    if (type == "number") return number_type;
    if (type == "boolean") return boolean_type;
    if (type == "array") return array_type;
    if (type == "object") return object_type;
    if (type == "null") return null_type;
    return 0;
}

unsigned parameter_types(const Json& root, const Json& spec, unsigned depth, unsigned& remaining) {
    if (depth > JsonSchema::max_depth || !remaining) malformed();
    --remaining;
    if (auto ref = spec.find("$ref"); ref != spec.end())
        return parameter_types(root, local_schema_reference(root, *ref), depth + 1, remaining);
    if (auto type = spec.find("type"); type != spec.end()) {
        if (!type->is_array()) return type_bit(*type);
        unsigned result = 0;
        for (const auto& item : *type) result |= type_bit(item);
        return result;
    }
    for (auto key : {"anyOf", "oneOf"})
        if (auto options = spec.find(key); options != spec.end() && options->is_array()) {
            unsigned result = 0;
            for (const auto& branch : *options) result |= parameter_types(root, branch, depth + 1, remaining);
            return result;
        }
    return unspecified_type;
}

unsigned resolve_parameter_types(const Json& root, const Json* property) {
    if (!property) return text_type;
    unsigned remaining = 512;
    try {
        return parameter_types(root, *property, 1, remaining);
    } catch (const Json::exception&) {
        malformed();
    } catch (const std::invalid_argument&) {
        malformed();
    }
}

bool raw_text(unsigned types) {
    // Preserve the legacy string interpretation of truly permissive
    // branches; resolved references are never mistaken for untyped schemas.
    return types & (text_type | unspecified_type);
}

bool nullable_text(unsigned types) {
    return (types & (text_type | null_type)) == (text_type | null_type);
}

const Json* declared_property(const Json& schema, const std::string& key) {
    if (auto props = schema.find("properties"); props != schema.end() && props->contains(key))
        return &props->at(key);
    if (auto extra = schema.find("additionalProperties"); extra != schema.end() && extra->is_object())
        return &*extra;
    return nullptr;
}

bool nullable_history(const Json* definitions, Api api, const std::string& name, const std::string& key) {
    if (!definitions || !definitions->is_array()) return false;
    for (const auto& tool : *definitions) {
        const auto& definition = api == Api::chat ? tool.at("function") : tool;
        if (definition.at("name") != name.c_str()) continue;
        const auto schema = definition.find("parameters");
        if (schema == definition.end() || !schema->is_object()) return false;
        const auto* property = declared_property(*schema, key);
        // Tool definitions belong to the current request. Missing or changed
        // history definitions cannot reliably identify the historical type.
        try { return property && nullable_text(resolve_parameter_types(*schema, property)); }
        catch (const Error&) { return false; }
    }
    return false;
}

Json argument(unsigned types, std::string_view raw) {
    // A nullable string reserves exactly two spellings. All other text is
    // literal, preserving numeric IDs, whitespace and ordinary quotes.
    if (raw_text(types)) {
        if (nullable_text(types) && raw == "null") return nullptr;
        if (nullable_text(types) && raw == "\"null\"") return "null";
        return std::string(raw);
    }
    // XML parameter values may use Python boolean literals. Normalize only
    // explicitly typed booleans, never arbitrary text or embedded JSON.
    if ((types & boolean_type) && (raw == "True" || raw == "False")) return raw == "True";
    try {
        auto value = read_json(raw);
        if ((value.is_number_integer() && (types & integer_type)) || (value.is_number() && (types & number_type)) ||
            (value.is_boolean() && (types & boolean_type)) || (value.is_array() && (types & array_type)) ||
            (value.is_object() && (types & object_type)) || (value.is_null() && (types & null_type)))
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
    if (body.contains("tool_choice") && !body.at("tool_choice").is_null()) call.tool_choice = body.at("tool_choice");
    const auto& choice = call.tool_choice;
    const auto selected = selected_function(choice, chat);
    call.require_tool = choice == "required" || !selected.empty();
    if (body.contains("parallel_tool_calls") && !body.at("parallel_tool_calls").is_null())
        call.parallel = body.at("parallel_tool_calls").get<bool>();
    if (!selected.empty()) call.parallel = false;
    if (!body.contains("tools") || body.at("tools").is_null()) {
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
        // The Python SDK serializes unused FunctionTool fields as null on replay.
        for (auto key : {"description", "parameters", "strict", "allowed_callers", "async", "async_",
                         "defer_loading", "output_schema"})
            if (definition.contains(key) && definition.at(key).is_null()) definition.erase(key);
        fields(definition, {"name", "description", "parameters", "strict"});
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
        if (definition.value("strict", false)) {
            if (!schema.contains("type")) schema["type"] = "object";
            if (!schema.contains("properties")) schema["properties"] = Json::object();
            call.strict_tools.emplace(name, std::make_shared<JsonSchema>(compile_json_schema(schema)));
        }
        // Validate every definition, then give the prompt and decoder the same allowed set.
        if (choice == "none" || (!selected.empty() && name != selected)) continue;
        call.schemas[name] = std::move(schema);
        call.input.tools.push_back(encode({{"type", "function"}, {"function", definition}}));
    }
    if (!chat) call.response_tools = tools;
    if (call.require_tool) {
        if (call.schemas.empty()) invalid("tool_choice must select a function declared in tools.");
        call.input.messages.push_back({"system", call.parallel
            ? "In your next response, you must call at least one of the available functions."
            : "In your next response, you must make exactly one call to an available function."});
    }
}

qwen::ToolCall previous_call(const Json& function, const Json& id, const Json* definitions, Api api) {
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
        if (value == "null" && nullable_history(definitions, api, call.name, key))
            call.arguments.emplace_back(key, R"("null")");
        else call.arguments.emplace_back(key, value.is_string() ? value.get<std::string>() : encode(value));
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
            } else {
                try { arguments += argument(parameter_types, raw).dump(); }
                catch (const Json::exception&) { malformed(); }
            }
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
    // Once a nullable string is long enough, neither reserved spelling can
    // match; resume the same incremental string path as an ordinary string.
    if (!literal && raw_text(parameter_types) && scanned >= 128) {
        literal = true;
        arguments += '"';
    }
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
            const auto* property = declared_property(*schema, key);
            if (!property && schema->contains("additionalProperties") && schema->at("additionalProperties") == false)
                malformed();
            parameter_types = resolve_parameter_types(*schema, property);
            literal = raw_text(parameter_types) && !nullable_text(parameter_types);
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
