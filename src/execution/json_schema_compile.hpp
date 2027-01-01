#pragma once

// Only the HTTP adapter needs a JSON DOM. The inference runtime borrows the
// immutable result and never parses a schema inside the sampling loop.
#include "json_schema.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <stdexcept>

namespace ae {

// Share the exact local reference convention with the tool argument decoder.
inline const nlohmann::json& local_schema_reference(const nlohmann::json& root,
                                                   const nlohmann::json& ref) {
    const auto& path = ref.get_ref<const std::string&>();
    if (!path.starts_with("#/$defs/") || path.size() <= 8 || path.find('/', 8) != path.npos)
        throw std::invalid_argument("Only local #/$defs/name references are supported.");
    return root.at("$defs").at(path.substr(8));
}

inline JsonSchema compile_json_schema(const nlohmann::json& root) {
    using Json = nlohmann::json;
    using S = JsonSchema;
    auto require = [](bool ok, const char* reason) {
        if (!ok) throw std::invalid_argument(reason);
    };
    auto count = [&](const Json& v) {
        require(v.is_number_integer() && v >= 0 && v <= std::numeric_limits<unsigned>::max(),
                "Expected a nonnegative item count.");
        return v.get<unsigned>();
    };

    unsigned nodes = 0;
    size_t label_bytes = 0;
    auto label = [&](S& node, const Json& value) {
        node.labels.push_back(value.dump());
        label_bytes += node.labels.back().size();
        require(label_bytes <= (4u << 20), "Expanded schema labels exceed 4 MiB.");
    };
    auto compile = [&](auto& self, const Json& spec, unsigned depth) -> S {
        require(spec.is_object() && depth <= S::max_depth && ++nodes <= 512,
                "Expected a schema object with at most 16 levels and 512 nodes.");
        // Pydantic emits nested models as local references and Optional[T]
        // as anyOf(T, null). Resolve these before examining any token.
        if (spec.contains("$ref") || spec.contains("anyOf")) {
            const bool ref = spec.contains("$ref");
            for (const auto& [key, _] : spec.items())
                require(key == (ref ? "$ref" : "anyOf") || key == "title" || key == "description" ||
                        key == "default", "Unexpected constraint beside $ref or anyOf.");
            if (ref)
                return self(self, local_schema_reference(root, spec.at("$ref")), depth + 1);
            const auto& branches = spec.at("anyOf");
            require(branches.is_array() && branches.size() == 2, "Expected anyOf(T, null).");
            const Json null_type{{"type","null"}};
            const bool first = branches[0] == null_type;
            require(first || branches[1] == null_type, "Expected anyOf(T, null).");
            auto child = self(self, branches[first ? 1 : 0], depth + 1);
            child.nullable = true;
            return child;
        }
        S node{};
        const auto& type = spec.at("type");
        if (type == "object") node.kind = S::Object;
        else if (type == "array") node.kind = S::Array;
        else if (type == "string") node.kind = S::String;
        else if (type == "number") node.kind = S::Number;
        else if (type == "integer") node.kind = S::Integer;
        else if (type == "boolean") node.kind = S::Boolean;
        else if (type == "null") node.kind = S::Null;
        else throw std::invalid_argument("Expected a single supported JSON Schema type.");

        for (const auto& [key, value] : spec.items()) {
            if (key == "$defs" && depth == 1 && value.is_object()) continue;
            if (key == "type" || key == "default") continue;
            if (key == "description" || key == "title") {
                require(value.is_string(), "Expected a JSON Schema annotation string.");
                continue;
            }
            if (node.kind == S::Object) {
                if (key == "properties" || key == "required") continue;
                if (key == "additionalProperties" && value == false) continue;
            } else if (node.kind == S::Array) {
                if (key == "items") continue;
                if (key == "minItems") { node.minimum = count(value); continue; }
                if (key == "maxItems") { node.maximum = count(value); continue; }
            } else if (key == "enum" || key == "const") {
                require(node.labels.empty(), "Specify either enum or const.");
                auto add = [&](const Json& v) {
                    require((node.kind == S::String && v.is_string()) ||
                            (node.kind == S::Number && v.is_number()) ||
                            (node.kind == S::Integer && v.is_number_integer()) ||
                            (node.kind == S::Boolean && v.is_boolean()) ||
                            (node.kind == S::Null && v.is_null()), "Value does not match schema type.");
                    label(node, v);
                };
                if (key == "const") add(value);
                else {
                    require(value.is_array() && !value.empty() && value.size() <= S::max_choices,
                            "Expected 1 to 64 enum values.");
                    for (const auto& v : value) add(v);
                }
                continue;
            }
            throw std::invalid_argument("Unsupported JSON Schema keyword or value: " + key.substr(0, 80));
        }

        if (node.kind == S::Object) {
            const auto& props = spec.at("properties");
            require(props.is_object() && props.size() <= S::max_choices,
                    "Expected properties with at most 64 names.");
            for (const auto& [name, sub] : props.items()) {
                label(node, name);
                node.children.push_back(self(self, sub, depth + 1));
            }
            if (spec.contains("required")) {
                const auto& keys = spec.at("required");
                require(keys.is_array() && keys.size() <= props.size(), "Invalid required property list.");
                for (const auto& name : keys) {
                    require(name.is_string(), "Expected a property name.");
                    auto it = std::ranges::find(node.labels, name.dump());
                    require(it != node.labels.end(), "Unknown required property.");
                    const auto bit = std::uint64_t(1) << (it - node.labels.begin());
                    require(!(node.required & bit), "Repeated required property.");
                    node.required |= bit;
                }
            }
        } else if (node.kind == S::Array) {
            require(node.minimum <= node.maximum, "minItems exceeds maxItems.");
            node.children.push_back(self(self, spec.at("items"), depth + 1));
        }
        return node;
    };
    auto schema = compile(compile, root, 1);
    require(!schema.nullable && (schema.kind == S::Object || schema.kind == S::Array),
            "Expected an object or array root.");
    return schema;
}

} // namespace ae
