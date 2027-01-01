#include "execution/json_schema_compile.hpp"

#include <iostream>
#include <stdexcept>
#include <string_view>

using ae::JsonSchemaConstraint;
using namespace nlohmann::literals;

void check(bool condition) {
    if (!condition) throw std::runtime_error("JSON schema constraint mismatch");
}

int main() {
    const auto schema = ae::compile_json_schema(R"({
        "type":"object", "required":["a","ab"], "additionalProperties":false,
        "properties":{
            "a":{"type":"array","minItems":1,"maxItems":2,"items":{"type":"integer","enum":[10,12,123]}},
            "ab":{"type":"object","required":["名"],"properties":{"名":{"type":"string","enum":["甲","乙"]}}},
            "x":{"type":"boolean","const":true},
            "n":{"type":"number"},
            "s":{"type":"string"}
        }
    })"_json);
    constexpr std::string_view text = R"({"ab":{"名":"乙"}, "a":[10, 123],"x":true,"n":-5.4e-2,"s":"\uD83D\uDE00"})";
    JsonSchemaConstraint state(schema);
    for (std::size_t i = 0; i <= text.size(); ++i) {
        auto copy = state;
        check(state.accepts(text.substr(i)) && copy.push(text.substr(i)) && copy.complete());
        check(state.push(text.substr(i, 1)));
    }
    check(state.complete() && !state.push("{}"));
    for (auto bad : {"{}", R"({"missing)", R"({"x":f)", R"({"a":[1])", R"({"a":[10.0)",
                     R"({"a":[])", R"({"a":[12,10,)", R"({"a":[true)", R"({"a":[10]})",
                     R"({"a":[12],"a":)", R"({"ab":{})", R"({"ab":{"名":"丙)"}) {
        JsonSchemaConstraint probe(schema);
        check(!probe.accepts(bad) && !probe.push(bad) && probe.push(text));
    }
    const auto array = ae::compile_json_schema(R"({"type":"array","items":{"type":"null"}})"_json);
    JsonSchemaConstraint sequence(array);
    check(!sequence.push("[n,") && sequence.push("[null,null]") && sequence.complete());
    const auto nested = ae::compile_json_schema(R"({
        "$defs":{"Line":{"type":"object","properties":{"qty":{"anyOf":[{"type":"integer"},{"type":"null"}]}}}},
        "type":"array","items":{"$ref":"#/$defs/Line"}
    })"_json);
    JsonSchemaConstraint lines(nested);
    check(!lines.accepts(R"([{"qty":"bad"}])") &&
          lines.push(R"([{"qty":null},{"qty":42}])") && lines.complete());
    for (const auto& invalid : {
        R"({"type":"array","items":{"type":"string","pattern":".+"}})"_json,
        R"({"type":"object","properties":{},"required":["unknown"]})"_json,
        R"({"type":"array","items":{"type":"integer","enum":[1,"a"]}})"_json,
        R"({"type":"array","items":{"type":"number"},"maxItems":0,"minItems":1})"_json}) {
        try { ae::compile_json_schema(invalid); }
        catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("unsupported schema accepted");
    }
    std::cout << "JSON Schema token filtering passed\n";
}
