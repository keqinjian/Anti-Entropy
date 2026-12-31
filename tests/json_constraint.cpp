#include "execution/json_constraint.hpp"

#include "execution/sampling.hpp"

#include <array>
#include <limits>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

using ae::JsonConstraint;
using namespace std::literals;

static_assert(std::is_trivially_copyable_v<JsonConstraint>);
static_assert(sizeof(JsonConstraint) <= 48);

// Check every split, including the middle of an escape or UTF-8 sequence.
void valid(std::string_view text, ae::OutputFormat format = ae::OutputFormat::json_object) {
    JsonConstraint state(format);
    for (std::size_t i = 0; i <= text.size(); ++i) {
        auto branch = state;
        const auto tail = text.substr(i);
        if (!state.accepts(tail) || !branch.push(tail) || !branch.complete() ||
            state.complete() != (i > text.find_last_of("}]")) || !state.push(text.substr(i, 1)))
            throw std::runtime_error("valid JSON failed at byte " + std::to_string(i));
    }
    if (state.push(" {}") || !state.complete() || !state.push(" \r\n\t"))
        throw std::runtime_error("invalid state after root closed");
}

// A failed token may have closed containers and overwritten stack entries.
// Its replacement must still work from the exact original prefix.
void reject(std::string_view prefix, std::string_view bad, std::string_view replacement) {
    JsonConstraint state;
    if (!state.push(prefix) || state.accepts(bad) || state.push(bad) ||
        !state.push(replacement) || !state.complete())
        throw std::runtime_error("rejection/rollback failed for " + std::string(prefix) + std::string(bad));
}

// Masking first is the reference distribution, including ties at k,
// exactly k legal tokens in ID order, and repeated draws with one seed.
void filtered_draws() {
    struct Mask final : ae::TokenFilter {
        int committed=-1;
        bool allows(int id) const override { return id%3!=1; }
        void commit(int id) override { committed=id; }
    } mask;
    const std::array logits{1.f,50.f,-1.f,2.f,-2.f,1.f,2.f,99.f,0.f};
    const ae::RankedToken prefix[]={{99,7},{50,1},{2,3},{2,6},{1,0},{1,5},{0,8},{-1,2},
                                    {-2,4},{-std::numeric_limits<float>::infinity(),-1}};
    auto valid=logits;
    for (int i=0;i<int(valid.size());++i)
        if (!mask.allows(i)) valid[i]=-std::numeric_limits<float>::infinity();
    for (auto k : {0u,1u,3u,6u,7u}) for (auto p : {.85f,1.f}) {
        const ae::Sampling config{.8f,p,k,19};
        ae::Sampler filtered(config,&mask),reference(config),compact(config,&mask);
        for (int i=0;i<32;++i) {
            mask.committed=-1;
            const auto id=filtered.sample(logits);
            if (id!=reference.sample(valid) || mask.committed!=id)
                throw std::runtime_error("filtered draw diverged from masked vocabulary");
            if (k<2) continue;
            mask.committed=-1;
            const auto before=compact.preview();
            if (compact.try_ranked(std::span(prefix).first(3)) || mask.committed!=-1 || compact.preview()!=before)
                throw std::runtime_error("insufficient ranked prefix consumed a draw");
            if (compact.try_ranked(prefix)!=id || mask.committed!=id || compact.preview()!=reference.preview())
                throw std::runtime_error("filtered ranked draw diverged");
        }
    }
}

int main() try {
    filtered_draws();
    valid(" [] ", ae::OutputFormat::json_array);
    valid(R"([{"name":"a"},true,["中",-23.1e+2],null])", ae::OutputFormat::json_array);
    JsonConstraint array(ae::OutputFormat::json_array);
    if (array.push("{}") || array.push("[1,]") || !array.push("[1]") || !array.complete())
        throw std::runtime_error("array root validation failed");
    valid(" \n { \t } \r\n");
    valid(R"({"":{},"a":[[],{},[null,false,true]],"b":{"t":true}})");
    valid(R"({"n":[-0,0.1,10,-12.004e+9,6E-20,0e0,1e9999,300000000000000000000]})");
    valid(R"({"\"\\\/\b\f\n\r\t":"\u0000\ud7ff\uD800\udC00\uDBff\uDFFF\uE000"})");
    valid(R"({"中文":"🍉 🍋","escaped":"\uD83D\uDE80","mixed":["}]",true]})");
    valid("{\"x\":\"\x7f\xc2\x80\xdf\xbf\xe0\xa0\x80\xed\x9f\xbf\xee\x80\x80"
          "\xef\xbf\xbf\xf0\x90\x80\x80\xf4\x8f\xbf\xbf\"}");

    for (auto bad : {"[", "null", "0", "\"", "\v", "\f", "//", "/*", "\xef\xbb\xbf", " {}x", "~~~"})
        reject("", bad, "{}");
    for (auto bad : {"a", "'", "]", ",", R"("name" 0)", R"("x":1,})", R"("k":true "k")"})
        reject("{", bad, "}");
    for (auto bad : {"+", "NaN", "-I", "00", "-01", ".2", "1.", "1e", "1e+", "1.0e.1",
                     "1e1e", "1 0", "1-2", "0x1", "1.e1", "1.1.1", "tru", "falsE", "NULL",
                     "nu ll", "truex", "[1,]", "[,]", "[0}", "[{} 0]", "{1:1}", "}"})
        reject(R"({"x":)", std::string(bad) + '}', "null}");
    for (auto bad : {"\n", "\x1f", "\\q", "\\uX", "\\uDc", "\\uD800x", "\\uD800\\x",
                     "\\uD800\\uA", "\\uD800\\udB", "\x80", "\xc1", "\xc2 ", "\xe0\x9f",
                     "\xed\xa0", "\xf0\x8f", "\xf4\x90", "\xf5", "\xff"})
        reject(R"({"x":")", bad, R"("})");
    reject(R"({"x":")", "\0"sv, R"("})");
    reject("{\"x\":\"\xf0\x9f", "\x8d\"", "\x8d\x89\"}");
    reject(R"({"x":"\uD83D\uD)", "7", R"(E80"})");
    reject(R"({"x":-2.3e)", "+}", "-7}");
    reject(R"({"x":[1)", R"(],"y":{"z":2])", ",2]}");

    const auto n = JsonConstraint::max_depth - 1;
    reject("{\"x\":" + std::string(n, '['), "[]", std::string(n, ']') + '}');
    std::cout << "JSON prefix, byte splits, rollback and depth passed ("
              << sizeof(JsonConstraint) << " bytes per state)\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
