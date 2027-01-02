// Offline loopback smoke test. No runtime, credentials, weights or GPU needed.
#include "server/server.hpp"
#include "server/usage.hpp"
#include "../apps/bunny_recipe.hpp"
#include "execution/draft_policy.hpp"
#include "execution/lanes.hpp"
#include "execution/prefix_flights.hpp"
#include "execution/project_draft.hpp"
#include "execution/proposal.hpp"
#include "execution/qwen_verify.hpp"
#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <latch>
#include <limits>
#include <sstream>
#include <thread>

#ifdef AE_HTTP_QUEUE_TEST
namespace ae::server::detail { void test_choice_handoff(); }
#endif

namespace {
using namespace std::chrono_literals;
using Json = nlohmann::json;
const std::string code = std::string(1000, ' ') + "中文代码 \"a\\b\" </parameter>\n  # next line\n";

void check(bool condition, const char* what) {
    if (!condition) throw std::runtime_error(what);
}

std::string body(httplib::Result reply, int expected = 200) {
    if (!reply) throw std::runtime_error(httplib::to_string(reply.error()));
    if (reply->status != expected)
        throw std::runtime_error("unexpected HTTP " + std::to_string(reply->status) + " " + reply->body);
    return reply->body;
}

struct Loopback {
    std::promise<int> ready;
    std::exception_ptr error;
    std::jthread server;

    Loopback(ae::server::Options& options, ae::server::Generate runtime) {
        options.on_ready = [this](int port) { ready.set_value(port); };
        server = std::jthread([this, &options, runtime = std::move(runtime)](std::stop_token stop) {
            try {
                ae::server::serve(options, runtime, stop);
            } catch (...) {
                error = std::current_exception();
                try { ready.set_exception(error); } catch (const std::future_error&) {}
            }
        });
    }

    void stop() {
        server.request_stop();
        server.join();
        if (error) std::rethrow_exception(error);
    }
};

ae::qwen::Completion generate(const ae::server::Request& req, const ae::qwen::Callbacks& cb) {
    ae::qwen::Completion result;
    const auto& prompt = req.messages.back().content;
    if (prompt == "wait") {
        for (int i = 0; i < 1000 && !cb.cancelled(); ++i) std::this_thread::sleep_for(3ms);
        result.reason = "cancelled";
        return result;
    }
    if (prompt == "fail") throw std::runtime_error("private diagnostics");
    if (prompt == "partial-fail" || prompt == "partial-cancel") {
        cb.on_prefill(7, 2, 7);
        cb.emit("fragment");
        if (prompt == "partial-cancel")
            for (int i = 0; i < 1000 && !cb.cancelled(); ++i) std::this_thread::sleep_for(3ms);
        throw std::runtime_error("private diagnostics");
    }
    if (prompt == "overflow") ae::qwen::check_context(8190, req.max_tokens, 8192);
    if (prompt == "continue stored") {
        check(req.messages.size() == 4 && req.messages[0].content == "new instruction" &&
              req.messages[1].content == "original" && req.messages[2].role == "assistant" &&
              req.messages[2].content == "逆熵", "stored turn or instruction replay");
    }
    if (prompt == "profile") {
        check(req.messages.front().role == "developer" && req.max_tokens == 2048 &&
              req.sampling.temperature == .6f && req.sampling.top_k == 20 && req.sampling.top_p == .95f,
              "client sampling or budget mismatch");
    }
    auto token = [&](std::string_view bytes) {
        result.generated.push_back(1);
        cb.emit(bytes);
    };
    if (req.effort != ae::qwen::Effort::off) {
        token("scratch");
        token("</think>");
    }
    if (prompt == "profile") {
        constexpr std::array levels{"off", "low", "high", "xhigh"};
        token(levels.at(static_cast<unsigned>(req.effort)));
        result.reason = "stop";
        return result;
    }
    if (prompt == "typed-replay" || prompt == "typed-replay-legacy") {
        const auto call = std::find_if(req.messages.begin(), req.messages.end(), [](const auto& m) {
            return !m.tool_calls.empty();
        });
        check(req.tools.empty() && call != req.messages.end() && call->tool_calls.size() == 1,
              "disabled tool history unavailable");
        const auto& args = call->tool_calls[0].arguments;
        const auto raw = [&](std::string_view key) -> const std::string& {
            const auto it = std::find_if(args.begin(), args.end(), [key](const auto& p) { return p.first == key; });
            check(it != args.end(), "typed history parameter missing");
            return it->second;
        };
        check(raw("maybe") == "null" && raw("literal_null") ==
              (prompt == "typed-replay" ? R"("null")" : "null") &&
              raw("plain_null") == "null" && raw("plain_quoted") == R"("null")" &&
              raw("optional_id") == "00042" && raw("long") == code,
              "typed history changed string or null spelling");
        token("ok");
        result.reason = "stop";
        return result;
    }
    if (prompt == "typed-tool") {
        check(req.tools.size() == 1, "typed tool definition");
        token("<tool_call>");
        token("\n<function=configure>\n");
        const auto parameter = [&](std::string_view name, std::string_view raw) {
            token("<parameter=" + std::string(name) + ">\n");
            const size_t step = raw.size() <= 128 ? 1 : 17;
            for (size_t at = 0; at < raw.size(); at += step) token(raw.substr(at, step));
            token("\n</parameter>\n");
        };
        parameter("direct", R"({"workers":3})");
        parameter("nested", R"({"workers":4})");
        parameter("missing", "null");
        parameter("mode", "null");
        parameter("maybe", "null");
        parameter("literal_null", R"("null")");
        parameter("plain_null", "null");
        parameter("plain_quoted", R"("null")");
        parameter("optional_quoted", R"(  "keep"  )");
        parameter("optional_id", "00042");
        parameter("empty", "");
        parameter("padded_null", " null ");
        parameter("permissive", "free text");
        parameter("long", code);
        token("</function>\n");
        token("</tool_call>");
        result.reason = "stop";
        return result;
    }
    if (prompt == "tools" || prompt == "single" || prompt == "truncated") {
        check(req.tools.size() == 1, "tool definition");
        if (prompt == "single") check(req.messages.front().role == "system", "missing tool instruction");
        for (int i = 0; i < (prompt == "single" ? 1 : 2); ++i) {
            token("<tool_call>");
            token("\n<func");
            token("tion=write>\n<parameter=code>\n");
            for (std::size_t at = 0; at < code.size(); at += 37)
                token(std::string_view(code).substr(at, 37));
            if (prompt == "truncated") { result.reason = "length"; return result; }
            token("\n</param");
            token("eter>\n<parameter=n>\n");
            token(std::to_string(i));
            token("\n</parameter>\n<parameter=label>\nTrue\n</parameter>\n<parameter=logs>\n");
            token(i ? "False" : "True");
            token("\n</parameter>\n</function>\n");
            token("</tool_call>");
            token("\n");
        }
        if (prompt == "single") {
            token("  ");
            token("done");
            token("\n  ");
            token("now");
        }
        result.reason = "stop";
        return result;
    }
    if (req.messages.back().role == "tool") {
        auto history = ae::qwen::ordered_history(req.messages);
        if (history.front()->content == "single")
            check(history.size() == 3 && history[1]->content == "  done\n  now" && history[2]->content == "first",
                  "tool replay lost trailing text");
        else check(history.size() == 4 && history[1]->reasoning == "scratch" && history[2]->content == "first",
                   "history replay");
        const auto& args = history[1]->tool_calls.at(0).arguments;
        check(args.size() == 4 && args.at(1).first == "n", "tool replay changed argument order");
    }
    if (req.sampling.format != ae::OutputFormat::text) {
        check(req.tools.empty(), "disabled tools reached the model");
        token(req.sampling.format == ae::OutputFormat::json_object ? "{}" : "[]");
        result.reason = "stop";
        return result;
    }
    token("\xe9");
    token("\x80\x86");
    token("熵");
    result.prompt_tokens = 19;
    result.cached_tokens = 12;
    result.repaired = 3;
    result.prompt_ms = 7;
    result.first_ms = 8;
    result.decode_ms = 30;
    result.reason = req.max_tokens == 3 ? "length" : "stop";
    return result;
}

void typed_tool_arguments(const auto& post, const std::string& model) {
    // Prove the decoder emits text before seeing the end of the parameter.
    // A later SSE writer can split a fully buffered argument, which would not
    // itself demonstrate incremental parsing.
    {
        ae::server::detail::ToolDecoder decoder;
        const Json schemas = Json::parse(R"({"write":{"type":"object","properties":{
            "text":{"anyOf":[{"type":"string"},{"type":"null"}]}}}})");
        const std::string long_text(200, 'x');
        decoder.push("<function=write>\n<parameter=text>\n", schemas);
        decoder.push(long_text, schemas);
        check(decoder.arguments.find(std::string(128, 'x')) != decoder.arguments.npos,
              "long nullable text buffered until close");
        decoder.push("\n</parameter>\n</function>", schemas);
        decoder.push("</tool_call>", schemas);
        check(Json::parse(decoder.arguments)["text"] == long_text, "long nullable text was altered");
    }
    const auto schema = Json::parse(R"({
        "type":"object", "additionalProperties":false,
        "$defs":{
            "Config":{"type":"object","additionalProperties":false,
                "properties":{"workers":{"type":"integer"}},"required":["workers"]},
            "ConfigAlias":{"$ref":"#/$defs/Config"},
            "Mode":{"type":"string","enum":["fast","safe"]},
            "OptionalText":{"anyOf":[{"type":"string"},{"type":"null"}]}
        },
        "properties":{
            "direct":{"$ref":"#/$defs/Config"},
            "nested":{"anyOf":[{"$ref":"#/$defs/ConfigAlias"},{"type":"null"}]},
            "missing":{"anyOf":[{"type":"null"},{"$ref":"#/$defs/Config"}]},
            "mode":{"anyOf":[{"$ref":"#/$defs/Mode"},{"type":"null"}]},
            "maybe":{"$ref":"#/$defs/OptionalText"},
            "literal_null":{"anyOf":[{"type":"string"},{"type":"null"}]},
            "plain_null":{"type":"string"}, "plain_quoted":{"type":"string"},
            "optional_quoted":{"$ref":"#/$defs/OptionalText"},
            "optional_id":{"$ref":"#/$defs/OptionalText"},
            "empty":{"$ref":"#/$defs/OptionalText"},
            "padded_null":{"$ref":"#/$defs/OptionalText"},
            "permissive":{"type":"string"},
            "long":{"$ref":"#/$defs/OptionalText"}
        },
        "required":["direct","nested","missing","mode","maybe","literal_null","plain_null",
                    "plain_quoted","optional_quoted","optional_id","empty","padded_null","permissive","long"]
    })");
    const Json expected{{"direct", {{"workers", 3}}}, {"nested", {{"workers", 4}}},
                        {"missing", nullptr}, {"mode", nullptr}, {"maybe", nullptr},
                        {"literal_null", "null"}, {"plain_null", "null"}, {"plain_quoted", R"("null")"},
                        {"optional_quoted", R"(  "keep"  )"}, {"optional_id", "00042"},
                        {"empty", ""}, {"padded_null", " null "}, {"permissive", "free text"}, {"long", code}};
    for (bool strict : {false, true}) {
        Json fn{{"name", "configure"}, {"strict", strict}, {"parameters", schema}};
        if (!strict) {
            auto& props = fn["parameters"]["properties"];
            props["literal_null"] = {{"type", {"string", "null"}}};
            props["permissive"] = {{"anyOf", Json::array({Json::object(), Json{{"type", "object"}}})}};
        }
        Json chat{{"model", model}, {"reasoning_effort", "off"},
                  {"messages", {{{"role", "user"}, {"content", "typed-tool"}}}},
                  {"tools", {{{"type", "function"}, {"function", fn}}}}};
        fn["type"] = "function";
        Json responses{{"model", model}, {"input", "typed-tool"}, {"tools", {fn}},
                       {"reasoning", {{"effort", "off"}}}};
        for (auto request : {chat, responses}) {
            const bool is_chat = request.contains("messages");
            const Json result = Json::parse(post(request));
            const Json& args = is_chat ? result["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
                                       : result["output"][0]["arguments"];
            check(Json::parse(args.get<std::string>()) == expected, "typed tool argument values");

            auto replay = request;
            replay["tool_choice"] = "none";
            const auto key = is_chat ? "messages" : "input";
            if (is_chat) {
                const auto& msg = result["choices"][0]["message"];
                replay[key].push_back(msg);
                replay[key].push_back({{"role", "tool"}, {"content", "ok"},
                                       {"tool_call_id", msg["tool_calls"][0]["id"]}});
            } else {
                replay[key] = Json::array({{{"role", "user"}, {"content", "typed-tool"}}});
                for (const auto& item : result["output"]) replay[key].push_back(item);
                replay[key].push_back({{"type", "function_call_output"}, {"output", "ok"},
                                       {"call_id", result["output"][0]["call_id"]}});
            }
            replay[key].push_back({{"role", "user"}, {"content", "typed-replay"}});
            post(replay);
            replay[key].back()["content"] = "typed-replay-legacy";
            auto changed = replay;
            Json& def = is_chat ? changed["tools"][0]["function"] : changed["tools"][0];
            def["parameters"]["properties"]["literal_null"] = {{"type", "string"}};
            post(changed);
            replay.erase("tools");
            post(replay);

            request["stream"] = true;
            std::istringstream events(post(request));
            std::string line, arguments;
            bool completed = false, streamed_long = false;
            while (std::getline(events, line)) if (line == "data: [DONE]") completed = true;
            else if (line.starts_with("data: {")) {
                const auto e = Json::parse(line.substr(6));
                if (is_chat) {
                    const auto& delta = e["choices"][0]["delta"];
                    if (delta.contains("tool_calls")) {
                        const auto& part = delta["tool_calls"][0]["function"];
                        if (part.contains("arguments")) arguments += part["arguments"].get<std::string>();
                    }
                } else if (e["type"] == "response.function_call_arguments.delta")
                    arguments += e["delta"].get<std::string>();
                else if (e["type"] == "response.function_call_arguments.done")
                    check(e["arguments"] == arguments, "typed tool argument event mismatch");
                else if (e["type"] == "response.completed")
                    completed = e["response"]["output"][0]["arguments"] == arguments;
                // The long nullable text must not wait until the whole value
                // has finished before it can emit an argument delta.
                if (arguments.find(std::string(128, ' ')) != arguments.npos &&
                    arguments.find("# next line") == arguments.npos) streamed_long = true;
            }
            check(completed && streamed_long && Json::parse(arguments) == expected, "typed tool streaming parity");
        }
        auto missing_ref = chat;
        missing_ref["tools"][0]["function"]["parameters"]["properties"]["nested"]["anyOf"][0]["$ref"] =
            "#/$defs/MissingConfig";
        const auto err = Json::parse(post(missing_ref, strict ? 400 : 502));
        check(err["error"]["code"] == (strict ? "invalid_request" : "invalid_tool_call"),
              "unresolved tool ref must not become literal text");
    }
}

void tool_choices(const auto& post, Json chat, Json responses) {
    auto& prompt = chat["messages"][0]["content"];
    prompt = "test";
    chat["response_format"] = {{"type", "json_array"}};
    post(chat, 400);
    chat["tool_choice"] = "none";
    check(Json::parse(post(chat))["choices"][0]["message"]["content"] == "[]", "disabled Chat tools");
    chat.erase("response_format");
    chat["tool_choice"] = "required";
    check(Json::parse(post(chat, 502))["error"]["code"] == "missing_tool_call", "missing required call");
    chat["stream"] = true;
    const auto error = post(chat);
    check(error.find("missing_tool_call") != error.npos && error.find("[DONE]") == error.npos,
          "required call failure ended as successful stream");
    chat["stream"] = false;
    prompt = "truncated";
    check(Json::parse(post(chat))["choices"][0]["finish_reason"] == "length", "required call truncation");
    prompt = "tools";
    check(Json::parse(post(chat))["choices"][0]["message"]["tool_calls"].size() == 2, "required parallel calls");

    chat["tools"].push_back({{"type", "function"}, {"function", {{"name", "other"}}}});
    chat["tool_choice"] = {{"type", "function"}, {"function", {{"name", "write"}}}};
    check(Json::parse(post(chat, 502))["error"]["code"] == "unexpected_tool_call", "extra named call");
    prompt = "single";
    auto named = Json::parse(post(chat))["choices"][0]["message"];
    check(named["tool_calls"].size() == 1 && named["tool_calls"][0]["function"]["name"] == "write" &&
          named["content"] == "  done\n  now", "Chat named function and text");
    chat["tool_choice"]["function"]["name"] = "missing";
    post(chat, 400);
    chat["tool_choice"] = {{"type", "function"}, {"name", "write"}};
    post(chat, 400);
    chat["tool_choice"] = "required";
    chat["tools"] = Json::array();
    post(chat, 400);
    chat.erase("tools");
    post(chat, 400);

    responses["input"] = "single";
    responses["reasoning"] = {{"effort", "off"}};
    responses["tools"].push_back({{"type", "function"}, {"name", "other"}});
    responses["tool_choice"] = {{"type", "function"}, {"name", "other"}};
    responses["stream"] = true;
    const auto wrong = post(responses);
    check(wrong.find("invalid_tool_call") != wrong.npos && wrong.find("response.completed") == wrong.npos &&
          wrong.find("response.output_item.added") == wrong.npos, "stream exposed a disallowed function");
    responses["stream"] = false;
    responses["tool_choice"]["name"] = "write";
    const auto result = Json::parse(post(responses));
    check(result.at("tools") == responses["tools"] && result.at("tool_choice") == responses["tool_choice"] &&
          result.at("parallel_tool_calls") == false, "Responses tool options");
    const auto& output = result.at("output");
    check(output.size() == 2 && output[0]["type"] == "function_call" && output[1]["type"] == "message" &&
          output[1]["content"][0]["text"] == "  done\n  now",
          "Responses text after function call");
    auto& items = responses["input"];
    items = {{{"role", "user"}, {"content", "single"}}};
    for (const auto& item : output) items.push_back(item);
    responses["tool_choice"] = "none";
    responses["text"] = {{"format", {{"type", "json_object"}}}};
    post(responses, 400);
    items.push_back({{"type", "function_call_output"}, {"call_id", output[0]["call_id"]}, {"output", "first"}});
    check(Json::parse(post(responses))["output"][0]["content"][0]["text"] == "{}", "disabled Responses tools");
    responses["tool_choice"] = "auto";
    post(responses, 400);
    responses["tool_choice"] = "none";
    items.back()["call_id"] = "wrong";
    post(responses, 400);
}
}

void observations() {
    ae::server::detail::Observations totals;
    ae::qwen::Completion r;
    r.generated = {1, 2, 3};
    r.prompt_tokens = 512;
    r.prompt_ms = 4;
    r.first_ms = 5;
    r.decode_ms = 8;
    r.proposed = 2;
    r.accepted = r.lookup_proposed = 1;
    r.note_verification(3);
    r.expert_bytes = 1ULL << 33;
    r.expert_prefill = 256;
    r.host_experts.experts = 11;
    r.host_experts.rows = 20;
    r.host_experts.wire = 1ULL << 32;
    for (auto reason : {"cancelled", "error"}) {
        r.reason = reason;
        totals.add(r);
    }
    r.reason = "length";
    for (auto ms : {0., std::numeric_limits<double>::infinity()}) {
        r.decode_ms = ms;
        totals.add(r);
    }
    check(totals.report() == Json::object(), "incomplete observations");
    r.decode_ms = 8;
    totals.add(r);
    r.reason = "tool_calls";
    --r.prompt_tokens;
    totals.add(r);
    r.reason = "stop";
    r.cached_tokens = 4096;
    r.prompt_tokens += r.cached_tokens;
    totals.add(r);
    ++r.prompt_tokens;
    totals.add(r);
    const auto report = totals.report();
    check(report.at("cold_long").at("fresh_tokens") == 512 && report.at("cold_short").at("fresh_tokens") == 511 &&
          report.at("follow_short").at("fresh_tokens") == 511 && report.at("follow_long").at("fresh_tokens") == 512,
          "observation buckets must use uncached input");
    const auto& b = report.at("cold_long");
    check(b.at("loads") == 1 && b.at("initial_first_ms") == 5 && b.at("initial_decode_ms") == 8 &&
          report.at("follow_long").at("loads") == 0, "first usable request follows the account across buckets");
    check(b.at("proposed") == 2 && b.at("accepted") == 1 && b.at("lookup_proposed") == 1 &&
          b.at("lookup_accepted") == 0 && b.at("verified_batches") == 1 && b.at("verified_rows") == 3 &&
          b.at("expert_h2d_bytes") == (1ULL << 33) && b.at("expert_prefill_bytes") == 256 &&
          b.at("expert_cpu_prefill") == 11 && b.at("expert_cpu_wire_bytes") == (1ULL << 32),
          "verification and expert observations");
}

void draft_cost() {
    ae::draft::RecordDraft records;
    const int digits[]={91,82,63,14,59,21,66,57,78,39};
    const int series[]={82,1,2,3,4,5,6,7, 63,1,2,3,4,5,6,7, 14,1,2,3,4,5,6,7};
    auto next=records.propose(series,digits);
    check(next.size()==7 && next.front()==59 && next.back()==6, "counter uses token IDs as numbers");
    records.observe(25,1);
    check(records.propose(series,digits).empty(), "rejected record retried immediately");

    ae::draft::ColumnDraft columns(1,digits);
    ae::draft::Proposals drafts(1,digits,nullptr,false);
    std::vector<int> rows{777};
    for (int i=7;i<=9;++i) rows.insert(rows.end(),{digits[9],digits[i],1,2,3,4,5,6});
    const int expected[]={digits[1],digits[0],digits[0],1,2,3,4};
    check(std::ranges::equal(drafts.propose(rows,7,true,false),expected),
          "column draft failed decimal carry at a field boundary");
    rows.push_back(digits[1]);
    auto suffix=columns.propose(rows,7);
    check(suffix.size()==7 && suffix[0]==digits[0] && suffix[1]==digits[0] && suffix[2]==1,
          "column draft replayed a committed digit");
    check(columns.propose(rows,6).empty(),"column draft exceeded the remaining budget");

    ae::draft::VerifyWidth width;
    check(width.choose()==8,"missing full-window calibration");
    width.observe(8,2,12);
    check(width.choose()==4,"missing short-window calibration");
    width.observe(4,2,9);
    check(width.choose()==4,"lost cheaper short window");
    for (int i=0;i<2;++i) width.observe(4,4,9);
    check(width.choose()==8,"full short windows never probed longer proposals");
    width.observe(8,8,12);
    width.observe(8,8,12);
    check(width.choose()==8,"ignored useful second half");

    ae::draft::DraftYield yield;
    ae::draft::DraftYield::Margins weak{},strong{};
    strong.fill(6);
    for (int i=0;i<12;++i) {
        yield.observe(weak,0,8);
        yield.observe(strong,7,8);
    }
    check(yield.choose(weak,width)==4 && yield.choose(strong,width)==8 &&
          yield.bins[0].trials==12,"invalid draft prefix calibration");
    width.observe(2,1,6);
    check(yield.select(weak,width,8)==2 && yield.select(strong,width,8)==8 &&
          yield.select(strong,width,7)==4 && yield.select(strong,width,3)==2,
          "variable trial exceeded budget or ignored measured cost");

    ae::draft::WindowSchedule windows;
    ae::draft::BlockSchedule gate;
    gate.sample(0,3);
    check(!gate.promising(),"parallel probe on a failing native prefix");
    for (int i=0;i<4;++i) gate.sample(3,3);
    check(gate.promising(),"native recovery failed to reopen parallel proposals");
    gate.start(0,false);
    check(gate.promising(),"AR inherited a previous request's native history");

    ae::draft::BlockSchedule ar;
    using Backoff=ae::draft::WindowSchedule::Backoff;
    ar.fallback(24,4);
    windows.observe(ar,4,1,2,110,8,Backoff::adaptive);
    check(!ar.pauses && windows.width.choose()==4 && ar.parallel_ms==110,
          "charged cold proposal to steady state");
    windows.observe(ar,6,0,1,40,4,Backoff::adaptive);
    check(!windows.width.short_ms,"charged short graph capture to steady state");
    for (unsigned i=0;i<6;++i) {
        const auto rows=windows.width.choose();
        windows.observe(ar,7+i,0,1,rows==4 ? 11 : 13,rows,Backoff::adaptive);
    }
    check(ar.pauses==1 && ar.retry==25 && ar.committed==9,"missed bounded AR recovery");
    for (unsigned i=0;i<8;++i) windows.observe(ar,25+2*i,1,2,10,4,Backoff::adaptive);
    check(ar.pauses==1 && windows.width.choose()==4,"rejected profitable short windows");

    ae::draft::BlockSchedule blocks;
    blocks.observe(19,0,1);
    blocks.observe(20,1,2);
    check(!blocks.ready(53,8) && blocks.ready(54,8) && !blocks.ready(54,7),
          "parallel retry lost track of committed tokens");
    check(blocks.through==20 && blocks.accepted==1 && blocks.proposed==14,
          "parallel draft counted unverified positions");
    blocks.start(100,false);
    check(!blocks.ready(103,8) && blocks.ready(104,8),"missing autoregressive calibration");
    blocks.fallback(16,4);
    for (unsigned i=0;i<8;++i) blocks.observe(104+2*i,1,2,6);
    check(blocks.ready(120,8) && blocks.saved_ms==16 && !blocks.pauses,
          "low acceptance silenced a profitable parallel draft");
    blocks.start(100,true);
    blocks.fallback(6,1);
    blocks.fallback(6,5);
    blocks.observe(112,7,8,28);
    check(blocks.fallback_ms==2 && blocks.saved_ms==-12 && blocks.pauses==1 &&
          !blocks.ready(239,8) && blocks.ready(240,8),
          "expensive full acceptance failed to trigger cost-based backoff");

    ae::draft::DraftCost slow, fast;
    ae::draft::PrefixConfidence prefix;
    prefix.append(.75f,0,0);
    for (unsigned i=0;i<8;++i) {
        slow.record(1,1,1,4,prefix);
        slow.record(2,2,1,6,prefix);
        fast.record(1,1,1,4,prefix);
        fast.record(2,2,2,5,prefix);
    }
    check(fast.extend(1,prefix), "profitable draft stopped");
    for (unsigned i=0;i<8;++i) check(slow.extend(1,prefix)==(i==7), "draft probe cadence");
    prefix.bands[0]=9;
    check(slow.extend(1,prefix) && slow.widths[1].skipped==7, "unseen confidence bucket blocked");

    ae::draft::DraftCost balanced;
    check(!balanced.third(.7f) && !balanced.comparing,"low-confidence draft entered the cost comparison");
    for (int i=0;i<8;++i) {
        const bool wider=balanced.third(.99f);
        check(wider==(i>=4),"missing paired draft warmup");
        const unsigned n=wider ? 3 : 2;
        balanced.record(n,n,n,wider ? 7.0 : 6.0,prefix);
    }
    check(balanced.third(.99f),"productive third draft rejected");
    balanced.record(3,2,1,13.0,prefix);
    check(!balanced.third(.99f),"discarded third draft was free");

    ae::draft::DraftDepth depth;
    for (unsigned i=0;i<16;++i) depth.observe(1,2);
    check(depth.next()==2, "strong first guesses did not enable pairs");
    prefix.bands[0]=7;
    auto shortened=[&](unsigned kept) {
        for (unsigned i=0;i<16;++i) depth.observe(slow.extend(1,prefix)?2:1,kept);
    };
    shortened(2);
    check(depth.next()==2, "vetoed second guesses counted as misses");
    shortened(1);
    check(depth.next()==0, "vetoes hid failed first guesses");
    for (unsigned i=0;i<16;++i) depth.observe(0,1);
    check(depth.next()==1, "drafting did not resume after cooldown");
}

void draft_yield() {
    ae::draft::DraftCost cost;
    ae::draft::PrefixConfidence weak,strong;
    weak.append(.75f,0,0);
    strong.append(.95f,0,0);
    for (int i=0;i<8;++i) {
        cost.record(1,1,0,5,weak);
        cost.record(2,2,1+(i%4==0),6.5,weak);
        cost.record(2,2,2,6.5,strong);
    }
    check(cost.extend(1,weak),"legacy width price changed");
    // A fast native path makes the same weak continuation uneconomical.
    for (int i=0;i<8;++i) cost.yield.observe(false,3,3,6);
    check(cost.extend(1,strong) && !cost.extend(1,weak),"ignored delivered token price");
    cost.yield.observe(true,8,4,12);
    check(cost.yield.probes && cost.yield.unit==2,"costly copy inflated native price");
    cost.yield.observe(true,3,3,5);
    check(!cost.yield.probes,"successful short copy did not restore width");
    cost.yield.observe(true,8,1,10);
    for (int i=0;i<4;++i) cost.yield.observe(true,3,1,5);
    check(!cost.yield.probes,"copy backoff prevented exploration");
}

void bunny_recipes() {
    using namespace ae::bunny;
    ae::Host host{};
    host.devices.push_back({3,89});
    ae::Model m;
    auto& file=m.parts.emplace_back();
    file.meta={{"general.architecture","qwen4exp"},{"qwen4exp.block_count","41"}};
    file.tensors.push_back({"blk.40.nextn.hnorm.weight"});
    ae::Request request;
    request.context=8192;
    request.parallel=4;
    request.matmul=ae::MatmulMode::guarded;
    ae::Limits limits;
    limits.cores=8;
    limits.pinned=uint64_t{26}<<30;
    auto axes=capabilities(m,host,limits,request);
    check(parse_recipe("v2",axes)==Json::object(), "empty Bunny recipe changed");
    auto actions=parse_recipe("v2:batch=verify,lookup=7,mtp=auto,window=4096",axes);
    ae::Tuning tune;
    apply_recipe(actions,request,tune);
    check(request.batch_verify && request.batch_decode && request.adaptive_mtp && request.mtp==2 &&
          request.lookup==7 && request.window==4096 && request.matmul==ae::MatmulMode::guarded &&
          !tune.batch && !tune.mtp && !tune.window && !tune.lookup, "Bunny recipe drift");
    for (auto bad:{"v2:","v2:mtp=2,mtp=1","v2:mtp=cost","v2:window=512,lookup=7","v2:window=0512",
                  "v2:lookup=7,","v2:matmul=fast","v2:gpu=0","v2:codec=mapped","v2:kv=fit"}) {
        try { parse_recipe(bad,axes); }
        catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error(bad);
    }
    ae::Request solo;
    axes=capabilities(m,host,limits,solo);
    apply_recipe(parse_recipe("v2:mtp=cost",axes),solo,tune);
    check(solo.mtp_cost && solo.adaptive_mtp && solo.mtp==2, "cost recipe ignored");
    apply_recipe(parse_recipe("v2:codec=mapped,cpu_experts=4,lookup=0,mtp=0",axes),solo,tune);
    check(solo.cpu_experts==4 && !solo.mtp && !solo.lookup, "host assist recipe ignored");
    for (auto math:{ae::MatmulMode::guarded,ae::MatmulMode::staged}) {
        ae::Request boost;
        boost.matmul=math;
        auto cards=host;
        if (math==ae::MatmulMode::staged) cards.devices.front().sm=70;
        else cards.devices.push_back({1,70});
        auto menu=capabilities(m,cards,limits,boost);
        check(menu.contains("stream_owner")==(cards.devices.size()==2), "Boost streamed owner menu");
        apply_recipe(parse_recipe("v2:codec=mapped,cpu_experts=4,lookup=0,mtp=2",menu),boost,tune);
        check(boost.cpu_experts==4 && boost.mtp==2 && !boost.lookup &&
              boost.matmul==math && !boost.adaptive_mtp, "Boost host control changed verification or precision");
        apply_recipe(parse_recipe("v2:codec=mapped,cpu_experts=4,lookup=0,mtp=auto",menu),boost,tune);
        check(boost.cpu_experts==4 && boost.mtp==2 && boost.adaptive_mtp && !boost.mtp_cost &&
              !boost.lookup && !tune.mtp && !tune.lookup, "Boost host control lost adaptive verification");
        for (auto bad:{"v2:codec=mapped,cpu_experts=4,lookup=7,mtp=auto",
                       "v2:codec=mapped,cpu_experts=4,lookup=0,mtp=cost"}) {
            try { apply_recipe(parse_recipe(bad,menu),boost,tune); }
            catch (const std::invalid_argument&) { continue; }
            throw std::runtime_error(bad);
        }
    }
    ae::Request grant;
    grant.context=8192;
    for (auto raw:{ae::qwen::KvFormat::i8,ae::qwen::KvFormat::f16}) {
        grant.kv_format=raw;
        try { capabilities(m,host,limits,grant); }
        catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("Bunny accepted a raw KV override");
    }
    grant.kv_format=ae::qwen::KvFormat::fit_i8;
    axes=capabilities(m,host,limits,grant);
    check(axes.at("kv")==Json::array({"f32","fit-i8"}), "Bunny expanded the KV grant");
    for (auto control:{"v2","v2:window=512","v2:kv=f32"}) {
        auto trial=grant;
        apply_recipe(parse_recipe(control,axes),trial,tune);
        check(trial.kv_format==ae::qwen::KvFormat::f32, "Bunny compressed the FP32 control");
    }
    apply_recipe(parse_recipe("v2:kv=fit-i8,window=1024",axes),grant,tune);
    check(grant.kv_format==ae::qwen::KvFormat::fit_i8, "Bunny lost the requested KV policy");
    for (auto bad:{"v2:kv=i8","v2:kv=fit","v2:kv=adaptive","v2:kv=prefix8"}) {
        try { parse_recipe(bad,axes); }
        catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error(bad);
    }
    file.meta={{"general.architecture","qwen35"},{"qwen35.block_count","24"},{"prism.hadamard.version","2"}};
    auto compact=capabilities(m,host,limits,ae::Request{});
    check(compact.size()==1 && compact.at("window")==Json::array({128,256,512}), "Bonsai 2B menu");
    file.meta={{"general.architecture","qwen4exp"},{"qwen4exp.expert_count","512"},
               {"qwen4exp.embedding_length","2560"}};
    host.devices.push_back({1,70});
    limits.gpus={3,1};
    ae::Request flash;
    flash.context=4096;
    flash.flash_draft="example";
    flash.kv_format=ae::qwen::KvFormat::adaptive;
    axes=capabilities(m,host,limits,flash);
    check(axes.at("mtp")==Json::array({"1","2"}), "mixed GPU Flash explicit depth");
    limits.gpus={1,3};
    check(capabilities(m,host,limits,flash).at("mtp")==Json::array({"1"}), "reversed Flash GPU order");
    limits.gpus={3,1};
    check(axes.at("split").front()==2 && axes.at("split").back()==47, "Flash RT split range");
    flash.flash_checkpoint_bytes=512*ae::MiB;
    apply_recipe(parse_recipe("v2:kv=adaptive,split=31",axes),flash,tune);
    check(flash.split==31 && flash.flash_turn_cache && flash.mtp==1 &&
          flash.kv_format==ae::qwen::KvFormat::adaptive, "Flash RT preset");
    host.devices.back().sm=89;
    const auto original_codec=flash.codec_policy;
    apply_recipe(parse_recipe("v2:mtp=2",capabilities(m,host,limits,flash)),flash,tune);
    check(flash.mtp==2 && flash.codec_policy==original_codec, "RT depth changed unrelated codec");
    flash.matmul=ae::MatmulMode::flash_iq;
    axes=capabilities(m,host,limits,flash);
    check(axes.at("codec")==Json::array({"phase"}) && axes.at("window").front()==512,
          "Flash Boost menu permits an unpacked layout");
    apply_recipe(parse_recipe("v2",axes),flash,tune);
    check(flash.codec_policy==ae::CodecPolicy::phase && flash.sgemm && !tune.sgemm && flash.mtp==1 &&
          flash.kv_format==ae::qwen::KvFormat::f32,
          "Flash Boost empty recipe lost its packed layout");
    apply_recipe(parse_recipe("v2:mtp=auto,window=4096",axes),flash,tune);
    check(flash.mtp==2 && flash.adaptive_mtp && flash.window==4096 &&
          flash.codec_policy==ae::CodecPolicy::phase, "Flash Boost RT candidate changed layout");
    for (auto bad:{"v2:codec=baseline","v2:sgemm=off","v2:window=256","v2:window=8192"}) {
        try { parse_recipe(bad,axes); }
        catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error(bad);
    }
}

void scoped_drafts() {
    ae::draft::ProjectStore owner, other;
    std::array<int, 32> text{};
    for (int i = 0; i < 32; ++i) text[i] = 100 + i;
    auto first = owner.open("lib"), waiting = owner.open("lib");
    first->stage(text);
    owner.publish(*first);
    auto hit = owner.open("lib"), different = owner.open("app");
    check(waiting->snapshot.empty() && different->snapshot.empty() && other.open("lib")->snapshot.empty(),
          "draft escaped the original account, project or admission snapshot");
    auto prefix = std::span(text).first(16);
    auto continuation = hit->propose(prefix, 15);
    check(continuation.size() == 15 && continuation.front() == 116, "missing verified suffix candidate");
    hit->stage(text);
    owner.clear("lib");
    owner.publish(*hit);
    check(waiting->revoked && !different->revoked && hit->propose(prefix, 15).empty() &&
          owner.open("lib")->snapshot.empty(), "late completion restored a cleared draft");
    owner.clear();
    check(different->revoked, "draft survived a model transition");
}

void cold_prompt_handoff() {
    using namespace ae::qwen::detail;
    std::array<int,4096> ids{};
    Lanes lanes(2);
    Lanes::Lease cold(lanes,ids,"a"), writer(lanes,ids,"b");
    const bool burst=!cold.decoding_on_arrival;
    writer.has_decode_peer();
    struct Row { unsigned slot; std::span<const int> input; unsigned count{}; };
    Row row{cold.slot,ids};
    Cohorts<Row,true> batch(4096,64);
    check(!batch.submit(lanes,row,[](auto){},burst,true), "live decoder lost its turn");
    check(batch.submit(lanes,row,[](auto){},burst) && row.count==64, "no sliced fallback");

    // A fresh arrival can pause at layer boundaries without slicing its input.
    const std::atomic<unsigned> arrivals{1};
    auto unexpected=[](auto) { throw std::runtime_error("staged prompt took the uninterruptible path"); };
    auto stage=[&](auto group,Lanes::Turn& turn) {
        check(turn.staged && group.size()==1 && group[0]==&row, "lost the waiting reader");
        turn.requeue(2,false);
    };
    check(batch.submit(lanes,row,unexpected,false,true,stage,&arrivals) && row.count==ids.size(),
          "late prefill was split despite a free window");
}

void prefix_flights() {
    using Flights=ae::qwen::detail::PrefixFlights;
    const std::array ids{1,2,3},different{1,2,4};
    Flights registry;
    Flights::Window producer;
    auto unexpected=[]()->bool { throw std::runtime_error("unrelated windows joined"); };
    {
        ae::qwen::detail::History unowned;
        unowned.prompt.assign(ids.begin(),ids.end());
        check(!unowned.match(ids,""),"unowned history reused");
        Flights::Window a,b;
        check(!a.join(registry,{0,{}},"",ids,0,3,3,unexpected) &&
              !b.join(registry,{1,{}},"",ids,0,3,3,unexpected),"unowned inflight prefix reused");
    }
    check(!producer.join(registry,{0,{}},"a",ids,0,3,3,unexpected),"unexpected producer");
    {
        Flights::Window user,other,offset;
        user.join(registry,{1,{}},"b",ids,0,3,3,unexpected);
        other.join(registry,{2,{}},"a",different,0,3,3,unexpected);
        offset.join(registry,{3,{}},"a",ids,1,2,3,unexpected);
    }
    bool cancelled=false;
    {
        Flights::Window abandoned;
        abandoned.join(registry,{1,{}},"a",ids,0,3,3,[&] {return cancelled=true;});
    }
    check(cancelled,"matching window was not coalesced");
    producer.publish(3,true,true,[](auto...){ throw std::runtime_error("cancelled window still subscribed"); });

    // The producer is already on the third tile. The arriving reader
    // needs all three tiles and still owns its own cache pages.
    Flights::Window ahead,late;
    ahead.join(registry,{0,{}},"a",ids,2,1,1,unexpected);
    const auto n=late.join(registry,{1,{}},"a",ids,0,1,1,[&] {
        ahead.publish(3,true,true,[](auto src,auto dst,unsigned begin,unsigned end) {
            check(src.slot==0 && dst.slot==1 && !begin && end==3,"partial catch-up");
        });
        return false;
    });
    check(n==3,"late request did not inherit its full prefix");
}

void verified_prefix() {
    struct Tokens { bool is_stop(int id) const { return id==99; } };
    using Path=std::array<int,3>;
    ae::qwen::Completion stats;
    auto run=[&](Path input,Path target,bool lookup=false) {
        ae::qwen::detail::Trial trial{};
        trial.copied=lookup;
        trial.commit(target,input,9,stats,Tokens{});
        return trial;
    };
    auto correction=run({10,12,27},{12,21,66},true);
    check(correction.kept==2 && correction.result[1]==21, "rejected draft escaped");
    auto bonus=run({10,12,27},{12,27,66});
    check(bonus.kept==3 && bonus.result[2]==66, "target bonus missing");
    check(run({10,99,27},{99,27,66}).kept==1, "generated past accepted EOS");
    check(stats.joint_proposed==6 && stats.joint_accepted==4 && stats.lookup_accepted==1 &&
          stats.coalesced_tokens==6 && stats.coalesced_rows==54 && stats.repaired==3, "trial accounting");
}

void checkpoint_handoff() {
    ae::server::Options options;
    options.port = 0;
    options.key = "checkpoint-test";
    std::atomic<bool> finish_short{false}, borrower_prefix{false};
    std::atomic<unsigned> turns{0};
    auto until = [](auto ready) {
        for (int i = 0; i < 400; ++i) {
            if (ready()) return;
            std::this_thread::sleep_for(5ms);
        }
        throw std::runtime_error("checkpoint handoff timed out");
    };
    Loopback server(options, [&](const ae::server::Request& req, const ae::qwen::Callbacks& cb) {
        const auto& prompt = req.messages.back().content;
        if (prompt == "first_stream" || prompt == "second_stream") {
            ae::qwen::Completion result;
            cb.on_prefill(10, 0, 10);
            for (unsigned i = 0; i < 2; ++i) {
                check(turns++ == i * 2 + (prompt == "second_stream"), "unexpected stream ran");
                for (int n = 0; n < 8; ++n) {
                    cb.emit("x");
                    result.generated.push_back(1);
                }
                until([&] { return cb.should_pause_decode(unsigned(result.generated.size())); });
                cb.yield();
            }
            result.prompt_tokens = 10;
            result.reason = "stop";
            return result;
        }
        if (prompt == "long") {
            cb.on_prefill(4096, 0, 2048);
            until([&] { return cb.should_pause(2048); });
            cb.yield();
            check(!cb.should_pause(2048), "owner yielded twice");
        } else if (prompt == "short") {
            cb.on_prefill(64, 0, 32);
            check(cb.discard_flash_prefix, "missing Flash prefix hook");
            borrower_prefix = true;
            *cb.discard_flash_prefix = [&] { borrower_prefix = false; };
            until([&] { return finish_short || cb.cancelled(); });
            check(!cb.should_pause(32), "borrower yielded recursively");
        }
        if (cb.cancelled()) {
            ae::qwen::Completion result;
            result.reason = "cancelled";
            return result;
        }
        return generate(req, cb);
    });
    const int port = server.ready.get_future().get();
    httplib::Client client("127.0.0.1", port);
    client.set_bearer_token_auth(options.key);
    auto post = [&](std::string text, int limit) {
        return std::async(std::launch::async, [&, text = std::move(text), limit] {
            httplib::Client worker("127.0.0.1", port);
            worker.set_bearer_token_auth(options.key);
            Json j{{"model", options.model}, {"input", text}, {"max_output_tokens", limit}};
            return Json::parse(body(worker.Post("/v1/responses", j.dump(), "application/json")));
        });
    };
    auto where = [&](size_t count, const char* first, const char* last) {
        Json jobs;
        until([&] {
            jobs = Json::parse(body(client.Get("/v1/requests")))["requests"];
            return jobs.size() == count && jobs.front()["status"] == first && jobs.back()["status"] == last;
        });
        return jobs;
    };
    for (bool cancel_owner : {false, true}) {
        finish_short = false;
        auto owner = post("long", 256);
        where(1, "running", "running");
        std::future<Json> other;
        if (!cancel_owner) {
            other = post("large", 129); // Over budget even at the head of the queue.
            where(2, "running", "queued");
        }
        auto guest = post("short", 128);
        if (cancel_owner) {
            where(2, "paused", "running");
            other = post("later", 8); // Cannot preempt the borrower.
        }
        auto jobs = where(3, "paused", cancel_owner ? "queued" : "running");
        auto stats = Json::parse(body(client.Get("/v1/stats")));
        check(stats["active"] == 1 && stats["queued"] == 2, "paused slot counted twice");
        const auto id = (cancel_owner ? jobs.front() : jobs.back())["id"].get<std::string>();
        body(client.Post("/v1/requests/" + id + "/cancel"), 202);
        if (cancel_owner) {
            where(3, "cancelling", "queued");
            finish_short = true;
        }
        auto quick = guest.get(), resumed = owner.get(), last = other.get();
        check(quick["status"] == (cancel_owner ? "completed" : "cancelled"), "borrower cancellation");
        check(borrower_prefix == cancel_owner, "borrower prefix disagrees with its final status");
        check(resumed["status"] == (cancel_owner ? "cancelled" : "completed"), "owner cancellation");
        check(last["status"] == "completed", "queued request lost");
        auto recent = Json::parse(body(client.Get("/v1/requests")))["recent"];
        check(recent[0]["id"] == last["id"] && recent[1]["id"] == resumed["id"] &&
              recent[2]["id"] == quick["id"], "slot not restored to owner first");
    }
    auto first = post("first_stream", 64);
    where(1, "running", "running");
    auto second = post("second_stream", 64);
    check(first.get()["usage"]["output_tokens"] == 16 && second.get()["usage"]["output_tokens"] == 16
          && turns == 4, "decode handoff lost a turn");
    server.stop();
}

void duet_handoff() {
    ae::server::Options options;
    options.port = 0;
    options.key = "duet-owner";
    options.clients["guest"] = "duet-guest";
    options.control_key = "duet-admin";
    options.set_loaded = [](bool) {};
    options.count_input = [](const auto&) { return 3u; };
    std::atomic<bool> drained{false}, restored{false};
    std::atomic<bool> offered{false}, withdrawn{false};
    std::atomic<unsigned> attempts{0};
    auto until = [](auto ready) {
        for (int i = 0; i < 600; ++i) {
            if (ready()) return;
            std::this_thread::sleep_for(5ms);
        }
        throw std::runtime_error("duet handoff timed out");
    };
    auto emit = [](const auto& req, const ae::Callbacks& cb) {
        ae::Completion result;
        result.prompt_tokens = 3;
        cb.on_prefill(3, 0, 3);
        cb.emit(req.messages.back().content);
        result.generated.push_back(1);
        result.reason = "stop";
        return result;
    };
    options.duet = [&](const auto& a, const auto& cb, const ae::Duet& duet) -> ae::Completion {
        auto first = emit(a, cb);
        if (a.principal == "guest") return first; // Ordinary FIFO after a declined claim.
        std::optional<ae::Request> b;
        until([&] { return bool(b = duet.partner()); });
        const unsigned round = ++attempts;
        if (round == 3) {
            check(!duet.partner(), "declined prompt was offered twice");
            return first;
        }
        check(duet.claim(), "missing partner");
        check(a.principal == "local" && b->principal == "guest" && !duet.peer.yield, "wrong duet owner");
        auto second = emit(*b, duet.peer);
        if (round == 1) {
            until(duet.peer.cancelled);
            // Cancellation raced the checkpoint copy after the stop token.
            check(!duet.finish(1, std::move(second)), "cancelled peer published history");
            until([&] { return drained.load(); });
            check(!cb.cancelled(), "peer cancellation leaked");
            cb.emit("-tail");
            first.generated.push_back(2);
            check(duet.finish(0, std::move(first)), "primary completion missing");
        } else {
            // The first guest retires. The next ticket disappears between
            // selection and claim. A third writer must get its own stream.
            check(duet.finish(1, std::move(second)), "initial peer completion missing");
            until([&] { return bool(b = duet.partner()); });
            offered = true;
            until([&] { return withdrawn.load(); });
            check(!duet.claim(), "cancelled candidate claimed");
            until([&] { return bool(b = duet.partner()); });
            check(duet.claim(), "replacement peer missed");
            second = emit(*b, duet.peer);
            until([&] { return duet.short_rows(0) == 3; });
            duet.lend(0);
            check(duet.finish(0, std::move(first)), "primary finished late");
            until([&] { return drained.load(); });
            duet.peer.emit("-tail");
            second.generated.push_back(2);
            check(duet.finish(1, std::move(second)), "peer completion missing");
            until([&] { return restored.load(); });
        }
        return {};
    };
    Loopback server(options, emit);
    const int port = server.ready.get_future().get();
    httplib::Client owner("127.0.0.1", port), guest("127.0.0.1", port);
    owner.set_bearer_token_auth(options.key);
    guest.set_bearer_token_auth(options.clients.at("guest"));
    httplib::Client admin("127.0.0.1", port);
    admin.set_bearer_token_auth(options.control_key);
    auto post = [&](std::string key, std::string text, int limit = 8) {
        return std::async(std::launch::async, [&, key, text, limit] {
            httplib::Client worker("127.0.0.1", port);
            worker.set_bearer_token_auth(key);
            Json j{{"model", options.model}, {"input", text}, {"max_output_tokens", limit}, {"stream", true}};
            return body(worker.Post("/v1/responses", j.dump(), "application/json"));
        });
    };
    for (int round : {1, 2, 3}) {
        drained = false;
        auto first = post(options.key, "left-321");
        until([&] { return Json::parse(body(owner.Get("/health")))["active"] == 1; });
        auto second = post(options.clients.at("guest"), "right-567");
        if (round == 1) {
            Json jobs;
            until([&] {
                jobs = Json::parse(body(guest.Get("/v1/requests")))["requests"];
                return jobs.size() == 1 && jobs[0]["output_tokens"] == 1;
            });
            const auto path = "/v1/requests/" + jobs[0]["id"].get<std::string>() + "/cancel";
            body(owner.Post(path), 404);
            body(guest.Post(path), 202);
        }
        std::string a, b;
        if (round == 2) {
            auto initial = second.get();
            check(initial.find("right-567") != initial.npos && initial.find("response.completed") != initial.npos, "initial peer lost");
            auto dropped = post(options.clients.at("guest"), "not-claimed");
            until([&] { return offered.load(); });
            const auto queued = Json::parse(body(guest.Get("/v1/requests")))["requests"];
            check(queued.size() == 1, "replacement ticket missing");
            body(guest.Post("/v1/requests/" + queued[0]["id"].get<std::string>() + "/cancel"), 202);
            check(dropped.get().find("response.cancelled") != std::string::npos, "waiting cancellation lost");
            withdrawn = true;
            second = post(options.clients.at("guest"), "next-789");
            until([&] { return Json::parse(body(owner.Get("/health")))["active"] == 2; });
            check(post(options.key, "borrowed", 1).get().find("borrowed") != std::string::npos, "short visitor lost");
            a = first.get();
            drained = true;
            b = second.get();
            // Both accounts are settled, but the submitter is still restoring.
            const auto hold = Json::parse(body(owner.Get("/health")));
            check(hold["active"] == 0 && hold["queued"] == 0 && hold["counting"] == 0 &&
                  hold["submitting"] == 1, "missing duet restore hold");
            body(admin.Post("/v1/admin/unload"), 409);
            auto later = post(options.key, "later", 1);
            until([&] { return Json::parse(body(owner.Get("/health")))["queued"] == 1; });
            restored = true;
            later.get();
            check(Json::parse(body(owner.Get("/health")))["submitting"] == 0, "duet restore hold leaked");
        } else {
            b = second.get();
            drained = true;
            a = first.get();
        }
        check(a.find("left-321") != a.npos && a.find("right-567") == a.npos &&
              b.find(round == 2 ? "next-789" : "right-567") != b.npos && b.find("left-321") == b.npos,
              "duet streams crossed");
        check(a.find("response.completed") != a.npos && (a.find("-tail") != a.npos) == (round == 1) &&
              (b.find("-tail") != b.npos) == (round == 2) &&
              b.find(round == 1 ? "response.cancelled" : "response.completed") != b.npos, "duet status");
    }
    auto a = Json::parse(body(owner.Get("/v1/stats"))), b = Json::parse(body(guest.Get("/v1/stats")));
    check(attempts == 3 && a["completed"] == 5 && a["output_tokens"] == 6 &&
          b["cancelled"] == 2 && b["completed"] == 3 && b["output_tokens"] == 5, "duet ledger");
    Json plain{{"model", options.model}, {"input", "regular"}, {"max_output_tokens", 8}};
    body(owner.Post("/v1/responses", plain.dump(), "application/json"));
    check(attempts == 3, "buffered HTTP lead waited for peer");
    server.stop();
}

void cpu_precision() {
    using namespace ae;
    server::Options invalid;
    invalid.key = "precision-test";
    invalid.cpu_int8 = true;
    const auto rejected = [&] {
        try { server::validate(invalid); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(rejected(), "CPU INT8 advertised for Qwen4");
    invalid.features = {"qwen3.8-flash-next-q8g", true, true, false, true, true};
    invalid.parallel = 2;
    check(rejected(), "CPU INT8 advertised for multiple lanes");
    invalid.parallel = 1;
    invalid.matmul = MatmulMode::flash_iq;
    check(rejected(), "CPU INT8 advertised with another matrix mode");
    invalid.matmul = MatmulMode::strict;
    invalid.duet = [](const auto&, const auto&, const auto&) { return Completion{}; };
    check(rejected(), "CPU INT8 advertised with duet");
    invalid.duet = {};
    invalid.run_replica = [](const auto&, const auto&, int&) { return Completion{}; };
    check(rejected(), "CPU INT8 advertised with replicas");

    for (bool enabled : {false, true}) {
        server::Options options;
        options.port = 0;
        options.model = "flash-precision";
        options.features = invalid.features;
        options.key = "precision-owner";
        options.control_key = "precision-admin";
        options.cpu_int8 = enabled;
        std::atomic<bool> loaded{true};
        options.set_loaded = [&](bool load) { loaded = load; };
        Loopback loopback(options, [&](const server::Request& req, const Callbacks& cb) {
            check(loaded && !req.native().cpu_int8, "client altered loaded precision");
            return generate(req, cb);
        });
        const auto port = loopback.ready.get_future().get();
        httplib::Client client("127.0.0.1", port), admin("127.0.0.1", port);
        client.set_bearer_token_auth(options.key);
        admin.set_bearer_token_auth(options.control_key);
        const auto discovery = [&] {
            const auto model = Json::parse(body(client.Get("/v1/models")))["data"][0];
            check(model["cpu_int8"] == enabled && model["matmul"] == (enabled ? "cpu-int8" : "strict"),
                  "Flash CPU precision discovery");
        };
        Json chat{{"model", options.model}, {"messages", {{{"role", "user"}, {"content", "test"}}}}};
        auto post = [&](const Json& request, int expected = 200) {
            body(client.Post("/v1/chat/completions", request.dump(), "application/json"), expected);
        };
        discovery();
        auto override = chat;
        override["cpu_int8"] = !enabled;
        post(override, 400);
        override = chat;
        override["matmul"] = enabled ? "strict" : "cpu-int8";
        post(override, 400);
        post(chat);
        body(admin.Post("/v1/admin/unload"));
        check(!loaded, "precision runtime was not unloaded");
        discovery();
        post(chat, 503);
        body(admin.Post("/v1/admin/load"));
        check(loaded, "precision runtime was not reloaded");
        discovery();
        post(chat);
        loopback.stop();
    }
}

// A cancellation acknowledged before release wins even when a tool decoder
// has already rejected a name. Only close items the client actually saw.
void cancel_tool_stream() {
    ae::server::Options options;
    options.port = 0;
    options.key = "tool-owner";
    std::atomic<int> port{};
    Loopback server(options, [&](const ae::server::Request& req, const ae::Callbacks& cb) {
        const auto& prompt = req.messages.back().content;
        if (prompt == "prefix") cb.emit("hello");
        cb.emit("<tool_call>");
        cb.emit(prompt == "published" ? "<function=read>" : "<function=unknown>");
        httplib::Client control("127.0.0.1", port.load());
        control.set_bearer_token_auth(options.key);
        body(control.Post("/v1/requests/" + req.id + "/cancel"), 202);
        return ae::Completion{};
    });
    port = server.ready.get_future().get();
    httplib::Client client("127.0.0.1", port.load());
    client.set_bearer_token_auth(options.key);
    const Json tool{{"type", "function"}, {"name", "read"}, {"parameters", {{"type", "object"}}}};
    for (std::string prompt : {"empty", "prefix", "published"}) {
        Json input{{"model", options.model}, {"input", prompt}, {"stream", true}, {"tools", Json::array({tool})}};
        std::istringstream frames(body(client.Post("/v1/responses", input.dump(), "application/json")));
        Json terminal;
        unsigned added = 0, done = 0;
        for (std::string line; std::getline(frames, line);) if (line.starts_with("data: {")) {
            terminal = Json::parse(line.substr(6));
            added += terminal.at("type") == "response.output_item.added";
            done += terminal.at("type") == "response.output_item.done";
        }
        const auto& items = terminal.at("response").at("output");
        check(terminal.at("type") == "response.cancelled" && added == done && done == items.size() &&
              done == (prompt == "empty" ? 0 : 1), "cancelled stream closed an unpublished item");
        if (prompt == "prefix")
            check(items[0].at("type") == "message" && items[0].at("status") == "completed" &&
                  !items[0].contains("arguments"), "cancelled tool corrupted the preceding message");
        if (prompt == "published")
            check(items[0].at("type") == "function_call" && items[0].at("status") == "incomplete",
                  "cancelled tool left an open item");
    }
    server.stop();
}

// Each choice has its own runtime turn, but the HTTP request keeps one
// admission and remains cancellable until all choices have finished.
void multi_choice_handoff() {
    using namespace ae;
    server::Options options;
    options.port = 0;
    options.key = "choice-owner";
    options.clients["guest"] = "choice-guest";
    options.control_key = "choice-admin";
    options.set_loaded = [](bool) {};
    std::atomic<bool> release_first{false}, second_running{false};
    std::atomic<unsigned> cancelled_batch_turns{0};
    std::string cancel_id;
    std::vector<std::string> turns;
    auto until = [](auto ready) {
        for (int i = 0; i < 1000; ++i) {
            if (ready()) return;
            std::this_thread::sleep_for(5ms);
        }
        throw std::runtime_error("multi-choice handoff timed out");
    };
    Loopback loopback(options, [&](const server::Request& req, const Callbacks& cb) {
        const auto& prompt = req.messages.back().content;
        const auto seed = req.sampling.seed;
        Completion result;
        result.reason = "stop";
        if (prompt == "batch") {
            turns.push_back(prompt + std::to_string(seed));
            if (seed == 41) until([&] { return release_first || cb.cancelled(); });
        } else if (prompt == "cancel-batch") {
            ++cancelled_batch_turns;
            if (seed == 70) cancel_id = req.id;
        } else turns.push_back(prompt);
        cb.on_prefill(3, 0, 3);
        result.prompt_tokens = 3;
        result.generated.push_back(1);
        cb.emit("ok");
        if (prompt == "cancel-batch" && seed == 71) {
            second_running = true;
            until([&] { return cb.cancelled(); });
        }
        if (cb.cancelled()) result.reason = "cancelled";
        return result;
    });
    const int port = loopback.ready.get_future().get();
    httplib::Client client("127.0.0.1", port), guest("127.0.0.1", port), admin("127.0.0.1", port);
    client.set_bearer_token_auth(options.key);
    guest.set_bearer_token_auth(options.clients.at("guest"));
    admin.set_bearer_token_auth(options.control_key);
    auto request = [&](std::string prompt, unsigned n, unsigned seed) {
        return Json{{"model", options.model}, {"n", n}, {"seed", seed},
                    {"messages", {{{"role", "user"}, {"content", std::move(prompt)}}}}};
    };
    auto post = [&](Json j, int status = 200) {
        return std::async(std::launch::async, [&, j = std::move(j), status] {
            httplib::Client writer("127.0.0.1", port);
            writer.set_bearer_token_auth(options.key);
            return body(writer.Post("/v1/chat/completions", j.dump(), "application/json"), status);
        });
    };
    auto health = [&] { return Json::parse(body(client.Get("/health"))); };
    auto stats = [&] { return Json::parse(body(client.Get("/v1/stats"))); };
    auto pending = post(request("batch", 2, 41));
    until([&] { return health()["active"] == 1; });
    const auto id = Json::parse(body(client.Get("/v1/requests")))["requests"][0]["id"];
    auto one = post(request("one", 1, 10));
    until([&] { return health()["queued"] == 1; });
    auto two = post(request("two", 1, 20));
    until([&] { return health()["queued"] == 2; });
    body(client.Post("/v1/chat/completions", request("overflow", 1, 0).dump(), "application/json"), 429);
    body(admin.Post("/v1/admin/drain"));
    body(client.Post("/v1/chat/completions", request("late", 1, 0).dump(), "application/json"), 503);
    body(admin.Post("/v1/admin/unload"), 409);
    release_first = true;
    const auto batch = Json::parse(pending.get());
    one.get();
    two.get();
    check(batch["id"] == id && batch["choices"].size() == 2 && batch["choices"][1]["index"] == 1,
          "drain lost an admitted choice");
    check(turns == std::vector<std::string>{"batch41", "one", "two", "batch42"},
          "choice handoff bypassed FIFO or changed seed");
    check(health()["active"] == 0 && health()["queued"] == 0 && stats()["completed"] == 4,
          "completed choice reservation leaked or was counted twice");
    body(admin.Post("/v1/admin/resume"));

    for (bool stream : {false, true}) {
        second_running = false;
        cancelled_batch_turns = 0;
        auto j = request("cancel-batch", 3, 70);
        j["stream"] = stream;
        auto cancelled = post(j, stream ? 200 : 409);
        until([&] { return second_running.load(); });
        // The initial response ID still cancels the whole request while a
        // later candidate owns a different runtime ticket.
        const auto cancel_path = "/v1/requests/" + cancel_id + "/cancel";
        const auto current = Json::parse(body(client.Get("/v1/requests")))["requests"];
        check(current.size() == 1 && current[0]["id"] != cancel_id, "choice runtime ticket was not replaced");
        body(guest.Post(cancel_path), 404);
        body(client.Post(cancel_path), 202);
        const auto terminal = cancelled.get();
        check(terminal.find("\"code\":\"cancelled\"") != terminal.npos &&
              terminal.find("[DONE]") == terminal.npos && cancelled_batch_turns == 2,
              "logical cancellation did not stop later choices");
        check(health()["active"] == 0 && health()["queued"] == 0, "cancelled choice reservation leaked");
        body(client.Post(cancel_path), 404);
    }
    const auto totals = stats();
    check(totals["completed"] == 6 && totals["cancelled"] == 2 && totals["output_tokens"] == 8,
          "multi-choice cancellation ledger");
    body(admin.Post("/v1/admin/unload"));
    loopback.stop();
}

// The external SDK test uses exactly the same deterministic generation fixture
// as the C++ loopback tests. Stdin lifetime belongs to the launching test; EOF
// stops and joins the server. This mode never loads model files.
void serve_sdk_fixture() {
    ae::server::Options options;
    options.port = 0;
    options.parallel = 2;
    options.key = "loopback-test";
    options.count_input = [](const auto&) { return 3u; };
    Loopback loopback(options, generate);
    std::cout << "SDK_FIXTURE_PORT=" << loopback.ready.get_future().get() << std::endl;
    std::string ignored;
    std::getline(std::cin, ignored);
    loopback.stop();
}

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--sdk-fixture") {
        serve_sdk_fixture();
        return 0;
    }
    observations();
    draft_cost();
    draft_yield();
    bunny_recipes();
    scoped_drafts();
    cold_prompt_handoff();
    prefix_flights();
    verified_prefix();
    checkpoint_handoff();
    duet_handoff();
    cpu_precision();
    multi_choice_handoff();
    cancel_tool_stream();
#ifdef AE_HTTP_QUEUE_TEST
    ae::server::detail::test_choice_handoff();
#endif
    ae::server::Options options;
    options.port = 0;
    options.parallel = 2;
    options.key = "loopback-test";
    options.clients["guest"] = "loopback-guest";
    options.control_key = "loopback-admin";
    options.initial_load_ms = 12;
    const auto count_limit = options.parallel + 2;
    std::latch counts_ready(count_limit), release_counts(1);
    options.count_input = [&](const auto& req) {
        if (req.messages.back().content == "hold") {
            counts_ready.count_down();
            release_counts.wait();
        }
        return 3u;
    };
    int transitions = 0;
    options.set_loaded = [&](bool load) {
        struct Interrupted {};
        ++transitions;
        if (load && transitions == 2) throw std::runtime_error("test load failure");
        if (load && transitions == 3) throw Interrupted{};
        if (load && transitions == 4) throw ae::qwen::LoadCancelled{};
    };
    // Optional integration check: reader, projector, PNG and independent SVE1 reference.
    if (argc == 5) {
        options.vision_reader = argv[1];
        options.mmproj = argv[2];
        options.image_tokens = 128;
    } else if (argc != 1) throw std::invalid_argument("expected [reader projector PNG reference.sve1]");
    std::shared_ptr<const ae::qwen::Image> photo;
    std::atomic<unsigned> discarded_tools{0};
    auto runtime = [&](const ae::server::Request& req, const ae::qwen::Callbacks& cb) {
        const auto& user = req.messages.back();
        if (user.content == "tools") {
            check(cb.discard_flash_prefix, "missing tool prefix hook");
            *cb.discard_flash_prefix = [&] { ++discarded_tools; };
        }
        if (!user.images.empty()) {
            check(user.content == "前后" && user.images.front().offset == 3, "image placement");
            photo = user.images.front().image;
        }
        return generate(req, cb);
    };
    Loopback server(options, runtime);
    const int port = server.ready.get_future().get();
    httplib::Client client("127.0.0.1", port);
    body(client.Get("/health"));
    body(client.Get("/v1/models"), 401);
    client.set_bearer_token_auth(options.key);
    httplib::Client admin("127.0.0.1", port);
    admin.set_bearer_token_auth(options.control_key);
    body(client.Post("/v1/admin/unload"), 401);
    body(client.Post("/v1/admin/try-unload"), 401);
    body(admin.Get("/v1/models"), 401);
    const auto listed = Json::parse(body(client.Get("/v1/models")))["data"][0];
    const auto model = listed["id"];
    check(model == options.model && listed["context_length"] == options.context &&
          listed["model_id"] == std::string(options.features.id) &&
          listed["response_formats"] == Json::array({"text", "json_object", "json_array", "json_schema"}) &&
          listed["previous_response_id"] == true && listed["response_storage"] == "memory" &&
          listed["json_with_reasoning"] == true &&
          listed["mtp_max"] == options.runtime.mtp &&
          listed["max_tokens"] == options.max_tokens &&
          listed == Json::parse(body(client.Get("/v1/models/" + options.model))), "model discovery");
    body(client.Get("/v1/models/not-loaded"), 404);
    {
        const auto path = "/v1/responses/input_tokens";
        const auto hold = Json{{"model", model}, {"input", "hold"}}.dump();
        const auto extra = Json{{"model", model}, {"input", "extra"}}.dump();
        std::vector<std::future<std::string>> readers;
        for (unsigned i = 0; i < count_limit; ++i)
            readers.push_back(std::async(std::launch::async, [&] {
                httplib::Client reader("127.0.0.1", port);
                reader.set_bearer_token_auth(options.key);
                return body(reader.Post(path, hold, "application/json"));
            }));
        counts_ready.wait();
        auto count = client.Post(path, extra, "application/json");
        auto generation = client.Post("/v1/responses", extra, "application/json");
        auto drain = admin.Post("/v1/admin/drain");
        release_counts.count_down();
        for (auto& reader : readers) reader.get();
        body(std::move(count), 429);
        body(std::move(generation), 429);
        check(Json::parse(body(std::move(drain)))["counting"] == count_limit, "control blocked by input counting");
        body(admin.Post("/v1/admin/resume"));
    }
    const auto post = [&](const Json& j, int expected = 200) {
        const auto path = j.contains("messages") ? "/v1/chat/completions" : "/v1/responses";
        return body(client.Post(path, j.dump(), "application/json"), expected);
    };
    Json chat = {{"model", model}, {"reasoning_effort", "high"},
                 {"messages", {{{"role", "user"}, {"content", "test"}}}}};
    auto precision_override = chat;
    precision_override["cpu_int8"] = true;
    post(precision_override, 400); // Precision is selected by the service owner, not the client.
    auto response = Json::parse(post(chat));
    check(response["choices"][0]["message"]["content"] == "逆熵" &&
          response["choices"][0]["message"]["reasoning_content"] == "scratch", "reasoning boundary");
    check(response["usage"]["total_tokens"] == 24 &&
          response["usage"]["prompt_tokens_details"]["cached_tokens"] == 12 &&
          response["usage"]["completion_tokens_details"]["reasoning_tokens"] == 1, "chat usage");
    chat["stream"] = true;
    chat["stream_options"] = {{"include_usage", true}};
    auto stream = post(chat);
    check(stream.ends_with("data: [DONE]\n\n") && stream.find("\"reasoning_content\":\"scratch\"") != stream.npos &&
          stream.find("逆") != stream.npos && stream.find("total_tokens") != stream.npos, "chat SSE");
    Json input{{"model", model}, {"input", "test"}, {"max_output_tokens", 3}};
    response = Json::parse(post(input));
    check(response["output"][0]["content"][0]["text"] == "逆熵" &&
          response["incomplete_details"]["reason"] == "max_output_tokens", "Responses output");
    input["stream"] = true;
    std::istringstream frames(post(input));
    unsigned seq = 0;
    std::string line, last;
    while (std::getline(frames, line)) if (line.starts_with("data: ")) {
        auto e = Json::parse(line.substr(6));
        check(e["sequence_number"] == seq++, "SSE sequence");
        last = e["type"];
        if (last == "response.output_text.delta") check(e.at("logprobs") == Json::array(), "text delta fields");
    }
    check(last == "response.incomplete", "Responses SSE termination");
    input["input"] = "fail";
    stream = post(input);
    check(stream.find("event: error") != stream.npos && stream.find("private") == stream.npos &&
          stream.find("response.completed") == stream.npos, "SSE error");
    input["tools"] = {{{"type", "web_search"}}};
    post(input, 400);
    chat["messages"][0]["content"] = {{{"type", "image_url"}}};
    post(chat, 400);
    chat["messages"][0]["content"][0]["image_url"] = {{"url", "https://example.invalid/a.png"}};
    post(chat, 400);

    auto waiting = [&] {
        httplib::Client other("127.0.0.1", port);
        other.set_bearer_token_auth(options.key);
        Json j{{"model", model}, {"input", "wait"}};
        return Json::parse(body(other.Post("/v1/responses", j.dump(), "application/json")));
    };
    auto where = [&](unsigned count) {
        for (int i = 0; i < 100; ++i) {
            auto entries = Json::parse(body(client.Get("/v1/requests")))["requests"];
            if (entries.size() == count && entries[0]["status"] == "running" &&
                (count < 2 || entries[1]["status"] == "running"))
                return entries.back()["id"].get<std::string>();
            std::this_thread::sleep_for(5ms);
        }
        throw std::runtime_error("requests were not admitted");
    };
    auto active = std::async(std::launch::async, waiting);
    auto first = where(1);
    auto other = std::async(std::launch::async, waiting);
    auto second = where(2);
    auto queued = std::async(std::launch::async, waiting);
    auto third = where(3);
    body(admin.Post("/v1/admin/unload"), 409);
    const auto quiet = Json::parse(body(admin.Post("/v1/admin/try-unload")));
    check(quiet["acquired"] == false && quiet["status"] == "ok", "idle maintenance drained a busy model");
    body(admin.Post("/v1/admin/drain"));
    post(Json{{"model",model},{"input","test"}}, 503);
    check(where(3) == third, "drain discarded active work");
    body(admin.Post("/v1/admin/resume"));
    auto streamed = std::async(std::launch::async, [&] {
        httplib::Client another("127.0.0.1", port);
        another.set_bearer_token_auth(options.key);
        Json j{{"model", model}, {"input", "test"}, {"stream", true}};
        return body(another.Post("/v1/responses", j.dump(), "application/json"));
    });
    where(4);
    auto load = Json::parse(body(client.Get("/health")));
    check(load["parallel"] == 2 && load["active"] == 2 && load["queued"] == 2, "parallel admission");
    post(Json{{"model", model}, {"input", "test"}}, 429);
    body(client.Post("/v1/requests/" + third + "/cancel"), 202);
    check(queued.get()["status"] == "cancelled", "queued cancellation");
    body(client.Post("/v1/responses/" + first + "/cancel"), 202);
    check(active.get()["status"] == "cancelled", "running cancellation");
    check(streamed.get().find("response.completed") != stream.npos, "independent SSE progress");
    auto records = Json::parse(body(client.Get("/v1/requests")));
    check(records["requests"].size() == 1 && records["requests"][0]["id"] == second &&
          records["recent"][0]["repaired"] == 3 && records["recent"][0]["first_sequence"] == 17 &&
          records["recent"][0]["end_sequence"] == 19, "independent requests and replay metrics");
    const auto& observed = records["observations"]["follow_short"];
    check(observed.at("loads") == 1 && observed.at("load_ms") == 12, "initial load counted more than once");
    check(observed.at("requests") == 5 && observed.at("fresh_tokens") == 35 && observed.at("cached_tokens") == 60 &&
          observed.at("decode_steps") == 14 && observed.at("prompt_ms") == 35 &&
          observed.at("model_first_ms") == 40 && observed.at("decode_ms") == 150, "cumulative observations");
    httplib::Client guest("127.0.0.1", port);
    guest.set_bearer_token_auth(options.clients.at("guest"));
    check(Json::parse(body(guest.Get("/v1/requests")))["observations"] == Json::object(),
          "observations leaked across accounts");
    body(client.Post("/v1/requests/" + second + "/cancel"), 202);
    check(other.get()["status"] == "cancelled", "second cancellation");
    const auto stats = Json::parse(body(client.Get("/v1/stats")));
    check(stats["active"] == 0 && stats["cancelled"] == 3 && stats["completed"] == 5 &&
          stats["failed"] == 1 && stats["input_tokens"] == 95 && stats["output_tokens"] == 19, "totals");

    // Progress and emitted tokens survive a generator exception. An accepted
    // cancellation must also win over the exception in the terminal SSE event.
    {
        auto interrupted = [&](bool cancel) {
            httplib::Client writer("127.0.0.1", port);
            writer.set_bearer_token_auth(options.clients.at("guest"));
            Json j{{"model", model}, {"input", cancel ? "partial-cancel" : "partial-fail"}, {"stream", true}};
            if (!cancel) j["reasoning"] = {{"effort", "high"}};
            return body(writer.Post("/v1/responses", j.dump(), "application/json"));
        };
        const auto failed = interrupted(false);
        check(failed.find("event: error") != failed.npos && failed.find("private") == failed.npos, "partial failure");
        auto pending = std::async(std::launch::async, interrupted, true);
        std::string id;
        for (int i = 0; i < 200 && id.empty(); ++i) {
            const auto jobs = Json::parse(body(guest.Get("/v1/requests")))["requests"];
            if (jobs.size() == 1 && jobs[0]["output_tokens"] == 1) id = jobs[0]["id"].get<std::string>();
            else std::this_thread::sleep_for(5ms);
        }
        check(!id.empty(), "partial stream did not start");
        body(guest.Post("/v1/requests/" + id + "/cancel"), 202);
        std::istringstream events(pending.get());
        Json terminal;
        while (std::getline(events, line)) if (line.starts_with("data: ")) terminal = Json::parse(line.substr(6));
        check(terminal["type"] == "response.cancelled" && terminal["response"]["usage"]["output_tokens"] == 1 &&
              terminal["response"]["usage"]["input_tokens"] == 7, "cancelled stream lost usage");
        const auto totals = Json::parse(body(guest.Get("/v1/stats")));
        check(totals["failed"] == 1 && totals["cancelled"] == 1 && totals["input_tokens"] == 14 &&
              totals["cached_tokens"] == 4 && totals["output_tokens"] == 2 && totals["reasoning_tokens"] == 1,
              "partial stream totals");
        const auto ledger = Json::parse(body(guest.Get("/v1/requests")));
        check(ledger["token_sequence"] == 2 && ledger["recent"].size() == 2 && ledger["observations"].empty(),
              "partial stream charged twice or used for tuning");
        for (const auto& row : ledger["recent"])
            check(row["output_tokens"] == 1 && row["model_first_ms"].is_null() && row["decode_tps"].is_null(),
                  "partial stream ledger");
    }

    // The harness uses developer + content parts, while the console repeats
    // its effort under chat_template_kwargs. The two must agree.
    Json profile = Json::parse(R"({
        "messages":[{"role":"developer","content":"test"},
                    {"role":"user","content":[{"type":"text","text":"profile"}]}],
        "store":false,"max_completion_tokens":2048,"temperature":0.6,"top_p":0.95,"top_k":20,
        "min_p":0,"penalty_last_n":64,"repetition_penalty":1,"presence_penalty":0,"frequency_penalty":0})");
    profile["model"] = model;
    {
        auto typical = profile;
        typical["messages"].insert(typical["messages"].end()-1, Json::parse(R"({
            "role":"assistant", "content":"ok", "tool_calls":null, "refusal":null,
            "function_call":null, "audio":null, "annotations":[], "parsed":null})"));
        for (auto key : {"reasoning_effort", "stream", "stream_options", "seed", "max_tokens", "store"})
            typical[key] = nullptr;
        typical["chat_template_kwargs"] = {{"reasoning_effort", "low"}, {"enable_thinking", nullptr},
                                            {"preserve_thinking", nullptr}};
        check(Json::parse(post(typical))["choices"][0]["message"]["content"] == "low",
              "nullable request fields overrode explicit effort");
        typical["messages"][1]["refusal"] = "unsupported";
        post(typical, 400);
    }
    for (auto& level : listed["reasoning_efforts"]) {
        profile["reasoning_effort"] = level;
        profile["chat_template_kwargs"] = {{"enable_thinking", level != "off"}, {"reasoning_effort", level}};
        const auto message = Json::parse(post(profile))["choices"][0]["message"];
        check(message["content"] == level && message.contains("reasoning_content") == (level != "off"),
              "client effort mapping");
        const auto record = Json::parse(body(client.Get("/v1/requests")))["recent"][0];
        check(record["reasoning_effort"] == level && record["max_tokens"] == 2048,
              "effective effort and output budget");
    }
    profile["chat_template_kwargs"]["enable_thinking"] = false;
    post(profile, 400);
    profile.erase("chat_template_kwargs");
    profile["temperature"] = true;
    post(profile, 400);

    Json long_chat{{"model", model}, {"max_tokens", 2},
                   {"messages", {{{"role", "user"}, {"content", "overflow"}}}}};
    post(long_chat); // exact fit
    long_chat["max_tokens"] = 3;
    auto problem = Json::parse(post(long_chat, 400))["error"];
    check(problem["code"] == "context_length_exceeded" &&
          problem["message"].get<std::string>().find("exceeds the context window") != std::string::npos,
          "client context overflow detection");
    long_chat["stream"] = true;
    stream = post(long_chat);
    check(stream.find("context_length_exceeded") != stream.npos && stream.find("[DONE]") == stream.npos,
          "streamed context overflow");
    long_chat["max_tokens"] = options.context;
    check(Json::parse(post(long_chat, 400))["error"]["code"] == "context_length_exceeded",
          "impossible output budget");

    Json fn = Json::parse(R"({"name":"write","parameters":{"type":"object",
        "properties":{"code":{"type":"string"},"n":{"type":"integer"},
                      "label":{"type":"string"},"logs":{"type":"boolean"}},"required":["code","n","logs"]}})");
    Json tool_chat{{"model", model}, {"messages", {{{"role", "user"}, {"content", "tools"}}}},
                   {"chat_template_kwargs", {{"reasoning_effort", "high"}, {"enable_thinking", true}}},
                   {"tools", {{{"type", "function"}, {"function", fn}}}}};
    auto invalid_tools = tool_chat;
    invalid_tools["tools"][0]["function"]["parameters"]["required"] = Json::array({7});
    post(invalid_tools, 400);
    invalid_tools = tool_chat;
    invalid_tools["tool_choice"] = "none";
    invalid_tools["tools"].push_back(tool_chat["tools"][0]);
    post(invalid_tools, 400);
    auto choice = Json::parse(post(tool_chat))["choices"][0];
    auto assistant = choice["message"];
    check(discarded_tools == 0, "valid tool calls lost their prefix");
    {
        auto checked = tool_chat;
        auto& fn = checked["tools"][0]["function"];
        fn["strict"] = true;
        fn["parameters"]["additionalProperties"] = false;
        post(checked);
        fn["parameters"]["properties"]["n"]["enum"] = Json::array({0});
        const auto fail = Json::parse(post(checked,502));
        check(fail["error"]["code"] == "invalid_tool_call", "invalid strict tool arguments published");
        check(discarded_tools == 1, "invalid strict call retained its prefix");
    }
    auto calls = assistant["tool_calls"];
    check(choice["finish_reason"] == "tool_calls" && calls.size() == 2 &&
          calls[0]["id"] != calls[1]["id"] && assistant["content"].is_null(), "parallel tool calls");
    {
        auto sdk = tool_chat;
        sdk["tool_choice"] = sdk["parallel_tool_calls"] = nullptr;
        auto& def = sdk["tools"][0]["function"];
        def["strict"] = nullptr;
        auto& props = def["parameters"]["properties"];
        props["n"] = Json::parse(R"({"anyOf":[{"type":"integer"},{"type":"null"}]})");
        props["logs"] = Json::parse(R"({"type":["boolean","null"]})");
        const auto arg = Json::parse(post(sdk))["choices"][0]["message"]["tool_calls"][1]["function"]["arguments"];
        const auto decoded = Json::parse(arg.get<std::string>());
        check(decoded.at("n") == 1 && decoded.at("logs") == false, "optional tool values changed type");
    }
    typed_tool_arguments(post, model);
    auto history = tool_chat;
    history["messages"].push_back(assistant);
    for (int i : {1, 0})
        history["messages"].push_back({{"role", "tool"}, {"tool_call_id", calls[i]["id"]},
                                       {"content", i ? "second" : "first"}});
    post(history);
    {
        auto aliases = history;
        auto& msg = aliases["messages"][1];
        msg["reasoning"] = msg["reasoning_content"];
        msg["reasoning_text"] = msg["reasoning_content"];
        post(aliases);
        msg["reasoning"] = "";
        msg["reasoning_text"] = nullptr;
        post(aliases);
        msg["reasoning"] = "conflicting";
        auto error = Json::parse(post(aliases, 400));
        check(error["error"]["message"] == "Conflicting assistant reasoning fields.",
              "conflicting reasoning aliases must be rejected");
        msg["reasoning"] = 42;
        error = Json::parse(post(aliases, 400));
        check(error["error"]["message"] == "Conflicting assistant reasoning fields.",
              "non-string reasoning alias must not replace the existing string");
    }
    {
        auto sdk = history;
        auto& msg = sdk["messages"][1];
        msg["parsed"] = nullptr;
        for (int i : {0, 1}) {
            msg["tool_calls"][i]["index"] = i;
            msg["tool_calls"][i]["function"]["parsed_arguments"] = nullptr;
        }
        post(sdk);
        msg["tool_calls"][1]["index"] = 0;
        post(sdk, 400);
    }
    history["messages"].back()["name"] = "write";
    post(history);
    history["messages"].back()["name"] = "other";
    post(history, 400);
    history["messages"].back().erase("name");
    history["messages"].back()["tool_call_id"] = calls[1]["id"];
    post(history, 400);
    tool_chat["parallel_tool_calls"] = false;
    post(tool_chat, 502);
    check(discarded_tools == 2, "invalid tool calls retained their prefix");
    tool_chat.erase("parallel_tool_calls");
    auto wrong_type = tool_chat;
    wrong_type["tools"][0]["function"]["parameters"]["properties"]["logs"]["type"] = "integer";
    post(wrong_type, 502);
    tool_chat["stream"] = true;
    std::istringstream tool_frames(post(tool_chat));
    std::array<std::string, 2> args;
    while (std::getline(tool_frames, line)) if (line.starts_with("data: {")) {
        auto frame = Json::parse(line.substr(6));
        auto delta = frame["choices"][0]["delta"];
        for (auto& call : delta["tool_calls"])
            args.at(call["index"].get<int>()) += call["function"]["arguments"].get<std::string>();
    }
    for (int i : {0, 1})
        check(Json::parse(args[i]) == Json{{"code", code}, {"n", i}, {"label", "True"}, {"logs", !i}},
              "streamed JSON argument reconstruction");
    tool_chat["stream"] = false;
    tool_chat["messages"][0]["content"] = "truncated";
    choice = Json::parse(post(tool_chat))["choices"][0];
    check(choice["finish_reason"] == "length" && !choice["message"].contains("tool_calls"), "partial call");

    fn["type"] = "function";
    Json tools{{"model", model}, {"input", "tools"}, {"tools", Json::array({fn})}, {"reasoning", {{"effort", "high"}}}};
    tool_choices(post, tool_chat, tools);
    auto output = Json::parse(post(tools))["output"];
    check(output.size() == 3 && output[0]["type"] == "reasoning" && output[1]["type"] == "function_call",
          "Responses typed output");
    tools["stream"] = true;
    {
        std::istringstream events(post(tools));
        Json streamed_items = Json::array();
        std::string streamed_args;
        bool completed = false, thought = false;
        unsigned finished_calls = 0;
        while (std::getline(events, line)) if (line.starts_with("data: {")) {
            const auto e = Json::parse(line.substr(6));
            const auto& type = e.at("type");
            if (type == "response.output_item.added") {
                check(e.at("output_index") == streamed_items.size(), "Responses item order");
                streamed_items.push_back(e.at("item"));
                streamed_args.clear();
            } else if (type == "response.reasoning_text.delta") {
                thought = e.at("item_id") == streamed_items.back().at("id");
            } else if (type == "response.function_call_arguments.delta") {
                check(e.at("item_id") == streamed_items.back().at("id"), "Responses function delta ID");
                streamed_args += e.at("delta").get<std::string>();
            } else if (type == "response.function_call_arguments.done") {
                ++finished_calls;
                check(e.at("arguments") == streamed_args && e.at("item_id") == streamed_items.back().at("id"),
                      "Responses function argument reconstruction");
            } else if (type == "response.output_item.done") {
                auto& item = streamed_items.back();
                const auto& done = e.at("item");
                check(item.at("id") == done.at("id"), "Responses item ID");
                if (item.at("type") == "function_call")
                    check(item.at("call_id") == done.at("call_id") && done.at("arguments") == streamed_args,
                          "Responses function replay");
                item = done;
            } else if (type == "response.completed") {
                completed = streamed_items == e.at("response").at("output");
            }
        }
        check(completed && thought && finished_calls == 2 && streamed_items.size() == 3 &&
              streamed_items[0].at("type") == "reasoning" &&
              streamed_items[1].at("call_id") != streamed_items[2].at("call_id"), "Responses tool SSE");
    }
    {
        auto cut = tools;
        cut["input"] = "truncated";
        std::istringstream partial(post(cut));
        std::string arguments;
        Json item;
        while (std::getline(partial, line)) if (line.starts_with("data: {")) {
            const auto event = Json::parse(line.substr(6));
            check(event.at("type") != "response.function_call_arguments.done", "truncated call looked executable");
            if (event.at("type") == "response.function_call_arguments.delta")
                arguments += event.at("delta").get<std::string>();
            if (event.at("type") == "response.incomplete") item = event.at("response").at("output").back();
        }
        check(!arguments.empty() && item["type"] == "function_call" && item["status"] == "incomplete" &&
              item["arguments"] == arguments, "lost partial function call in terminal event");
        cut["stream"] = false;
        cut["input"] = Json::array({Json{{"role","user"},{"content","tools"}}, item});
        post(cut, 400);
    }
    tools["stream"] = false;
    tools["input"] = {{{"role", "user"}, {"content", "tools"}}};
    for (auto& item : output) tools["input"].push_back(item);
    for (int i : {2, 1})
        tools["input"].push_back({{"type", "function_call_output"}, {"call_id", output[i]["call_id"]},
                                  {"output", i == 1 ? "first" : "second"}});
    post(tools);
    {
        auto mixed = tools;
        auto& items = mixed["input"];
        items.insert(items.begin() + 3, Json{{"role", "assistant"}, {"content", "next"}});
        post(mixed);
        items[3]["role"] = "user";
        post(mixed, 400);
    }
    {
        auto sdk = tools;
        sdk["input"][1]["encrypted_content"] = nullptr;
        for (auto key : {"async_", "caller", "namespace", "parsed_arguments"}) sdk["input"][2][key] = nullptr;
        post(sdk);
        sdk["input"][2]["parsed_arguments"] = Json::object();
        post(sdk, 400);
        sdk["input"] = Json::parse(R"([{"role":"user","content":"test"},
            {"type":"message","role":"assistant","phase":null,
             "content":[{"type":"output_text","text":"42","parsed":null,"logprobs":null,"annotations":[]}]},
            {"role":"user","content":"again"}])");
        post(sdk);
        sdk["input"][1]["content"][0]["parsed"] = true;
        post(sdk, 400);
    }
    {
        Json multi{{"model",model},{"n",2},{"reasoning_effort","high"},
                   {"messages", {{{"role","user"},{"content","test"}}}}};
        const auto both = Json::parse(post(multi));
        check(both["choices"].size() == 2 && both["choices"][1]["index"] == 1 &&
              both["usage"]["completion_tokens"] == 10 && both["usage"]["total_tokens"] == 29 &&
              both["usage"]["completion_tokens_details"]["reasoning_tokens"] == 2, "multi choice accounting");
        multi["stream"] = true;
        multi["stream_options"] = {{"include_usage", true}};
        const auto stream = post(multi);
        check(stream.find("\"index\":1") != stream.npos && stream.find("\"completion_tokens\":10") != stream.npos &&
              stream.find("[DONE]") != stream.npos && stream.find("[DONE]") == stream.rfind("[DONE]"),
              "multi choice SSE terminal event");
        multi["n"] = 9;
        post(multi,400);
    }
    {
        const auto stored = Json::parse(post({{"model",model},{"store",true},{"instructions","old instruction"},
                                              {"input","original"}}));
        const auto id = stored.at("id").get<std::string>();
        const auto path = "/v1/responses/" + id;
        check(stored.at("store") && Json::parse(body(client.Get(path))) == stored, "stored response");
        body(guest.Get(path),404);
        body(guest.Delete(path),404);
        Json next{{"model",model},{"previous_response_id",id},{"instructions","new instruction"},
                  {"input","continue stored"}};
        body(guest.Post("/v1/responses", next.dump(), "application/json"),404);
        const auto child = Json::parse(post(next));
        check(child["previous_response_id"] == id && child["store"] == false, "implicit storage");
        body(client.Get("/v1/responses/" + child.at("id").get<std::string>()),404);
        check(Json::parse(body(client.Delete(path)))["deleted"] == true, "delete stored response");
        post(next,404);
    }
    if (argc == 5) {
        std::ifstream png(argv[3], std::ios::binary);
        const std::string bytes(std::istreambuf_iterator<char>(png), {});
        const auto data = "data:image/png;base64," + httplib::detail::base64_encode(bytes);
        client.set_read_timeout(90);
        chat["stream"] = false;
        chat.erase("stream_options");
        chat["messages"][0]["content"] = {{{"type", "text"}, {"text", "前"}},
                                          {{"type", "image_url"}, {"image_url", {{"url", data}}}},
                                          {{"type", "text"}, {"text", "后"}}};
        post(chat);
    }
    body(admin.Post("/v1/admin/unload"));
    post(Json{{"model",model},{"input","test"}}, 503);
    body(admin.Post("/v1/admin/load"), 503);
    check(!Json::parse(body(client.Get("/health")))["loaded"].get<bool>(), "load failure advertised ready");
    const auto interrupted = Json::parse(body(admin.Post("/v1/admin/load"), 503));
    check(interrupted["error"]["code"] == "model_transition_failed" &&
          Json::parse(body(client.Get("/health")))["status"] == "unloaded", "interrupted reload stuck");
    const auto cancelled_load = Json::parse(body(admin.Post("/v1/admin/load"), 503));
    check(cancelled_load["error"]["code"] == "model_transition_failed" &&
          cancelled_load["error"]["message"] == "weight loading cancelled" &&
          Json::parse(body(client.Get("/health")))["status"] == "unloaded", "cancelled reload stuck");
    body(admin.Post("/v1/admin/load"));
    check(Json::parse(body(client.Get("/health")))["status"] == "ok", "model reload");
    const auto loads = [&] {
        return Json::parse(body(client.Get("/v1/requests")))["observations"]["follow_short"]["loads"].get<int>();
    };
    check(loads() == 1, "unused reload counted");
    post(Json{{"model",model},{"input","test"}});
    body(admin.Post("/v1/admin/load"));
    post(Json{{"model",model},{"input","test"}});
    check(loads() == 2, "reload not counted exactly once");
    server.stop();
    if (argc == 5) {
        std::ifstream ref(argv[4], std::ios::binary);
        std::uint32_t meta[5]{};
        ref.read(reinterpret_cast<char*>(meta), sizeof(meta));
        check(ref && photo && meta[0] == 0x31455653 && meta[1] == photo->rows.size() / 2048 &&
              int(meta[2]) == photo->nx && int(meta[3]) == photo->ny && meta[4] == 2048, "SVE1 header");
        std::vector<float> rows(photo->rows.size());
        ref.read(reinterpret_cast<char*>(rows.data()), rows.size() * sizeof(float));
        check(ref && !std::memcmp(rows.data(), photo->rows.data(), rows.size() * sizeof(float)), "SVE1 data");
        std::cout << photo->nx << 'x' << photo->ny << " image, " << rows.size() << " identical floats\n";
    }
    std::cout << "Loopback auth, Chat/Responses, UTF-8 SSE, cancellation, tools and token accounting passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
