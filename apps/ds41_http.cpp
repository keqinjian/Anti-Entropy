#include "deepseek/runtime.hpp"
#include "backends/memory.hpp"
#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <ctime>
#include <chrono>
#include <iostream>

namespace ae::ds {
namespace {
using Json = nlohmann::json;
constexpr char model_id[] = "deepseek-v4.1-flash-1214";
constexpr int bos = 0, eos = 1, system_id = 128799, user = 128803, assistant = 128804, end_think = 128822;

struct Invalid { const char* message; };
struct Call {
    std::vector<int> prompt{bos};
    int limit;
    bool stream, include_usage;
    Json header;
};

Call parse(const Json& body, const Text& text) {
    if (!body.is_object() || body.at("model") != model_id)
        throw Invalid{"Expected model deepseek-v4.1-flash-1214."};
    for (const auto& [key, value] : body.items()) {
        if (key == "model" || key == "messages" || key == "stream" || key == "stream_options" ||
            key == "max_tokens" || key == "max_completion_tokens") continue;
        if ((key == "temperature" && value == 0) || (key == "top_p" && value == 1) ||
            (key == "n" && value == 1)) continue;
        throw Invalid{"Only greedy text generation is supported (temperature 0, top_p 1, n 1)."};
    }
    Call call;
    call.stream = body.value("stream", false);
    const auto options = body.value("stream_options", Json::object());
    if (!options.is_object() || (!options.empty() && (!call.stream || options.size() != 1 ||
                                                       !options.contains("include_usage"))))
        throw Invalid{"Only stream_options.include_usage is supported for streaming."};
    call.include_usage = options.value("include_usage", false);

    const auto& messages = body.at("messages");
    if (!messages.is_array()) throw Invalid{"Expected an array of messages."};
    bool expect_user = true;
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& message = messages[i];
        if (message.size() != 2 || !message.at("content").is_string())
            throw Invalid{"Each message must have a role and string content."};
        const auto& role = message.at("role");
        const bool system = i == 0 && role == "system";
        if (system) call.prompt.push_back(system_id);
        else if (expect_user && role == "user") call.prompt.push_back(user);
        else if (expect_user || role != "assistant")
            throw Invalid{"Use an optional system message followed by alternating user and assistant turns."};
        auto ids = text.encode(message.at("content").get_ref<const std::string&>());
        call.prompt.insert(call.prompt.end(), ids.begin(), ids.end());
        if (!system) {
            if (expect_user) call.prompt.insert(call.prompt.end(), {assistant, end_think});
            else call.prompt.push_back(eos);
            expect_user = !expect_user;
        }
        if (call.prompt.size() >= context) throw Invalid{"Prompt leaves no space in the context window."};
    }
    if (expect_user) throw Invalid{"The last message must be from the user."};
    if (body.contains("max_tokens") && body.contains("max_completion_tokens"))
        throw Invalid{"Specify only one token limit."};
    const auto remaining = context - int(call.prompt.size());
    const auto limit = body.value("max_tokens", body.value("max_completion_tokens", Json(std::min(32, remaining))));
    if (!limit.is_number_integer() || limit < 1 || limit > remaining)
        throw Invalid{"Use a positive token limit that fits the remaining context."};
    call.limit = limit.get<int>();
    return call;
}

std::string serialize(const Json& data) {
    return data.dump(-1, ' ', false, Json::error_handler_t::replace);
}

Json error(const char* message = nullptr) {
    return {{"error", {{"message", message ? message : "Local generation failed."},
                       {"type", message ? "invalid_request_error" : "server_error"}}}};
}

void reply(httplib::Response& out, const Json& data, int status = 200) {
    out.status = status;
    out.set_content(serialize(data), "application/json");
}

// A token may end inside a UTF-8 code point. Hold that suffix until the next token.
size_t complete_prefix(std::string_view s) {
    if (s.empty()) return 0;
    size_t start = s.size() - 1;
    while (start && (s[start] & 0xc0) == 0x80 && s.size() - start < 4) --start;
    const auto c = static_cast<unsigned char>(s[start]);
    unsigned n = c < 0xc2 || c > 0xf4 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
    return s.size() - start < n ? start : s.size();
}

bool event(httplib::DataSink& sink, const Json& data) {
    const auto frame = "data: " + serialize(data) + "\n\n";
    return sink.write(frame.data(), frame.size());
}

bool generate(Runtime& engine, unsigned lookup, const Call& call, const std::function<bool()>& closed,
              httplib::Response* response, httplib::DataSink* sink) {
    auto delta = [&](Json fields, Json finish = nullptr) {
        auto chunk = call.header;
        chunk["choices"] = {{{"index", 0}, {"delta", std::move(fields)}, {"finish_reason", std::move(finish)}}};
        if (call.include_usage) chunk["usage"] = nullptr;
        return event(*sink, chunk);
    };
    if (closed() || (sink && !delta({{"role", "assistant"}, {"content", ""}}))) return false;
    std::string content;
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    auto before = engine.traffic();
    int id = engine.begin(call.prompt, closed);
    auto first = Clock::now();
    auto middle = engine.traffic();
    Decoder decoder(call.prompt, lookup);
    int count = 1;
    while (id != eos) {
        if (closed()) return false;
        content += engine.text().decode(id);
        if (sink) {
            const auto n = complete_prefix(content);
            if (n && !delta({{"content", content.substr(0, n)}})) return false;
            content.erase(0, n);
        }
        if (count == call.limit) break;
        id = decoder.next(engine, id, call.limit-count);
        ++count;
    }
    const char* finish = id == eos ? "stop" : "length";
    const double prefill = std::chrono::duration<double>(first - start).count();
    const double decode = std::chrono::duration<double>(Clock::now() - first).count();
    std::cerr << "prompt=" << call.prompt.size() << " cached=" << engine.cached_tokens()
              << " first_s=" << prefill << " prefill_loads=" << middle.loaded - before.loaded
              << " prefill_hits=" << middle.hits - before.hits << " generated=" << count
              << " decode_s=" << decode << " decode_loads=" << engine.traffic().loaded - middle.loaded
              << " decode_hits=" << engine.traffic().hits - middle.hits
              << " early=" << middle.early_loads - before.early_loads
              << " helper_picks=" << engine.traffic().helper_picks - before.helper_picks
              << " weight_mib=" << (engine.traffic().upload_bytes - before.upload_bytes) / 1048576.
              << " result_mib=" << (engine.traffic().return_bytes - before.return_bytes) / 1048576.
              << " ram_hits=" << engine.traffic().ram_hits - before.ram_hits
              << " file_mib=" << (engine.traffic().file_bytes - before.file_bytes) / 1048576.
              << " kv_upload_mib=" << engine.work().kv_upload_bytes / 1048576.
              << " kv_full_mib=" << engine.work().kv_full_bytes / 1048576.
              << " proposed=" << engine.work().proposals << " accepted=" << engine.work().accepted
              << " exposed_ms=" << engine.traffic().wait_ms - before.wait_ms << std::endl;
    Json result = call.header;
    result["usage"] = {{"prompt_tokens", call.prompt.size()}, {"completion_tokens", count},
                       {"prompt_tokens_details", {{"cached_tokens", engine.cached_tokens()}}},
                       {"total_tokens", call.prompt.size() + count}};
    if (sink) {
        if (!content.empty() && !delta({{"content", content}})) return false;
        if (!delta(Json::object(), finish)) return false;
        result["choices"] = Json::array();
        return !call.include_usage || event(*sink, result);
    }
    Json message{{"role", "assistant"}, {"content", std::move(content)}};
    result["choices"] = {{{"index", 0}, {"message", std::move(message)}, {"finish_reason", finish}}};
    reply(*response, result);
    return true;
}
} // namespace

void serve(Runtime& engine, int port, int gpu, unsigned lookup) {
    if (port < 1 || port > 65535) throw std::invalid_argument("expected a port from 1 to 65535");
    httplib::Server server;
    server.new_task_queue = [] { return new httplib::ThreadPool(1); };
    server.set_keep_alive_max_count(1);
    server.set_payload_max_length(1024 * 1024);
    const auto created = std::time(nullptr);
    std::uint64_t sequence = 0;
    server.Get("/health", [](const httplib::Request&, httplib::Response& out) {
        reply(out, {{"status", "ok"}, {"model", model_id}, {"context_length", context}});
    });
    server.Get("/v1/models", [created](const httplib::Request&, httplib::Response& out) {
        Json model{{"id", model_id}, {"object", "model"}, {"created", created}, {"owned_by", "local"}, {"context_length", context}};
        reply(out, {{"object", "list"}, {"data", Json::array({model})}});
    });
    server.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& out) {
        try {
            auto call = parse(Json::parse(req.body), engine.text());
            cuda::check(cudaSetDevice(gpu));
            call.header = {{"id", "chatcmpl-" + std::to_string(created) + "-" + std::to_string(++sequence)},
                           {"object", call.stream ? "chat.completion.chunk" : "chat.completion"},
                           {"created", std::time(nullptr)}, {"model", model_id}};
            if (!call.stream) {
                generate(engine, lookup, call, req.is_connection_closed, &out, nullptr);
                return;
            }
            out.set_header("Cache-Control", "no-cache");
            out.set_chunked_content_provider("text/event-stream",
                [&engine, lookup, call = std::move(call), closed = req.is_connection_closed](size_t, httplib::DataSink& sink) {
                    try {
                        if (!generate(engine, lookup, call, closed, nullptr, &sink)) return false;
                    } catch (...) {
                        if (!event(sink, error())) return false;
                    }
                    constexpr std::string_view done = "data: [DONE]\n\n";
                    if (!sink.write(done.data(), done.size())) return false;
                    sink.done();
                    return true;
                });
        } catch (const Invalid& e) {
            reply(out, error(e.message), 400);
        } catch (const Json::exception&) {
            reply(out, error("Invalid JSON or chat request fields."), 400);
        } catch (...) {
            reply(out, error(), 500);
        }
    });
    if (!server.bind_to_port("127.0.0.1", port)) throw std::runtime_error("cannot bind local HTTP port");
    std::cerr << model_id << " greedy http://127.0.0.1:" << port << "/v1\n";
    if (!server.listen_after_bind()) throw std::runtime_error("local HTTP server stopped unexpectedly");
}
} // namespace ae::ds
