#include "protocol.hpp"
#include <cpp-httplib/httplib.h>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <thread>

namespace ae::server {
using namespace std::chrono_literals;

// Use the same control plane as any local client. Never attach to a PID
// or stop a worker whose unload was rejected by the request queue.
std::string control(int port, const std::string& action, unsigned wait_seconds, std::string_view id) {
    if (port < 1 || port > 65535) throw std::invalid_argument("choose a port in 1..65535");
    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(2, 0);
    client.set_read_timeout(300, 0);
    auto request = [&](const std::string& path, bool post = false) {
        auto result = post ? client.Post(path, "{}", "application/json") : client.Get(path);
        if (!result) throw std::runtime_error("local service: " + httplib::to_string(result.error()));
        auto body = detail::Json::parse(result->body);
        if (result->status >= 400)
            throw std::runtime_error(std::to_string(result->status) + " " +
                                     body.at("error").at("message").get<std::string>());
        return body;
    };
    if (action == "status") return request("/health").dump();
    const bool personal = action == "requests" || action == "stats" || action == "cancel";
    const auto* name = personal ? "AE_API_KEY" : "AE_CONTROL_KEY";
    const auto* key = std::getenv(name);
    if (!key || !*key) throw std::invalid_argument(std::string("set ") + name);
    client.set_bearer_token_auth(key);
    if (action == "cancel") {
        constexpr auto chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-";
        if (id.empty() || id.find_first_not_of(chars) != id.npos) throw std::invalid_argument("invalid request ID");
        return request("/v1/requests/" + std::string(id) + "/cancel", true).dump();
    }
    if (personal) return request("/v1/" + action).dump();
    if (action == "totals") return request("/v1/admin/stats").dump();
    auto command = [&](const std::string& op) { return request("/v1/admin/" + op, true); };
    if (action == "drain" || action == "resume" || action == "load" || action == "try-unload")
        return command(action).dump();
    if (action != "unload" && action != "reload") throw std::invalid_argument("unknown control action");

    auto state = request("/health");
    if (state.at("status") != "unloaded") {
        state = command("drain");
        using Clock = std::chrono::steady_clock;
        const auto deadline = Clock::now() + std::chrono::seconds(wait_seconds);
        while (state.at("active") != 0 || state.at("queued") != 0 || state.at("counting") != 0 ||
               state.value("submitting", 0u)) {
            if (Clock::now() >= deadline)
                throw std::runtime_error("still draining; retry after completion or use 'ae control resume'");
            std::this_thread::sleep_for(100ms);
            state = request("/health");
            if (state.at("status") != "draining") throw std::runtime_error("another operator changed the service state");
        }
        state = command("unload");
    }
    if (action == "reload") state = command("load");
    return state.dump();
}

} // namespace ae::server
