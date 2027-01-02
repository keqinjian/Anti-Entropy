#pragma once
#include "execution/engine.hpp"

#include <map>
#include <stop_token>

namespace ae::server {

struct Request;

// Frozen discovery fields. Local profiles may change placement on reload,
// but changing what the client can request requires a fresh listener.
struct RuntimeFeatures {
    unsigned mtp, lookup;
    bool adaptive_mtp, batch_decode, batch_verify;
    uint64_t flash_checkpoint_bytes;
    uint64_t flash_checkpoint_full_bytes=0;
    unsigned flash_checkpoint_tokens=0;
    unsigned flash_duet_peer_tokens=0, flash_duet_peer_prompt=0;
    bool mtp_cost=false;
    bool operator==(const RuntimeFeatures&) const = default;
};

struct Options {
    int port = 8080;
    std::string model = "qwen4-35b-a3b", key;
    unsigned max_tokens = 1024; // Default when the client omits its output budget.
    std::function<void(int)> on_ready; // Port 0 picks an available loopback port.
    qwen::Effort effort = qwen::Effort::off;
    Sampling sampling;
    std::filesystem::path vision_reader, mmproj;
    unsigned image_tokens = 512;
    unsigned parallel = 1, context = 8192, kv_pool_tokens = 0;
    RuntimeFeatures runtime{};
    std::function<RuntimeFeatures()> active_features;
    std::function<size_t(const Request&)> count_input;
    std::function<Completion(const Request&,const Callbacks&,const Duet&)> duet;
    // An inference credential alone can never change the loaded state.
    std::map<std::string, std::string> clients;
    std::string control_key;
    std::function<void(bool)> set_loaded;
    ModelFeatures features{"qwen4-35b-a3b",true,true,true};
    MatmulMode matmul=MatmulMode::strict;
    int boost_prefix=qwen::default_boost_prefix;
    bool fast_attention=false;
    CodecPolicy codec_policy=CodecPolicy::baseline;
    std::function<Completion(const Request&,const Callbacks&,int&)> run_replica;
    bool project_draft = false;
    double initial_load_ms = 0;
    bool http_keep_alive = false;
    bool cpu_int8 = false; // Server-owned Flash CPU precision, never read from a request.
    // Native backends can use a fixed compute path outside GGUF's selectable modes.
    std::string native_matmul, draft_backend;
};

struct Request {
    std::string id, principal = "local";
    std::vector<qwen::Message> messages;
    std::vector<std::string> tools;
    bool preserve_thinking = false;
    qwen::Effort effort = qwen::Effort::off;
    Sampling sampling;
    unsigned max_tokens = 0;
    std::shared_ptr<const ae::JsonSchema> json_schema;

    ae::Request native() const {
        ae::Request r;
        r.messages=messages;
        r.principal=principal;
        r.tools=tools;
        r.preserve_thinking=preserve_thinking;
        r.effort=effort;
        r.sampling=sampling;
        r.max_tokens=max_tokens;
        r.json_schema=json_schema;
        return r;
    }
};

// Up to parallel HTTP workers enter the runtime. Each borrows its own
// arguments. Emit each sampled nonterminal token separately and in order.
using Generate = std::function<qwen::Completion(const Request&, const qwen::Callbacks&)>;
void read_clients(Options&, std::string_view json);
void validate(const Options& options);
void serve(const Options& options, Generate generate, std::stop_token stop = {});
std::string control(int port, const std::string& action, unsigned wait_seconds, std::string_view id = {});

} // namespace ae::server
