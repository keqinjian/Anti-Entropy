#pragma once

#include <csignal>
#ifdef AE_SERVER
#include "server/server.hpp"
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <thread>
#endif

namespace ae::cli {
inline volatile std::sig_atomic_t interrupted=0;
inline void on_interrupt(int) { interrupted=1; }

inline void catch_interrupt() {
    std::signal(SIGINT,on_interrupt);
#ifdef SIGBREAK
    std::signal(SIGBREAK,on_interrupt);
#endif
}

#ifdef AE_SERVER
inline server::Options local_options(int port,bool plan_only=false) {
    server::Options options;
    if (const char* key=std::getenv("AE_API_KEY")) options.key=key;
    if (!plan_only && options.key.empty())
        throw std::invalid_argument("set AE_API_KEY before starting a server");
    if (const auto* keys=std::getenv("AE_CLIENT_KEYS"); keys && *keys) server::read_clients(options,keys);
    options.port=port;
    options.on_ready=[](int p) { std::cerr << "{\"listening\":\"127.0.0.1\",\"port\":" << p << "}\n"; };
    catch_interrupt();
    return options;
}

inline void listen(const server::Options& options,server::Generate generate) {
    std::stop_source stop;
    std::jthread watch([&](std::stop_token done) {
        while (!done.stop_requested() && !interrupted)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (interrupted) stop.request_stop();
    });
    server::serve(options,std::move(generate),stop.get_token());
}
#endif
} // namespace ae::cli
