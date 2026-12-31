#pragma once
#include <stdexcept>
#include <string_view>

namespace ae::codec {
enum class TransferMode { serial, piped, packed, adaptive };
constexpr const char* transfer_name(TransferMode mode) {
    switch (mode) {
        case TransferMode::serial: return "serial";
        case TransferMode::piped: return "piped";
        case TransferMode::packed: return "packed";
        case TransferMode::adaptive: return "adaptive";
    }
    return "unknown";
}

inline TransferMode parse_transfer(std::string_view name) {
    for (auto mode:{TransferMode::serial,TransferMode::piped,TransferMode::packed,TransferMode::adaptive})
        if (name==transfer_name(mode)) return mode;
    throw std::invalid_argument("expected handoff serial, piped, packed or adaptive");
}
}
