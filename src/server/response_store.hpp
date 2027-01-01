#pragma once
#include "protocol.hpp"
#include <algorithm>
#include <deque>
#include <mutex>

namespace ae::server::detail {

// Opt-in, listener-local snapshots. Each turn owns its history so evicting a
// parent cannot break another client already following a child or a branch.
class ResponseStore {
    static constexpr size_t max_bytes = 64u << 20, max_entries = 128;
    struct Entry {
        std::string principal, id, input, response;
        size_t bytes() const { return input.size() + response.size(); }
    };
    mutable std::mutex mutex;
    std::deque<std::shared_ptr<const Entry>> entries;
    size_t bytes = 0;

    auto find(std::string_view owner, std::string_view id) const {
        auto it = std::find_if(entries.begin(), entries.end(), [&](const auto& entry) {
            return entry->id == id && entry->principal == owner;
        });
        if (it == entries.end()) throw Error{404, "response_not_found", "Stored response not found."};
        return it;
    }

public:
    auto get(std::string_view owner, std::string_view id) const {
        std::lock_guard lock(mutex);
        return *find(owner, id);
    }

    void erase(std::string_view owner, std::string_view id) {
        std::lock_guard lock(mutex);
        auto it = find(owner, id);
        bytes -= (*it)->bytes();
        entries.erase(it);
    }

    void save(const Call& call, const Json& response) {
        auto item = std::make_shared<Entry>(call.input.principal, call.input.id,
                                            call.stored_input, encode(response));
        if (item->bytes() > max_bytes) invalid("Response exceeds the in-memory storage limit.");
        std::lock_guard lock(mutex);
        entries.push_back(item);
        bytes += item->bytes();
        while (bytes > max_bytes || entries.size() > max_entries) {
            bytes -= entries.front()->bytes();
            entries.pop_front();
        }
    }

    // Hold only a shared reference during parsing. Instructions and tool
    // definitions are per-call, never implicitly inherited by a new request.
    Json history(std::string_view owner, std::string_view id) const {
        const auto entry = get(owner, id);
        auto response = Json::parse(entry->response);
        if (response.at("status") != "completed") invalid("Only completed responses can be continued.");
        auto items = Json::parse(entry->input);
        for (auto& item : response.at("output")) items.push_back(std::move(item));
        return items;
    }
};
} // namespace ae::server::detail
