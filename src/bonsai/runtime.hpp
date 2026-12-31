#pragma once
#include "execution/qwen.hpp"

namespace ae::bonsai {

// Kept independent of CUDA so inventory and serving report the same family.
inline bool matches(const Model& model, std::string_view blocks, std::string_view version) {
    if (model.parts.size() != 1) return false;
    const auto& meta = model.parts.front().meta;
    auto value = [&](const char* key) -> std::string_view {
        auto it = meta.find(key);
        return it == meta.end() ? std::string_view{} : it->second;
    };
    return value("general.architecture") == "qwen35" &&
           value("qwen35.block_count") == blocks &&
           value("prism.hadamard.version") == version &&
           (blocks != "65" || value("qwen35.nextn_predict_layers") == "1");
}

inline bool has_nextn(const Model& m) { return matches(m, "65", "1"); }
inline bool is_27b(const Model& m) { return has_nextn(m) || matches(m, "64", "1"); }
inline bool supports(const Model& m) { return matches(m, "24", "2") || is_27b(m); }

class Runtime {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    Runtime(const Model&, const Host&, const Limits&, const qwen::Request&,
            const qwen::Callbacks& = {});
    ~Runtime();
    size_t input_tokens(const qwen::Request&) const;
    qwen::Completion run(const qwen::Request&, const qwen::Callbacks& = {});
};

qwen::Completion generate(const Model&, const Host&, const Limits&, const qwen::Request&,
                          const qwen::Callbacks& = {});

} // namespace ae::bonsai
